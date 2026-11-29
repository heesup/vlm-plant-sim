import os
import json
import re
import shutil
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta, timezone, date
import math
import sys
import torch
import pytz
from tqdm.auto import tqdm
from aura_sr import AuraSR
from transformers import Swin2SRForImageSuperResolution, Swin2SRImageProcessor
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance

# Add scripts to path to import components from project
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
sys.path.append(str(SCRIPTS_DIR))

try:
    from prompt_generation import (
        calculate_sun_position,
        get_plot_dimensions_meters,
        DroneOrthoDataset,
        load_coco_rectangles,
        get_plot_centroid
    )
except ImportError:
    print("Critical Error: Could not import from prompt_generation.py")
    sys.exit(1)

try:
    from generate_golden_set_v2 import select_golden_set
except ImportError:
    select_golden_set = None

# -----------------------------------------------------------------------------
# 1. Configuration & Constants
# -----------------------------------------------------------------------------
MODEL_TYPE = "AuraSR"  # Options: "AuraSR" (Fast), "SwinIR" (Better Restoration/Deblurring)
DAPS_DIR = PROJECT_ROOT / "data/raw/2025_Davis/real_data/daps"
CHL_CSV = PROJECT_ROOT / "data/processed/interpolated_ch_real_ortho_2025.csv"
TEMPLATE_JSON = PROJECT_ROOT / "data/raw/2025_Davis/template.json"
OUTPUT_DIR = PROJECT_ROOT / "data/raw/2025_Davis/real_ortho_chl"
GEOJSON_PATH = PROJECT_ROOT / "data/raw/2025_Davis/Plot-Boundary-WGS84.geojson"
REAL_DATA_ROOT = PROJECT_ROOT / "data/raw/2025_Davis/real_data"
DEBUG_DIR = OUTPUT_DIR / "debug"

AUTO_SELECT_GOLDEN_SET = True
GOLDEN_SET_DEBUG = True

PLANTING_DATE_STR = "2025-05-27"
PLANTING_DATE = date.fromisoformat(PLANTING_DATE_STR)

# Local timezone for flight data at Davis, CA
TIMEZONE = pytz.timezone("America/Los_Angeles")

# Premium Visualization Constants
PREMIUM_FONT = "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf"
DEFAULT_DEBUG_PLOT = (2, 2) # (Bed, Tier)

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def get_time_from_filename(filename):
    """Extracts base datetime from TIF filename: YYYY-MM-DD-HH:MM:SS-RGB.tif"""
    m = re.search(r"(\d{4}-\d{2}-\d{2})(?:-(\d{2}):(\d{2}):(\d{2}))?-RGB\.tif", filename)
    if m:
        date_part = m.group(1)
        if m.group(2):
            # Clip hours, minutes, seconds to valid ranges to handle malformed filenames (e.g., 97 seconds)
            h = min(int(m.group(2)), 23)
            m_val = min(int(m.group(3)), 59)
            s = min(int(m.group(4)), 59)
            
            dt_str = f"{date_part} {h:02d}:{m_val:02d}:{s:02d}"
            try:
                return datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                return datetime.strptime(f"{date_part} 12:00:00", "%Y-%m-%d %H:%M:%S")
        else:
            # Fallback to noon if time missing
            return datetime.strptime(f"{date_part} 12:00:00", "%Y-%m-%d %H:%M:%S")
    return None

def convert_pixels_to_meters(plants, img_w, img_h, plot_w_m, plot_h_m):
    """Centers coordinates and scales to meters."""
    converted = []
    for p in plants:
        px_x, px_y = p['center']
        # Relative to center [0,0]
        x_m = (px_x - img_w/2.0) * (plot_w_m / img_w)
        # Flip y since image space is top-down
        y_m = -(px_y - img_h/2.0) * (plot_h_m / img_h)
        
        converted.append({
            "x": round(x_m, 4),
            "y": round(y_m, 4),
            "z": 0.0,
            "xml": ""
        })
    return converted


def choose_target_daps(observed_daps):
    """Return 3 representative DAPs (early/mid/late) from observed values."""
    uniq = sorted(set(int(d) for d in observed_daps))
    if len(uniq) < 3:
        return []

    preferred = [10, 49, 87]
    if all(d in uniq for d in preferred):
        return preferred

    first = uniq[0]
    middle = uniq[len(uniq) // 2]
    last = uniq[-1]

    picked = []
    for d in [first, middle, last]:
        if d not in picked:
            picked.append(d)

    if len(picked) < 3:
        for d in uniq:
            if d not in picked:
                picked.append(d)
            if len(picked) == 3:
                break

    return picked[:3]

def draw_premium_info_box(img, text, pos=(30, 30), font_path=None, size=28):
    """Draws a professional, academic-style info box with sharp text and semi-transparency."""
    try:
        # Load high-quality font if available
        if font_path and os.path.exists(font_path):
            font = ImageFont.truetype(font_path, size)
        else:
            font = ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    # Calculate multi-line dimensions
    lines = text.split('\n')
    
    # Create a temporary draw to measure text
    temp_draw = ImageDraw.Draw(Image.new('RGB', (1, 1)))
    line_metrics = []
    max_w = 0
    total_h = 0
    for line in lines:
        bbox = temp_draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        line_metrics.append((w, h))
        max_w = max(max_w, w)
        total_h += h + 10 # Slightly more spacing
    
    # Box dimensions
    padding = 25
    rect = [pos[0] - padding, pos[1] - padding, pos[0] + max_w + padding, pos[1] + total_h + padding]
    
    # Create overlay for transparency
    overlay = Image.new('RGBA', img.size, (0, 0, 0, 0))
    draw_ov = ImageDraw.Draw(overlay)
    
    # Draw rounded background (Radius 12 for modern look)
    try:
        draw_ov.rounded_rectangle(rect, radius=12, fill=(0, 0, 0, 190))
    except AttributeError:
        # Fallback for older PIL
        draw_ov.rectangle(rect, fill=(0, 0, 0, 190))
    
    # Draw text
    curr_y = pos[1]
    for i, line in enumerate(lines):
        draw_ov.text((pos[0], curr_y), line, font=font, fill="white")
        curr_y += line_metrics[i][1] + 10
    
    # Composite overlay onto input image
    if img.mode != 'RGBA':
        img = img.convert("RGBA")
    
    result = Image.alpha_composite(img, overlay)
    return result.convert("RGB")

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Construct real chlorophyll dataset from orthophotos.")
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Create only *_params.json files (skip SR/image/debug image generation).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Generate debug overlay images in DEBUG_DIR (default: False).",
    )
    args = parser.parse_args()
    json_only = args.json_only
    generate_debug_images = args.debug

    if not OUTPUT_DIR.exists():
        OUTPUT_DIR.mkdir(parents=True)
    if (not json_only) and generate_debug_images and (not DEBUG_DIR.exists()):
        DEBUG_DIR.mkdir(parents=True)

    debug_sequence_images = [] # Used to collect frames for Bed 2 Tier 2 sequence

    aura_model = None
    swin_model = None
    swin_processor = None

    if json_only:
        print("JSON-only mode enabled: skipping super-resolution and image writing.")
    else:
        print(f"Initializing Super-Resolution Model: {MODEL_TYPE}...")
        try:
            if MODEL_TYPE == "AuraSR":
                aura_model = AuraSR.from_pretrained("fal/AuraSR-v2")
                if torch.cuda.is_available():
                    aura_model.upsampler.to("cuda")
                    print("  - AuraSR-v2 initialized on CUDA.")
            elif MODEL_TYPE == "SwinIR":
                model_id = "caidas/swin2SR-classical-sr-x2-64"
                swin_processor = Swin2SRImageProcessor.from_pretrained(model_id)
                swin_model = Swin2SRForImageSuperResolution.from_pretrained(model_id).to("cuda")
                print("  - Swin2SR (SwinIR) initialized on CUDA.")
        except Exception as e:
            print(f"Warning: Could not load {MODEL_TYPE}: {e}. Falling back to Lanczos filters.")

    print(f"Loading Chlorophyll data from {CHL_CSV}...")
    try:
        df_chl = pd.read_csv(CHL_CSV)
        # Create lookup key: (Bed, Tier, DAP)
        # In Davis GeoJSON: Bed=Row property, Tier=Column property
        chl_lookup = df_chl.set_index(['Bed', 'Tier', 'DAP'])['Interpolated_Chl'].to_dict()
    except Exception as e:
        print(f"Warning: Could not load chlorophyll data: {e}. Proceeding without Chl values.")
        chl_lookup = {}

    print(f"Scanning TIFFs in {DAPS_DIR}...")
    tifs = sorted(list(DAPS_DIR.glob("*-RGB.tif")))
    
    # Track parameter ranges for global params.json
    stats = {
        "dap": [],
        "sun_el": [],
        "sun_az": [],
        "plant_count": [],
        "chl": []
    }

    total_count = 0
    for tif_path in tifs:
        print(f"\nProcessing Orthophoto: {tif_path.name}")
        
        base_time = get_time_from_filename(tif_path.name)
        if not base_time:
            print(f"  Warning: Could not parse date from {tif_path.name}. Skipping.")
            continue
            
        tif_date = base_time.date()
        dap = (tif_date - PLANTING_DATE).days
        print(f"  Detected DAP: {dap}")
        
        # Define the reference patches directory for plant locations. 
        # We always use DAP 10 (2025-06-06) as the stable reference for plant positions.
        # Note: We are cropping PIXELS from the current TIF, but reading COORDINATES from these JSONs.
        patches_dir = REAL_DATA_ROOT / "2025-06-06" / "patches"
        if not patches_dir.exists():
            print(f"  Warning: Reference patches directory {patches_dir} not found. Skipping plots.")
            continue

        # Initialize DroneOrthoDataset for efficient plot extraction
        try:
            dataset = DroneOrthoDataset(tif_path, GEOJSON_PATH)
        except Exception as e:
            print(f"  Error loading dataset for {tif_path.name}: {e}")
            continue
            
        dataset_count = 0
        for i in tqdm(range(len(dataset)), desc=f"DAP {dap}"):
            img, entry = dataset[i]
            
            # DroneOrthoDataset mapping: bed = 'column' property, row = 'row' property
            # For Davis, Bed == Row property, Tier == Column property
            col_val = entry['bed']  # GeoJSON 'bed' -> Bed in Chl CSV
            row_val = entry['row']  # GeoJSON 'row' -> Tier in Chl CSV

            # [DEBUG MODE OPTIMIZATION] Only process the target plot if debug is enabled
            if generate_debug_images:
                if not (col_val == DEFAULT_DEBUG_PLOT[0] and row_val == DEFAULT_DEBUG_PLOT[1]):
                    continue
                # Found the target plot! Since each TIF usually contains one instance per plot, 
                # we can break the loop early after processing it to save time in debug mode.
                # However, we must ensure we complete the rest of the processing for this entry first.
            
            # 1. Look up Chlorophyll value
            chl_val = chl_lookup.get((col_val, row_val, dap))
            
            # 2. Find legacy COCO JSON for plant locations
            # Usually we use DAP 10 annotations as the stable reference for plant positions
            coco_name = f"dap_10_plot_{col_val}_{row_val}_orig.json"
            coco_path = patches_dir / coco_name
            
            if not coco_path.exists():
                continue
                
            # 3. Load template and metadata
            if not TEMPLATE_JSON.exists():
                print(f"  Critical Error: Template JSON {TEMPLATE_JSON} not found.")
                return

            with open(TEMPLATE_JSON, 'r') as f:
                params = json.load(f)
            
            plants, img_w, img_h = load_coco_rectangles(coco_path)
            if not plants:
                continue
                
            plot_w_m, plot_h_m = get_plot_dimensions_meters(str(GEOJSON_PATH), row_val, col_val)
            meter_plants = convert_pixels_to_meters(plants, img_w, img_h, plot_w_m, plot_h_m)
            
            # 4. Accurate Sun Position Calculation with Bed-based time estimation
            # Rule: add 30 secs per bed index (column number in GeoJSON)
            offset_seconds = (col_val - 1) * 30
            actual_time_local = base_time + timedelta(seconds=offset_seconds)
            
            # Localize and convert to UTC for astronomical calculation
            try:
                dt_local = TIMEZONE.localize(actual_time_local)
                dt_utc = dt_local.astimezone(pytz.utc)
            except Exception:
                dt_utc = actual_time_local.replace(tzinfo=timezone.utc)
            
            lat, lon = get_plot_centroid(str(GEOJSON_PATH), row_val, col_val)
            sol = calculate_sun_position(dt_utc, lat, lon)
            sun_el = sol['elevation_degrees']
            sun_az = sol['azimuth_degrees']
            
            # 5. Update Parameter Object
            stem = f"dap_{dap}_plot_{col_val}_{row_val}_0000"
            params['metadata']['dap'] = dap
            params['environment']['sun']['elevation_degrees'] = round(sun_el, 2)
            params['environment']['sun']['azimuth_degrees'] = round(sun_az, 2)
            
            params['field']['layout']['plot_size_x'] = round(plot_w_m, 3)
            params['field']['layout']['plot_size_y'] = round(plot_h_m, 3)
            params['field']['layout']['plant_count'] = len(meter_plants)
            
            # Update Image Resolution (Standardized 1080p Height)
            standard_h = 1080
            orig_w, orig_h = img.size
            aspect_ratio = orig_w / orig_h
            standard_w = int(standard_h * aspect_ratio)
            
            params['camera']['sensor']['resolution_x'] = standard_w
            params['camera']['sensor']['resolution_y'] = standard_h

            # Normalize to 1x1 plot layout for simulation compatibility
            params['field']['plots'] = [{
                "bed": 1,
                "row": 1,
                "plants": meter_plants
            }]

            if chl_val is not None:
                params['plant_properties']['leaf_optics']['chlorophyll_content'] = round(float(chl_val), 4)
                stats["chl"].append(float(chl_val))
            else:
                # Remove chlorophyll if no ground truth exists
                if 'leaf_optics' in params['plant_properties']:
                    params['plant_properties']['leaf_optics'].pop('chlorophyll_content', None)

            # Record stats
            stats["dap"].append(dap)
            stats["sun_el"].append(sun_el)
            stats["sun_az"].append(sun_az)
            stats["plant_count"].append(len(meter_plants))

            # 6. Save Artifacts (Explicitly cropping pixels from TIF via DroneOrthoDataset)
            stem = f"dap_{dap}_plot_{col_val}_{row_val}_0000"
            target_json = OUTPUT_DIR / f"{stem}_params.json"

            with open(target_json, 'w') as f:
                json.dump(params, f, indent=4)

            if not json_only:
                target_img = OUTPUT_DIR / f"{stem}.jpg"

                # 6. Deep Learning Super-Resolution
                # We upscale 4x first, then resize to exactly 1080p height for maximum detail
                img_enhanced = None

                DENOISE_BY_DOWNSAMPLING = True # 플래그로 제어
                if DENOISE_BY_DOWNSAMPLING:
                    w, h = img.size
                    img = img.resize((w // 2, h // 2), resample=Image.LANCZOS)

                try:
                    if MODEL_TYPE == "AuraSR" and aura_model:
                        # Use overlapped method to eliminate tile boundary artifacts
                        img_sr = aura_model.upscale_4x_overlapped(img)
                        img_enhanced = img_sr.resize((standard_w, standard_h), resample=Image.LANCZOS)
                    elif MODEL_TYPE == "SwinIR" and swin_model:
                        inputs = swin_processor(img, return_tensors="pt").to("cuda")
                        with torch.no_grad():
                            outputs = swin_model(**inputs)
                        img_sr = transforms.ToPILImage()(outputs.reconstruction.data.squeeze().cpu().clamp(0, 1))
                        img_enhanced = img_sr.resize((standard_w, standard_h), resample=Image.LANCZOS)
                except Exception as e:
                    print(f"      Warning: {MODEL_TYPE} SR failed for plot {row_val}_{col_val}: {e}")

                if img_enhanced is None:
                    # Fallback to high-quality Lanczos interpolation
                    img_enhanced = img.resize((standard_w, standard_h), resample=Image.LANCZOS)

                if False:
                    # Post-processing: Sharpening and Contrast enhancement to combat orthophoto blur
                    img_enhanced = img_enhanced.filter(ImageFilter.UnsharpMask(radius=1.5, percent=150, threshold=3))
                    enhancer = ImageEnhance.Contrast(img_enhanced)
                    img_enhanced = enhancer.enhance(1.1)  # 10% contrast boost

                # Save as JPG with high quality
                img_enhanced.save(target_img, "JPEG", quality=95)

                # 7. Save Debug Image with Overlays (Using the enhanced image)
                if generate_debug_images:
                    try:
                        debug_img = img_enhanced.copy().convert("RGB")
                        draw = ImageDraw.Draw(debug_img)

                        # Calculate scale factors between original annotation size and enhanced image size
                        # This ensures DAP 10 bounding boxes align with images of different resolutions
                        scale_x = img_enhanced.width / img_w
                        scale_y = img_enhanced.height / img_h

                        # Draw COCO bounding boxes (re-scaled to current image dimensions)
                        for p in plants:
                            if 'bbox' in p:
                                px, py, pw, ph = p['bbox']
                                scaled_bbox = [px * scale_x, py * scale_y, (px+pw) * scale_x, (py+ph) * scale_y]
                                draw.rectangle(scaled_bbox, outline="red", width=2)

                        # Draw Info Text
                        chl_str = f"{chl_val:.2f}" if chl_val is not None else "N/A"
                        info_text = (
                            f"DAP {dap}\n"
                            f"Sun: El={sun_el:.2f}, Az={sun_az:.2f}\n"
                            f"Plants: {len(plants)}\n"
                            f"Chl: {chl_str}"
                        )
                        
                        # Replace generic drawing with premium helper
                        debug_img = draw_premium_info_box(debug_img, info_text, font_path=PREMIUM_FONT)

                        debug_img.save(DEBUG_DIR / f"{stem}_debug.jpg", "JPEG", quality=85)
                        
                        # Keep track for final montage
                        debug_sequence_images.append({
                            'img': debug_img,
                            'dap': dap
                        })
                    except Exception as e:
                        print(f"      Warning: Failed to save debug image: {e}")
                
            dataset_count += 1
            total_count += 1
            
            # Periodic logging of sun position changes
            if col_val == 1 or col_val == 14:
                 print(f"    - Plot {row_val}_{col_val} | Time: {dt_local.strftime('%H:%M:%S')} | Elev: {sun_el:.4f} | Azim: {sun_az:.4f}")

            if generate_debug_images:
                break

        print(f"  Successfully processed {dataset_count} plots from TIF.")

    # 10. Generate Final Montage and EXIT if in debug mode
    if generate_debug_images and debug_sequence_images:
        print(f"\nConstructing final debug sequence figure (Montage)...")
        # Sort by DAP
        debug_sequence_images.sort(key=lambda x: x['dap'])
        
        # Take all available frames for the academic sequence
        frames = [d['img'] for d in debug_sequence_images]
        if frames:
            total_w = sum(f.width for f in frames)
            max_h = max(f.height for f in frames)
            
            montage = Image.new('RGB', (total_w, max_h), (255, 255, 255))
            curr_x = 0
            for f in frames:
                montage.paste(f, (curr_x, 0))
                curr_x += f.width
            
            montage_path = DEBUG_DIR / f"debug_sequence_bed{DEFAULT_DEBUG_PLOT[0]}_tier{DEFAULT_DEBUG_PLOT[1]}.jpg"
            montage.save(montage_path, "JPEG", quality=95)
            print(f"  Success! Academic sequence figure saved to: {montage_path}")
            
            print("\nDebug mode complete. Exiting immediately to bypass full dataset stats.")
            sys.exit(0)

    # 8. Generate Global params.json summarizing distributions
    if total_count > 0:
        print(f"\nGenerating global dataset params.json in {OUTPUT_DIR}...")
        try:
            with open(TEMPLATE_JSON, 'r') as f:
                global_template = json.load(f)
            
            summary = {
                "seed": global_template.get("seed", 42),
                "metadata": global_template.get("metadata", {}),
                "environment": global_template.get("environment", {}),
                "camera": global_template.get("camera", {}),
                "plant_properties": global_template.get("plant_properties", {}),
                "field": global_template.get("field", {})
            }
            
            # Convert values to distributions
            summary["metadata"]["dap"] = {
                "distribution": {"type": "categorical", "params": {"categories": sorted(list(set(stats["dap"])))}}
            }
            summary["environment"]["sun"]["elevation_degrees"] = {
                "distribution": {"type": "uniform", "params": {"min": round(min(stats["sun_el"]), 2), "max": round(max(stats["sun_el"]), 2)}}
            }
            summary["environment"]["sun"]["azimuth_degrees"] = {
                "distribution": {"type": "uniform", "params": {"min": round(min(stats["sun_az"]), 2), "max": round(max(stats["sun_az"]), 2)}}
            }
            summary["field"]["layout"]["plant_count"] = {
                "distribution": {"type": "uniform", "params": {"min": min(stats["plant_count"]), "max": max(stats["plant_count"])}}
            }
            
            if stats["chl"]:
                summary["plant_properties"]["leaf_optics"]["chlorophyll_content"] = {
                    "distribution": {"type": "uniform", "params": {"min": round(min(stats["chl"]), 2), "max": round(max(stats["chl"]), 2)}}
                }
            
            # Update resolution in global summary as fixed constants (common for the whole dataset)
            summary["camera"]["sensor"]["resolution_x"] = {
                 "distribution": {"type": "constant", "params": {"value": standard_w}}
            }
            summary["camera"]["sensor"]["resolution_y"] = {
                 "distribution": {"type": "constant", "params": {"value": standard_h}}
            }

            with open(OUTPUT_DIR / "params.json", 'w') as f:
                json.dump(summary, f, indent=4)
            print(f"  Successfully created global params.json")
        except Exception as e:
            print(f"  Warning: Failed to create global params.json: {e}")

    print(f"\nReal Dataset construction complete.")
    print(f"Total pairs generated in {OUTPUT_DIR}: {total_count}")

    # 9. Automatically select a golden set from generated samples
    #if AUTO_SELECT_GOLDEN_SET and not json_only:
    if AUTO_SELECT_GOLDEN_SET:
        if select_golden_set is None:
            print("Warning: Could not import generate_golden_set_v2.select_golden_set. Skipping golden set selection.")
        else:
            target_daps = choose_target_daps(stats["dap"])
            if len(target_daps) < 3:
                print("Warning: Need at least 3 DAPs to build a golden set. Skipping golden set selection.")
            else:
                print(f"\nSelecting golden set automatically (DAPs: {target_daps})...")
                try:
                    select_golden_set(
                        data_dir=str(OUTPUT_DIR),
                        output_json=str(OUTPUT_DIR / "golden_fewshot_set.json"),
                        output_plot=str(OUTPUT_DIR / "golden_set_distribution.png"),
                        target_daps=target_daps,
                        img_ext=".jpg",
                        debug=GOLDEN_SET_DEBUG,
                    )
                except Exception as e:
                    print(f"Warning: Golden set auto-selection failed: {e}")
    elif AUTO_SELECT_GOLDEN_SET and json_only:
        print("Skipping golden set auto-selection in --json-only mode (requires images).")


if __name__ == "__main__":
    main()
