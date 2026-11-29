#!/usr/bin/env python3
"""
Render Real Test Image Script
=============================
Takes a specific evaluation image (e.g. dap_49_plot_1_9_0000) and renders its corresponding
JSON configuration files using HELIOS. Then, assembles the original real image and the 5
rendered images from Method 1 to Method 5 into a single figure for comparison.

Supports multiple DAPs arranged in a 2-2-1 layout (Row 1: 2 DAPs, Row 2: 2 DAPs, Row 3: 1 DAP).

Usage example:
    python scripts/render_real_test_image.py \
        --bed 1 --tier 10 --daps 10 28 49 70 87 \
        --input-dir notebooks/evaluation_results/real_ortho_final/qwen3-vl_32b \
        --helios-build-dir simulator/build_release \
        --output-dir paper_figures

    python scripts/render_real_test_image.py \
        --bed 1 --tier 10 --daps 10 28 49 70 87 \
        --input-dir notebooks/evaluation_results/2025_Davis_temperature_0/real_fewshot_real_image/gemma4_31b \
        --helios-build-dir simulator/build_release \
        --output-dir notebooks/evaluation_results/2025_Davis_temperature_0/figures/rendering_test

    python scripts/render_real_test_image.py \
        --bed 2 --tier 2 --daps 10 28 49 70 87 \
        --input-dir notebooks/evaluation_results/2025_Davis_temperature_0/real_fewshot_real_image/gemma4_31b \
        --helios-build-dir simulator/build_release \
        --output-dir notebooks/evaluation_results/2025_Davis_temperature_0/figures/rendering_test

    python scripts/render_real_test_image.py  \
        --bed 2 --tier 2 --daps 10 30 50 70 90 \
        --input-dir notebooks/evaluation_results/2025_Davis_temperature_0/syn_fewshot_syn_image/gemma4_31b \
        --helios-build-dir simulator/build_release \
        --output-dir notebooks/evaluation_results/2025_Davis_temperature_0/figures/rendering_test_syn


    mamba run -n digital-crops python scripts/render_real_test_image.py \
        --bed 1 --tier 1 --daps 10 28 49 70 87 \
        --input-dir notebooks/evaluation_results/real_ortho_final/qwen3-vl_32b \
        --helios-build-dir simulator/build_ellie \
        --output-dir paper_figures


mamba run -n digital-crops python scripts/render_real_test_image.py \
    --bed 1 --tier 9 --daps 10 28 49 70 87 \
    --input-dir notebooks/evaluation_results/real_ortho_final/qwen3-vl_32b \
    --helios-build-dir simulator/build_ellie \
    --output-dir paper_figures

All paths above are relative to the repository root. `--helios-build-dir` is
optional: it defaults to `simulator/build_release` and falls back to
`Digital-Crops/projects/syntheticdata_generation/build_release` when
`simulator/build_release/main` has not been built yet.
"""

import os
import argparse
import subprocess
import glob
import json
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from notebooks.calculate_evaluation_metrics_v2 import (
    safe_extract_nested,
    to_numeric,
    _extract_all_plants,
    _calculate_smape,
    _extract_dap,
)
from scripts.prompt_generation import clean_json_fields


def default_helios_build_dir() -> Path:
    """Prefer `simulator/build_release`, fall back to the internal checkout.

    `simulator/build_release` is used as soon as it holds the compiled `main`
    executable; otherwise the build tree of the internal
    `Digital-Crops/projects/syntheticdata_generation` checkout is used.
    """
    simulator_build = PROJECT_ROOT / "simulator" / "build_release"
    legacy_build = (
        PROJECT_ROOT
        / "Digital-Crops"
        / "projects"
        / "syntheticdata_generation"
        / "build_release"
    )
    if (simulator_build / "main").is_file():
        return simulator_build
    if legacy_build.is_dir():
        return legacy_build
    return simulator_build


def _plant_location_smape(gt_plants, gen_plants):
    """
    Compute a sMAPE-like metric for plant (x, y) locations using Hungarian
    matching.  Matched pairs contribute the average of sMAPE(x) and sMAPE(y).
    Unmatched plants (when counts differ) are penalised at 200% (worst sMAPE).
    Returns None if either set is empty.
    """
    from scipy.optimize import linear_sum_assignment

    def _xy(plants):
        pts = []
        for p in plants:
            if not isinstance(p, dict):
                continue
            x, y = to_numeric(p.get("x")), to_numeric(p.get("y"))
            if x is not None and y is not None:
                pts.append((float(x), float(y)))
        return pts

    gt_pts, gen_pts = _xy(gt_plants), _xy(gen_plants)
    if not gt_pts or not gen_pts:
        return None

    n_gt, n_gen = len(gt_pts), len(gen_pts)
    # Build cost matrix of per-pair sMAPE averages
    cost = np.zeros((n_gt, n_gen))
    for i, (gx, gy) in enumerate(gt_pts):
        for j, (px, py) in enumerate(gen_pts):
            cost[i, j] = (_calculate_smape(gx, px) + _calculate_smape(gy, py)) / 2.0

    row_ind, col_ind = linear_sum_assignment(cost)
    matched_smape = cost[row_ind, col_ind].tolist()

    # Penalty for unmatched plants
    n_unmatched = abs(n_gt - n_gen)
    matched_smape.extend([200.0] * n_unmatched)

    return float(np.mean(matched_smape))


def calculate_avg_smape(gt_json_path, gen_json_path):
    """
    Calculate the average symmetric absolute percentage error (sMAPE) across
    all available parameters between a ground-truth JSON and a generated JSON.

    Parameters compared: dap, plant_count, plant_locations (x, y),
    sun_elevation, sun_azimuth, chlorophyll.
    """
    try:
        with open(gt_json_path, 'r') as f:
            gt = json.load(f)
        with open(gen_json_path, 'r') as f:
            gen = json.load(f)
        gt = clean_json_fields(gt)
        gen = clean_json_fields(gen)

        smape_values = []

        # DAP
        gt_dap = _extract_dap(gt)
        gen_dap = _extract_dap(gen)
        if gt_dap is not None and gen_dap is not None:
            smape_values.append(_calculate_smape(gt_dap, gen_dap))

        # Plant count
        gt_plants = _extract_all_plants(gt)
        gen_plants = _extract_all_plants(gen)
        gt_pc, gen_pc = float(len(gt_plants)), float(len(gen_plants))
        smape_values.append(_calculate_smape(gt_pc, gen_pc))

        # Plant locations (x, y) via Hungarian matching
        loc_smape = _plant_location_smape(gt_plants, gen_plants)
        if loc_smape is not None:
            smape_values.append(loc_smape)

        # Continuous parameters
        param_paths = [
            ["environment", "sun", "elevation_degrees"],
            ["environment", "sun", "azimuth_degrees"],
            ["plant_properties", "leaf_optics", "chlorophyll_content"],
        ]
        for path in param_paths:
            gt_v = to_numeric(safe_extract_nested(gt, path))
            gen_v = to_numeric(safe_extract_nested(gen, path))
            if gt_v is not None and gen_v is not None:
                smape_values.append(_calculate_smape(gt_v, gen_v))

        if not smape_values:
            return None
        return float(np.mean(smape_values))
    except Exception as e:
        print(f"Error calculating avg sMAPE: {e}")
        return None

def run_helios(json_path: Path, helios_build_dir: Path, output_dir: Path, override_obj_ground: bool = False, override_exposure: bool = False):
    """Run HELIOS on the given JSON parameter file."""
    import json
    
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    stem = json_path.stem
    actual_json_path = json_path
    
    if override_obj_ground or override_exposure:
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            if override_obj_ground:
                if "environment" not in data:
                    data["environment"] = {}
                if "soil" not in data["environment"]:
                    data["environment"]["soil"] = {}
                data["environment"]["soil"]["use_obj_ground"] = True
                
            if override_exposure:
                if "camera" not in data:
                    data["camera"] = {}
                if "sensor" not in data["camera"]:
                    data["camera"]["sensor"] = {}
                data["camera"]["sensor"]["exposure_mode"] = "ISO"
            
            # Save modified JSON
            modified_json_path = output_dir / f"{stem}_override.json"
            with open(modified_json_path, 'w') as f:
                json.dump(data, f, indent=4)
            
            actual_json_path = modified_json_path
        except Exception as e:
            print(f"Failed to apply overrides for {stem}: {e}")

    # Run HELIOS main
    # HELIOS command: ./main -f <json_path> --xml -o <output_dir> -n <name>
    command = ["./main", "-f", str(actual_json_path.absolute()), "--xml", "-o", str(output_dir.absolute()), "-n", stem]
    
    print(f"Running HELIOS for {stem}...")
    try:
        result = subprocess.run(command, cwd=str(helios_build_dir.absolute()), capture_output=True, text=True)
        if result.returncode != 0:
            print(f"HELIOS execution failed for {stem} (exit code {result.returncode}):")
            if result.stdout.strip():
                print("[stdout]:", result.stdout)
            if result.stderr.strip():
                print("[stderr]:", result.stderr)
            return False
        return True
    except Exception as e:
        print(f"Error running HELIOS: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Render HELIOS comparisons for an image")
    parser.add_argument("--image-stems", type=str, nargs="+", help="List of base names of the images (e.g., dap_49_plot_1_9_0000)")
    parser.add_argument("--bed", type=int, help="Plot bed number")
    parser.add_argument("--tier", type=int, help="Plot tier number")
    parser.add_argument("--daps", type=int, nargs="+", help="List of DAPs (e.g., 10 28 49 70 87)")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory containing the JSON files")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Root dataset directory to search for real images (searched recursively). Falls back to --input-dir if not set or not found.")
    parser.add_argument("--helios-build-dir", type=str, default=None,
                        help="Path to HELIOS build directory (default: simulator/build_release, falling back to Digital-Crops/projects/syntheticdata_generation/build_release)")
    parser.add_argument("--output-dir", type=str, default="paper_figures", help="Output directory for the final figure")
    parser.add_argument("--skip-render", action="store_true", help="Skip the rendering step if images are already generated")
    parser.add_argument("--render-input", action="store_true", help="Render the input image from ground truth JSON instead of searching for a real image file.")
    parser.add_argument("--override-obj-ground", action="store_true", help="Override use_obj_ground to true in all JSON files before rendering.")
    parser.add_argument("--override-exposure", action="store_true", help="Override camera exposure_mode to ISO to use the dynamic ISO and shutter speed with sun elevation correction instead of auto-exposure.")
    parser.add_argument(
        "--methods", type=str, nargs="+", default=["all"],
        help=(
            "Methods to render. Use 'all' for all methods (default), or specify method "
            "numbers (1-5) or names. E.g.: --methods 4 5  or  --methods Method4_+FewshotImages"
        )
    )
    
    args = parser.parse_args()
    
    # Logic to handle either image-stems or bed/tier/daps
    if args.image_stems:
        image_stems = args.image_stems
    elif args.bed is not None and args.tier is not None and args.daps:
        image_stems = [f"dap_{dap}_plot_{args.bed}_{args.tier}_0000" for dap in args.daps]
    else:
        parser.error("Either --image-stems or all of (--bed, --tier, and --daps) must be provided.")
    
    input_dir = Path(args.input_dir)
    helios_dir = Path(args.helios_build_dir) if args.helios_build_dir else default_helios_build_dir()
    output_dir = Path(args.output_dir)
    dataset_dir = Path(args.dataset_dir) if args.dataset_dir else None
    
    if not input_dir.exists():
        print(f"Error: Input directory {input_dir} does not exist.")
        return
        
    if not helios_dir.exists():
        print(f"Error: HELIOS directory {helios_dir} does not exist.")
        return
        
    os.makedirs(output_dir, exist_ok=True)
    
    # All known methods (ordered)
    ALL_METHODS = [
        "Method1_Baseline",
        "Method2_+Schema",
        "Method3_+FewshotJSON",
        "Method4_+FewshotImages",
        "Method5_+Grounding",
    ]
    ALL_METHOD_LABELS = [
        "M1:Base Prompt",
        "M2:+JSON Schema",
        "M3:+JSON Examples",
        "M4:+Image Examples",
        "M5:+Grounding Hint",
    ]

    # Resolve --methods argument
    if args.methods == ["all"]:
        methods = ALL_METHODS[:]
        method_labels = ["Real Input Image", "GT Render"] + ALL_METHOD_LABELS
    else:
        methods = []
        for m in args.methods:
            if m == "all":
                methods = ALL_METHODS[:]
                break
            elif m.isdigit() and 1 <= int(m) <= 5:
                methods.append(ALL_METHODS[int(m) - 1])
            elif m in ALL_METHODS:
                methods.append(m)
            else:
                print(f"Warning: Unknown method '{m}', skipping. Valid values: all, 1-5, or method names.")
        # Deduplicate while preserving order
        seen = set()
        methods = [x for x in methods if not (x in seen or seen.add(x))]
        method_labels = ["Real Input Image", "GT Render"] + [ALL_METHOD_LABELS[ALL_METHODS.index(m)] for m in methods]

    print(f"Rendering methods: {methods}")
    
    # Prepare data for each stem
    all_rows_data = []
    
    for stem in image_stems:
        stem_data = {"stem": stem}
        rendered_image_paths = []
        method_json_paths = []  # generated JSON for each method
        
        # Render each method
        for method in methods:
            json_file = input_dir / f"{stem}_{method}.json"
            rendered_image = output_dir / f"{stem}_{method}_0000.jpeg"
            
            if not args.skip_render:
                if rendered_image.exists():
                    print(f"Skipping render for {method} ({stem}) - image already exists.")
                elif json_file.exists():
                    success = run_helios(json_file, helios_dir, output_dir, args.override_obj_ground, args.override_exposure)
                    if not success:
                        print(f"Failed to render {method} for {stem}")
                else:
                    print(f"JSON configuration for {method} not found: {json_file}")
            
            rendered_image_paths.append(rendered_image)
            method_json_paths.append(json_file if json_file.exists() else None)
        
        # Ground truth JSON path
        gt_json_path = input_dir / f"{stem}_ground_truth.json"
        if not gt_json_path.exists():
            print(f"Warning: ground truth JSON not found for {stem}: {gt_json_path}")
            gt_json_path = None

        # Render ground truth render (GT Render column)
        gt_render_path = None
        if gt_json_path is not None:
            rendered_gt_image = output_dir / f"{stem}_ground_truth_0000.jpeg"
            if not args.skip_render:
                if rendered_gt_image.exists():
                    print(f"Skipping render for Ground Truth ({stem}) - image already exists.")
                else:
                    success = run_helios(gt_json_path, helios_dir, output_dir, args.override_obj_ground, args.override_exposure)
                    if not success:
                        print(f"Failed to render Ground Truth for {stem}")
            
            if rendered_gt_image.exists():
                gt_render_path = rendered_gt_image
                print(f"Using rendered ground truth image: {gt_render_path}")

        real_image_path = None
        # Real image path — search dataset_dir recursively first, then fall back to input_dir
        if dataset_dir and dataset_dir.exists():
            for ext in ("png", "jpeg", "jpg"):
                matches = list(dataset_dir.rglob(f"{stem}.{ext}"))
                if matches:
                    real_image_path = matches[0]  # take the first hit
                    print(f"Found real image in dataset: {real_image_path}")
                    break
        if real_image_path is None:
            # Fallback: look directly in input_dir
            for ext in ("png", "jpeg", "jpg"):
                candidate = input_dir / f"{stem}.{ext}"
                if candidate.exists():
                    real_image_path = candidate
                    break
        if real_image_path is None:
            print(f"Warning: real/input image not found for {stem}")

        stem_data["real_image"] = real_image_path
        stem_data["gt_render"] = gt_render_path
        stem_data["renders"] = rendered_image_paths
        stem_data["gt_json"] = gt_json_path
        stem_data["method_jsons"] = method_json_paths
        all_rows_data.append(stem_data)

    num_stems = len(all_rows_data)
    if num_stems == 0:
        print("No stems provided.")
        return

    # -----------------------------------------------------------------------
    # 5-row × 6-column grid layout
    #   Rows    = one per DAP (up to 5)
    #   Columns = Real Image + 5 Methods
    #   Left margin column  → DAP labels
    #   Bottom row of text  → method labels (drawn via fig.text)
    # -----------------------------------------------------------------------
    NUM_COLS = 2 + len(methods)  # Real Image + GT Render + methods
    NUM_ROWS = min(num_stems, 5)

    # Image aspect ratio: rendered HELIOS images are tall (portrait).
    # Use a fixed per-cell size so every cell is consistently sized.
    cell_w = 1.5   # inches per column
    cell_h = 3.5   # inches per row (tall portrait images)
    label_left = 0.8   # extra left margin for DAP labels (inches)
    label_bottom = 0.5 # extra bottom margin for method labels (inches)

    fig_w = label_left + NUM_COLS * cell_w
    fig_h = label_bottom + NUM_ROWS * cell_h

    # Track average sMAPE metrics for all rows and methods
    smape_matrix = np.full((NUM_ROWS, NUM_COLS), np.nan)

    fig, axes = plt.subplots(
        NUM_ROWS, NUM_COLS,
        figsize=(fig_w, fig_h),
    )
    # Ensure axes is always 2-D
    if NUM_ROWS == 1:
        axes = axes[None, :]

    # Tight spacing between images; leave room for labels via subplots_adjust
    plt.subplots_adjust(
        left   = label_left / fig_w,
        right  = 1.0,
        bottom = label_bottom / fig_h,
        top    = 1.0,
        hspace = 0.04,
        wspace = 0.04,
    )

    for row_idx, stem_data in enumerate(all_rows_data):
        if row_idx >= NUM_ROWS:
            break

        images_to_draw = [stem_data["real_image"], stem_data["gt_render"]] + stem_data["renders"]
        dap_label = stem_data["stem"].split('_')[1]  # e.g. "49"

        for col_idx, img_path in enumerate(images_to_draw):
            ax = axes[row_idx, col_idx]
            if img_path and Path(img_path).exists():
                try:
                    img = Image.open(img_path)
                    ax.imshow(img)
                    
                    # Calculate average sMAPE for rendered images (columns 2 to 6 if 5 methods)
                    if col_idx >= 2 and stem_data["gt_json"] and stem_data["method_jsons"][col_idx - 2]:
                        smape_val = calculate_avg_smape(stem_data["gt_json"], stem_data["method_jsons"][col_idx - 2])
                        if smape_val is not None:
                            smape_matrix[row_idx, col_idx] = smape_val
                            # Individual avg sMAPE label inside the image
                            ax.text(
                                0.041, 0.985, f"sMAPE: {smape_val:.1f}%",
                                transform=ax.transAxes,
                                ha='left', va='top',
                                fontsize=10, fontweight='bold',
                                color='black',
                                bbox=dict(facecolor='white', alpha=1.0, edgecolor='black', linewidth=0.5, pad=3, boxstyle='square,pad=0.2')
                            )
                except Exception as e:
                    ax.text(0.5, 0.5, 'Error', ha='center', va='center',
                            transform=ax.transAxes, fontsize=8)
            else:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                        transform=ax.transAxes, color='gray', fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
                spine.set_edgecolor('#cccccc')

        # DAP row label on the left, vertically centred in the row
        ax0 = axes[row_idx, 0]
        # Use figure-level coordinates: compute the vertical centre of this row
        fig.text(
            label_left / fig_w * 0.45,          # x: in the left margin
            ax0.get_position().y0 + ax0.get_position().height / 2,  # y: row centre
            f"{dap_label} DAP",
            ha='center', va='center',
            fontsize=11, fontweight='normal',
            rotation=0,
        )

    # Calculate mean avg-sMAPE per method (columns 2 to 6 if 5 methods)
    mean_smapes = np.nanmean(smape_matrix, axis=0)

    # Method labels at the bottom, centred under each column
    for col_idx, label in enumerate(method_labels):
        ax = axes[NUM_ROWS - 1, col_idx]
        pos = ax.get_position()
        
        # Append mean avg-sMAPE to the label if applicable
        final_label = label
        if col_idx >= 2 and not np.isnan(mean_smapes[col_idx]):
            final_label += f"\nMean sMAPE {mean_smapes[col_idx]:.1f}%"
            
        fig.text(
            pos.x0 + pos.width / 2,
            label_bottom / fig_h * 0.4,
            final_label,
            ha='center', va='center',
            fontsize=10, fontweight='normal',
            linespacing=1.2
        )

    combined_stem = "_".join([s.split('_')[1] for s in image_stems[:5]])
    bed_tier_prefix = ""
    if args.bed is not None and args.tier is not None:
        bed_tier_prefix = f"bed{args.bed}_tier{args.tier}_"
    final_figure_path = output_dir / f"comparison_{bed_tier_prefix}dap_{combined_stem}.png"
    plt.savefig(final_figure_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved final figure to {final_figure_path}")

if __name__ == "__main__":
    main()
