"""
Ollama Batch Inference Script for SLURM
=======================================
Runs Ollama inference on a subset of images (start_idx to end_idx).

Usage:
    python ollama_batch_inference.py --start 0 --end 20 --model qwen3-vl:8b --method 1
    
Arguments:
    --start: Start index (inclusive)
    --end: End index (exclusive)
    --model: Model name (default: qwen3-vl:8b)
    --method: Method number 1-5 (default: all methods)
    --output-dir: Output directory (default: evaluation_results/<model>)
"""

import os
import sys

import json
import base64

import time
import random

import copy
import argparse

import shutil
import numpy as np

import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from collections import defaultdict
from datetime import datetime
from skimage import measure
import re

import requests
from PIL import Image
import geopandas as gpd

import rasterio
from rasterio.mask import mask
from shapely.geometry import mapping
import pytz

from datetime import datetime, timedelta, timezone, date
import math

try:
    import pvlib
    HAS_PVLIB = True
except ImportError:
    HAS_PVLIB = False

def calculate_sun_position(date_time, latitude, longitude, use_pvlib=True):
    if isinstance(date_time, str):
        date_time = datetime.fromisoformat(date_time)
    
    if use_pvlib and HAS_PVLIB:
        try:
            import pandas as pd
            solpos = pvlib.solarposition.get_solarposition(
                time=pd.DatetimeIndex([date_time]), 
                latitude=latitude, 
                longitude=longitude
            )
            return {
                'elevation_degrees': float(solpos['elevation'].iloc[0]),
                'azimuth_degrees': float(solpos['azimuth'].iloc[0])
            }
        except Exception as e:
            print(f"pvlib exception: {e}")
            pass
            
    # Fallback basic astro formula
    try:
        dt = date_time.astimezone(timezone.utc)
    except:
        dt = date_time
    
    # Julian day calculation
    year, month, day = dt.year, dt.month, dt.day
    hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
    
    if month <= 2:
        year -= 1
        month += 12
        
    A = math.floor(year / 100)
    B = 2 - A + math.floor(A / 4)
    JD = math.floor(365.25 * (year + 4716)) + math.floor(30.6001 * (month + 1)) + day + B - 1524.5
    JD += hour / 24.0
    
    T = (JD - 2451545.0) / 36525.0
    L0 = (280.46646 + 36000.76983 * T + 0.0003032 * T * T) % 360
    M = (357.52911 + 35999.05029 * T - 0.0001537 * T * T) % 360
    M_rad = math.radians(M)
    
    C = (1.914602 - 0.004817 * T - 0.000014 * T * T) * math.sin(M_rad)
    C += (0.019993 - 0.000101 * T) * math.sin(2 * M_rad)
    C += 0.000289 * math.sin(3 * M_rad)
    
    theta = L0 + C
    omega = 125.04 - 1934.136 * T
    lambda_sun = theta - 0.00569 - 0.00478 * math.sin(math.radians(omega))
    lambda_rad = math.radians(lambda_sun)
    
    epsilon = 23.0 + 26.0/60.0 + 21.448/3600.0
    epsilon -= (46.8150 * T + 0.00059 * T * T - 0.001813 * T * T * T) / 3600.0
    epsilon_rad = math.radians(epsilon)
    
    sin_dec = math.sin(epsilon_rad) * math.sin(lambda_rad)
    declination = math.degrees(math.asin(sin_dec))
    
    GMST = (280.46061837 + 360.98564736629 * (JD - 2451545.0) + 0.000387933 * T * T - T * T * T / 38710000.0) % 360
    hour_angle = (GMST + longitude - L0 - C) % 360
    if hour_angle > 180:
        hour_angle -= 360
        
    lat_rad = math.radians(latitude)
    dec_rad = math.radians(declination)
    ha_rad = math.radians(hour_angle)
    
    sin_elevation = (math.sin(lat_rad) * math.sin(dec_rad) + math.cos(lat_rad) * math.cos(dec_rad) * math.cos(ha_rad))
    elevation = math.degrees(math.asin(sin_elevation))
    
    cos_azimuth = ((math.sin(dec_rad) - math.sin(lat_rad) * sin_elevation) / (math.cos(lat_rad) * math.cos(math.radians(elevation))))
    cos_azimuth = max(-1.0, min(1.0, cos_azimuth))
    azimuth = math.degrees(math.acos(cos_azimuth))
    
    if hour_angle > 0:
        azimuth = 360 - azimuth
        
    return {
        'elevation_degrees': elevation,
        'azimuth_degrees': azimuth
    }

def get_plot_centroid(geojson_path, req_row, req_col):
    with open(geojson_path, 'r') as f:
        data = json.load(f)
    for feat in data['features']:
        p = feat['properties']
        if p.get('row') == req_row and p.get('column') == req_col:
            coords = feat['geometry']['coordinates'][0]
            lons = [c[0] for c in coords]
            lats = [c[1] for c in coords]
            return sum(lats)/len(lats), sum(lons)/len(lons)
    return 38.5449, -121.7405

def _haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi, dlambda = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

def get_plot_dimensions_meters(geojson_path, req_row, req_col):
    with open(geojson_path, 'r') as f:
        data = json.load(f)
    for feat in data['features']:
        p = feat['properties']
        if p.get('row') == req_row and p.get('column') == req_col:
            coords = feat['geometry']['coordinates'][0]
            lons = [c[0] for c in coords]
            lats = [c[1] for c in coords]
            min_lon, max_lon = min(lons), max(lons)
            min_lat, max_lat = min(lats), max(lats)
            mid_lat = (min_lat + max_lat) / 2.0
            mid_lon = (min_lon + max_lon) / 2.0
            width_m = _haversine_m(mid_lat, min_lon, mid_lat, max_lon)
            height_m = _haversine_m(min_lat, mid_lon, max_lat, mid_lon)
            return width_m, height_m
    return 1.0, 1.5

_TIF_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:-(\d{2}):(\d{2}):(\d{2}))?-RGB\.tif$")

def _normalize_planting_date(planting_date_value):
    """Return a datetime.date for str/date/datetime inputs."""
    if isinstance(planting_date_value, datetime):
        return planting_date_value.date()
    if isinstance(planting_date_value, date):
        return planting_date_value
    if isinstance(planting_date_value, str):
        return date.fromisoformat(planting_date_value)
    raise TypeError(
        f"planting_date_str must be str/date/datetime, got {type(planting_date_value).__name__}"
    )

def get_flight_datetime_for_dap(dap, planting_date_str, daps_dir):
    try:
        import pytz
        tz = pytz.timezone("America/Los_Angeles")
    except:
        tz = None
    p_date = _normalize_planting_date(planting_date_str)
    f_date = p_date + timedelta(days=dap)
    f_date_str = f_date.strftime("%Y-%m-%d")
    
    # scan dir
    for tif in Path(daps_dir).glob("*-RGB.tif"):
        m = _TIF_PATTERN.match(tif.name)
        if not m: continue
        
        dp = m.group(1)
        if dp != f_date_str: continue

        # Extract time if present, otherwise default to 12:00:00 (Solar Noon approximation)
        hh = int(m.group(2)) if m.group(2) else 12
        mm = int(m.group(3)) if m.group(3) else 0
        ss_raw = int(m.group(4)) if m.group(4) else 0
        ss = min(ss_raw, 59)

        if tz:
            ldt = tz.localize(datetime(f_date.year, f_date.month, f_date.day, hh, mm, ss))
            return ldt.astimezone(timezone.utc)
        else:
            local_dt = datetime(f_date.year, f_date.month, f_date.day, hh, mm, ss)
            return local_dt.replace(tzinfo=timezone.utc) - timedelta(hours=-7)
    return None

def get_gt_sun_position_from_filename(stem, geojson_path=None, daps_dir=None, planting_date_str=None):
    # Default paths for 2025 Davis context if not provided
    if geojson_path is None:
        geojson_path = Path(__file__).resolve().parent.parent / "data/raw/2025_Davis/Plot-Boundary-WGS84.geojson"
    if daps_dir is None:
        daps_dir = Path(__file__).resolve().parent.parent / "data/raw/2025_Davis/real_data/daps"
    if planting_date_str is None:
        planting_date_str = "2025-05-27"

    m = re.match(r"^dap_(\d+)_plot_(\d+)_(\d+)", stem)
    if not m: return None, None
    dap, row, col = int(m.group(1)), int(m.group(2)), int(m.group(3))
    
    lat, lon = get_plot_centroid(geojson_path, row, col)
    dt_utc = get_flight_datetime_for_dap(dap, planting_date_str, daps_dir)
    if not dt_utc: return None, None
    
    sol = calculate_sun_position(dt_utc, lat, lon)
    return sol['elevation_degrees'], sol['azimuth_degrees']

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # scripts/ -> project root

DATA_DIR = None  # Will be set via command line argument

DAP_VALUES = [10, 30, 50, 70, 90]

FEWSHOT_DAP_VALUES = [10, 50, 90]

STRUCTURED_SCHEMA = None

JSON_TEMPLATE = None

USE_STRUCTURED_OUTPUTS = False

BASELINE_GT_CACHE = {}  # plot_idx -> {plants, width, height}

class DroneOrthoDataset:
    """Dataset class for processing georeferenced drone orthophotos."""
    
    def __init__(
        self,
        ortho_path,
        geojson_path,
        working_crs="EPSG:32610",  # Default for Davis if geographic
        debug=False
    ):
        self.ortho_path = Path(ortho_path)
        self.geojson_path = Path(geojson_path)
        self.debug = debug
        
        with rasterio.open(self.ortho_path) as src:
            self.ortho_crs = src.crs
            self.ortho_transform = src.transform
            if self.ortho_crs.is_geographic:
                self.needs_reprojection = True
                self.working_crs = working_crs
            else:
                self.needs_reprojection = False
                self.working_crs = self.ortho_crs
            
            from rasterio.warp import calculate_default_transform
            if self.needs_reprojection:
                transform, width, height = calculate_default_transform(
                    src.crs, self.working_crs, src.width, src.height, *src.bounds
                )
                self.pixel_size = (abs(transform.a) + abs(transform.e)) / 2
            else:
                self.pixel_size = (abs(src.transform.a) + abs(src.transform.e)) / 2

        self.plots_gdf = gpd.read_file(self.geojson_path)
        if self.plots_gdf.crs != self.working_crs:
            self.plots_gdf = self.plots_gdf.to_crs(self.working_crs)
        
        # Sort by bed first, then by row (row-major order)
        # This ensures: bed 0 row 1, bed 0 row 2, ..., then bed 1 row 1, bed 1 row 2, ...
        self.plots_gdf['_bed_sort'] = self.plots_gdf.apply(lambda x: x.get('bed', x.get('column', 0)), axis=1)
        self.plots_gdf['_row_sort'] = self.plots_gdf.apply(lambda x: x.get('row', 0), axis=1)
        self.plots_gdf = self.plots_gdf.sort_values(by=['_bed_sort', '_row_sort']).reset_index(drop=True)
        
        self._files = []
        for idx, row in self.plots_gdf.iterrows():
            self._files.append({
                'idx': idx,
                'geometry': row.geometry,
                'bed': row.get('bed', row.get('column', idx)),
                'row': row.get('row', 0),
                'properties': dict(row.drop('geometry'))
            })

    def __len__(self):
        return len(self._files)

    def __getitem__(self, i):
        from rasterio.warp import reproject, Resampling
        entry = self._files[i]
        with rasterio.open(self.ortho_path) as src:
            if self.needs_reprojection:
                geom_src_crs = gpd.GeoSeries([entry['geometry']], crs=self.working_crs).to_crs(src.crs)[0]
                geom = [mapping(geom_src_crs)]
                out_image, out_transform = mask(src, geom, crop=True)
                
                from rasterio.warp import calculate_default_transform
                dst_transform, dst_width, dst_height = calculate_default_transform(
                    src.crs, self.working_crs, out_image.shape[2], out_image.shape[1],
                    *rasterio.transform.array_bounds(out_image.shape[1], out_image.shape[2], out_transform)
                )
                dst_image = np.zeros((out_image.shape[0], dst_height, dst_width), dtype=out_image.dtype)
                for b in range(out_image.shape[0]):
                    reproject(out_image[b], dst_image[b], src_transform=out_transform, src_crs=src.crs,
                              dst_transform=dst_transform, dst_crs=self.working_crs, resampling=Resampling.bilinear)
                out_image = dst_image
            else:
                geom = [mapping(entry['geometry'])]
                out_image, out_transform = mask(src, geom, crop=True)
            
            out_image = np.transpose(out_image, (1, 2, 0))
            img = Image.fromarray(out_image[:, :, :3].astype(np.uint8))
        return img, entry

    def localize_plants(self, idx, thresh=None, min_size=50):
        img, meta = self[idx]
        img_np = np.array(img)
        r, g, b = img_np[..., 0], img_np[..., 1], img_np[..., 2]
        denom = (r + g + b).astype(np.float32) + 1e-6
        exg = (2.0 * g - r - b) / denom
        
        exg_norm = ((np.clip(exg, -1, 1) + 1) * 127.5).astype(np.uint8)
        _, bin_mask = cv2.threshold(exg_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel, iterations=2)
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        labels = measure.label(bin_mask, connectivity=2)
        refined_plants = []
        for prop in measure.regionprops(labels):
            if prop.area < min_size: continue
            y1, x1, y2, x2 = prop.bbox
            center = [(x1 + x2) / 2.0, (y1 + y2) / 2.0]
            
            # Map to meters relative to plot center
            factor = self.pixel_size
            plot_center_x = img_np.shape[1] / 2
            plot_center_y = img_np.shape[0] / 2
            center_m = [(center[0] - plot_center_x) * factor, -(center[1] - plot_center_y) * factor]
            
            refined_plants.append({
                'center': center,
                'bbox': [x1, y1, x2 - x1, y2 - y1],  # [x, y, w, h] for COCO
                'center_m': center_m
            })
        return refined_plants

def load_coco_rectangles(json_path: Path) -> Tuple[List[Dict[str, Any]], int, int]:
    """
    Load plant bounding boxes from COCO/Labelme format JSON file.
    
    Args:
        json_path: Path to the COCO JSON annotation file
        
    Returns:
        tuple containing:
        - List of dictionaries containing plant information:
          - center: (x, y) center coordinates in pixels
          - bbox: [x1, y1, width, height] bounding box
          - center_pixel: (x, y) tuple for backward compatibility
        - imageWidth: width of the original image
        - imageHeight: height of the original image
    """
    if not json_path.exists():
        return [], 0, 0
    
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        plants = []
        shapes = data.get('shapes', [])
        image_w = data.get('imageWidth', 0)
        image_h = data.get('imageHeight', 0)
        
        for shape in shapes:
            if shape.get('shape_type') == 'rectangle' and shape.get('label') == 'plant':
                points = shape['points']
                # Points: [[x1, y1], [x2, y2]]
                x1, y1 = points[0]
                x2, y2 = points[1]
                
                # Ensure correct order
                x_min, x_max = min(x1, x2), max(x1, x2)
                y_min, y_max = min(y1, y2), max(y1, y2)
                
                # Calculate center
                center_x = (x_min + x_max) / 2
                center_y = (y_min + y_max) / 2
                
                plants.append({
                    'center': (center_x, center_y),
                    'center_pixel': (center_x, center_y),
                    'bbox': [x_min, y_min, x_max - x_min, y_max - y_min]  # [x, y, w, h]
                })
        
        return plants, image_w, image_h
    
    except Exception as e:
        print(f"Error loading COCO JSON from {json_path}: {e}")
        return [], 0, 0

def encode_image_to_base64(image_path):
    """Encode an image file to base64 string for Ollama API."""
    with open(image_path, 'rb') as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

METHODS = {
    1: {"name": "Method1_Baseline", "add_json_schema": False, "add_fewshot_json": False, "add_fewshot_images": False, "add_grounding_info": False},
    2: {"name": "Method2_+Schema", "add_json_schema": True, "add_fewshot_json": False, "add_fewshot_images": False, "add_grounding_info": False},
    3: {"name": "Method3_+FewshotJSON", "add_json_schema": True, "add_fewshot_json": True, "add_fewshot_images": False, "add_grounding_info": False},
    4: {"name": "Method4_+FewshotImages", "add_json_schema": True, "add_fewshot_json": False, "add_fewshot_images": True, "add_grounding_info": False},
    5: {"name": "Method5_+Grounding", "add_json_schema": True, "add_fewshot_json": False, "add_fewshot_images": True, "add_grounding_info": True},
}

def prepare_grounding_prompt(g: Dict[str, Any]) -> str:
    """Centralized grounding prompt string generation."""
    if not g:
        return ""
    gp = f"Ground truth hints for target image:\n"
    if 'dap' in g:
        gp += f"- Plant age: {g['dap']} DAP\n"
    if 'plant_count' in g:
        gp += f"- Plant count: {g['plant_count']} plants\n"
    
    if 'field_size_x' in g and 'field_size_y' in g:
        gp += f"- Plot dimensions: {g['field_size_x']}m x {g['field_size_y']}m x {g.get('field_size_z', 0.2)}m\n"
    if 'num_beds' in g and 'num_rows' in g:
        gp += f"- Beds/Rows: {g['num_beds']} bed(s) x {g['num_rows']} row(s)\n"
    if 'num_plots' in g:
        gp += f"- Number of plots: {g['num_plots']}\n"
    if 'sun_elevation' in g and 'sun_azimuth' in g:
        gp += f"- Sun position: {g['sun_elevation']} deg elevation, {g['sun_azimuth']} deg azimuth\n"
    
    locations = g.get('locations')
    if locations is not None:
        gp += f"- Plant approximate relative locations [0.0-1.0] (rx, ry): {locations}\n"
    
    if 'field_size_x' in g and 'field_size_y' in g:
        sx = g['field_size_x']
        sy = g['field_size_y']
        gp += f"  Convert to meters: x = (rx - 0.5) * {sx:.4f}, y = -(ry - 0.5) * {sy:.4f}\n"
    return gp

def generate_messages_for_method(
    method_num: int,
    image_path: Path,
    metadata: Dict[str, Any],
    json_template: str = "{}",
    n_examples: int = 3,
    use_baseline_gt: bool = False,
    plot_idx: Optional[int] = None,
    baseline_dataset: Optional['DroneOrthoDataset'] = None,
    coco_annotations_dir: Optional[Path] = None,
    dataset_dir: Optional[Path] = None,
    planting_date_str: str = "2025-05-27",
    ablation_no_image: bool = False,
    fewshot_dir: Optional[Path] = None
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Generates the full list of messages for a specific inference method.
    Returns: (list of messages, base_prompt)
    """
    config = METHODS.get(method_num)
    if not config:
        raise ValueError(f"Unknown method number: {method_num}")

    # 1. Prepare base prompt
    # Use a single params_distribution object for both value hints and range/distribution hints.
    # dataset-level params.json is preferred for consistency across synthetic and real datasets.
    params_distribution = load_dataset_master_params(dataset_dir) if dataset_dir else None
    if params_distribution is None:
        params_distribution = load_prompt_source_json(image_path)
    
    base_prompt = prepare_phenotyping_prompt(
        metadata, 
        json_template=json_template, 
        add_json_schema=config["add_json_schema"],
        params_distribution=params_distribution
    )

    # 2. Prepare few-shots
    fs_images, fs_jsons = None, None
    if config["add_fewshot_images"] or config["add_fewshot_json"]:
        ex = load_few_shot_examples(
            n_examples=n_examples, 
            target_image=image_path,
            dap_values=FEWSHOT_DAP_VALUES,
            dataset_dir=fewshot_dir or dataset_dir
        )
        if config["add_fewshot_images"]: fs_images = ex
        else: fs_jsons = ex

    # 3. Prepare grounding
    gp = None
    if config["add_grounding_info"]:
        g = extract_grounding_info(
            image_path, 
            use_baseline_gt=use_baseline_gt, 
            plot_idx=plot_idx,
            baseline_dataset=baseline_dataset,
            coco_annotations_dir=coco_annotations_dir,
            image_width=metadata['image_width'],
            image_height=metadata['image_height'],
            dataset_dir=dataset_dir,
            planting_date_str=planting_date_str
        )
        gp = prepare_grounding_prompt(g)

    # 4. Construct message list
    messages = construct_inference_messages(
        image_path=image_path,
        prompt=base_prompt,
        few_shot_images=fs_images,
        few_shot_jsons=fs_jsons,
        grounding_prompt=gp,
        ablation_no_image=ablation_no_image
    )
    return messages, base_prompt

def construct_inference_messages(
    image_path: Path,
    prompt: str,
    few_shot_images: Optional[List[Tuple[Path, Dict]]] = None,
    few_shot_jsons: Optional[List[Tuple[Path, Dict]]] = None,
    grounding_prompt: Optional[str] = None,
    ablation_no_image: bool = False
) -> List[Dict[str, Any]]:
    """
    Constructs a list of messages for vision model inference.
    Each message includes an 'image_path' if an image is associated with it.
    """
    # When few-shot examples exist, merge base prompt into the first user message
    # to avoid consecutive user→user turns that strict chat templates (e.g. Gemma-3) reject.
    # Structure: [user: prompt + "Example 1" + img] [assistant: json] [user: "Example 2" + img] ...
    messages = []

    # 1. Base prompt + acknowledgement (always present, ensures clean alternation)
    messages.append({"role": "user", "content": prompt})
    messages.append({"role": "assistant", "content": "OK"})

    # 2. Few-shot examples (user/assistant pairs)
    examples = few_shot_images or few_shot_jsons or []
    for i, (fs_image_path, fs_json) in enumerate(examples):
        user_msg = {"role": "user", "content": f"Example {i+1}:"}
        if few_shot_images:
            user_msg["image_path"] = fs_image_path
        messages.append(user_msg)
        messages.append({"role": "assistant", "content": json.dumps(fs_json, indent=2)})

    # 3. Final target query
    target_content = ""
    if grounding_prompt:
        target_content += f"{grounding_prompt}\n\n"
    target_content += "Answer:"
    target_msg = {"role": "user", "content": target_content}
    if not ablation_no_image:
        target_msg["image_path"] = image_path
    messages.append(target_msg)

    return messages

def safe_extract_nested(d: Dict, keys: List[str], default=None):
    """Safely extract nested dictionary value."""
    for key in keys:
        if isinstance(d, dict) and key in d:
            d = d[key]
        else:
            return default
    return d

def to_numeric(val, default=None) -> Optional[Union[int, float]]:
    """Safely convert a value to numeric (float/int). Returns default if conversion fails."""
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return val
    if isinstance(val, str):
        try:
            # Try int first, then float
            if '.' in val:
                return float(val)
            return int(val)
        except ValueError:
            return default
    return default

def parse_json_response(response_text):
    """Extract and parse JSON from model response."""
    if not response_text:
        return None
        
    try:
        # 1. Handle "Thinking" models: strip reasoning between <think> tags
        # Also handle cases where only </think> is visible because of truncation
        if "</think>" in response_text:
            response_text = response_text.split("</think>")[-1].strip()
        elif "<think>" in response_text:
            # If it starts with <think> but doesn't have </think>, 
            # might be fully thinking or truncated. Try to find the first '{' anyway.
            pass

        json_str = None
        
        # 2. Try to find JSON in markdown blocks
        if "```json" in response_text:
            start = response_text.find("```json") + 7
            end = response_text.find("```", start)
            if end != -1:
                json_str = response_text[start:end].strip()
        elif "```" in response_text:
            start = response_text.find("```") + 3
            end = response_text.find("```", start)
            if end != -1:
                json_str = response_text[start:end].strip()
        
        # 3. Fallback: find first '{' and last '}'
        if not json_str:
            start = response_text.find("{")
            end = response_text.rfind("}")
            if start != -1 and end != -1:
                json_str = response_text[start:end+1].strip()
            else:
                json_str = response_text.strip()
        
        return json.loads(json_str)
        
    except (json.JSONDecodeError, ValueError) as e:
        print(f"Failed to parse JSON: {e}")
        return None

def infer_json_schema_from_value(value, key_name=""):
    """Recursively infer JSON schema from a Python value."""
    if isinstance(value, dict):
        properties = {}
        required = []
        for k, v in value.items():
            properties[k] = infer_json_schema_from_value(v, k)
            required.append(k)
        return {
            "type": "object",
            "properties": properties,
            "required": required
        }
    elif isinstance(value, list):
        if value:
            return {
                "type": "array",
                "items": infer_json_schema_from_value(value[0], key_name)
            }
        else:
            return {"type": "array", "items": {}}
    elif isinstance(value, bool):
        return {"type": "boolean"}
    elif isinstance(value, int):
        return {"type": "integer"}
    elif isinstance(value, float):
        return {"type": "number"}
    elif isinstance(value, str):
        return {"type": "string"}
    else:
        return {"type": "string"}

def _convert_values_to_types(obj):
    """Convert actual values in JSON to type names for template display."""
    if isinstance(obj, dict):
        return {k: _convert_values_to_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        if obj:
            return [_convert_values_to_types(obj[0])]
        else:
            return []
    elif isinstance(obj, bool):
        return "boolean"
    elif isinstance(obj, int):
        return "integer"
    elif isinstance(obj, float):
        return "number"
    elif isinstance(obj, str):
        return "string"
    elif obj is None:
        return "null"
    else:
        return str(type(obj).__name__)

def build_structured_schema_from_json(json_file_path: Path) -> tuple:
    """Build JSON schema and template from a real params.json file."""
    try:
        with open(json_file_path, 'r') as f:
            real_data = json.load(f)
        
        # Clean xml and soil_color fields using centralized function
        real_data = clean_json_fields(real_data)
        
        real_data_with_reasoning = {
            "reasoning": "Visual analysis explaining parameter choices",
            **real_data
        }
        
        schema = infer_json_schema_from_value(real_data_with_reasoning)
        template_dict = _convert_values_to_types(real_data_with_reasoning)
        template_str = json.dumps(template_dict, indent=2)
        
        return schema, template_str
        
    except Exception as e:
        print(f"Error building schema: {e}")
        return None, None

def _merge_values_for_schema(values: List[Any]) -> Any:
    """Merge multiple example values into one representative value for schema inference."""
    non_none = [v for v in values if v is not None]
    if not non_none:
        return None

    if all(isinstance(v, dict) for v in non_none):
        merged = {}
        keys = set()
        for v in non_none:
            keys.update(v.keys())
        for k in sorted(keys):
            child_vals = [v.get(k) for v in non_none if isinstance(v, dict) and k in v]
            merged[k] = _merge_values_for_schema(child_vals)
        return merged

    if all(isinstance(v, list) for v in non_none):
        first_items = [v[0] for v in non_none if len(v) > 0]
        if not first_items:
            return []
        return [_merge_values_for_schema(first_items)]

    value_types = {type(v) for v in non_none}
    if value_types.issubset({int, float}):
        return float(non_none[0]) if float in value_types else int(non_none[0])

    if len(value_types) == 1:
        return non_none[0]

    return str(non_none[0])

def build_structured_schema_from_fewshot_examples(
    n_examples: int = 3,
    dap_values: Optional[List[int]] = None,
    dataset_dir: Optional[Path] = None,
    target_image: Optional[Path] = None
) -> tuple:
    """Build JSON schema/template from few-shot JSON examples, not params.json files."""
    try:
        examples = load_few_shot_examples(
            n_examples=n_examples,
            target_image=target_image,
            dap_values=dap_values,
            dataset_dir=dataset_dir
        )

        if not examples:
            print("Warning: No few-shot examples found for schema inference")
            return None, "{}"

        example_payloads = [ex[1] for ex in examples if len(ex) >= 2 and isinstance(ex[1], dict)]
        if not example_payloads:
            print("Warning: Few-shot examples missing JSON payloads for schema inference")
            return None, "{}"

        merged_example = _merge_values_for_schema(example_payloads)
        if not isinstance(merged_example, dict):
            return None, "{}"

        schema = infer_json_schema_from_value(merged_example)
        template_dict = _convert_values_to_types(merged_example)
        template_str = json.dumps(template_dict, indent=2)
        return schema, template_str
    except Exception as e:
        print(f"Error building schema from few-shot examples: {e}")
        return None, "{}"

def generate_reasoning_for_params(params: Dict) -> str:
    """Generate reasoning text from params.json matching the Output Requirements format:
    1. Sun (shadow direction, azimuth, elevation)
    2. DAP (plant development stage)
    3. Plants (count + coordinate table)
    4. Leaf optics (color analysis, PROSPECT parameters)
    """
    age = params['metadata']['dap']
    sun_az = params['environment']['sun']['azimuth_degrees']
    sun_el = params['environment']['sun']['elevation_degrees']
    leaf_pitch = params['plant_properties']['architecture']['phytomer_parameters']['leaf_pitch']
    leafopt = params['plant_properties']['leaf_optics']

    plot_width = params['field']['layout']['plot_size_x']
    plot_height = params['field']['layout']['plot_size_y']

    all_plants = [p for plot in params['field']['plots'] for p in plot['plants']]
    plant_count = len(all_plants)

    # -- 1. Sun ----------------------------------------------------------------
    shadow_dir = (sun_az + 180) % 360
    # Map shadow direction to compass label
    compass = {0: 'N', 45: 'NE', 90: 'E', 135: 'SE', 180: 'S', 225: 'SW', 270: 'W', 315: 'NW'}
    nearest = min(compass.keys(), key=lambda d: abs(d - shadow_dir))
    shadow_label = compass[nearest]

    if sun_el > 70:
        shadow_desc = "extremely short (almost none)"
        el_desc = "overhead"
    elif sun_el > 45:
        shadow_desc = "short"
        el_desc = "mid-to-high"
    elif sun_el > 30:
        shadow_desc = "medium length"
        el_desc = "mid-angle"
    else:
        shadow_desc = "long"
        el_desc = "low"

    reasoning = (
        f"1. Sun: Shadows are {shadow_desc}, pointing {shadow_label} (~{shadow_dir:.0f} deg). "
        f"Sun direction = shadow + 180 = {sun_az:.0f} deg. "
        f"{el_desc.capitalize()} sun angle; elevation ~{sun_el:.0f} deg.\n"
    )

    # -- 2. DAP ----------------------------------------------------------------
    if   age <= 20:  dap_desc = f"very small seedlings (2-4 leaves), early stage"
    elif age <= 50:  dap_desc = f"medium-sized plants in vegetative growth"
    elif age <= 90:  dap_desc = f"mature plants, likely flowering"
    else:            dap_desc = f"late-stage plants, pods likely visible"

    reasoning += (
        f"2. DAP: Plants appear as {dap_desc}, estimated ~{age} DAP.\n"
    )

    # -- 3. Plants ---------------------------------------------------------------
    locations = []
    for p in all_plants:
        x_m, y_m = p['x'], p['y']
        rx = round(max(0.0, min(1.0,  x_m / plot_width  + 0.5)), 3)
        ry = round(max(0.0, min(1.0, -y_m / plot_height + 0.5)), 3)
        locations.append((rx, ry))

    reasoning += (
        f"3. Plants: Counted {plant_count} plants.\n"
        f"  Relative locations (rx, ry): {locations}\n"
        f"  Convert to meters: x = (rx - 0.5) * {plot_width:.4f}, y = -(ry - 0.5) * {plot_height:.4f}\n"
    )

    # -- 4. Leaf optics ----------------------------------------------------------
    chl  = leafopt.get('chlorophyll_content', 0)
    car  = leafopt.get('carotenoid_content', 0)
    ant  = leafopt.get('anthocyan_content', 0)
    brn  = leafopt.get('brown_pigments', 0)
    nlay = leafopt.get('number_layers', 0)
    wmass = leafopt.get('water_mass', 0)
    dmass = leafopt.get('dry_mass', 0)
    spec = leafopt.get('specular_exponent', 0)

    if   chl >= 20.3: chl_desc = f"darker, deeper green (high chlorophyll ~{chl:.1f} μg/cm²)"
    elif chl >= 10.7: chl_desc = f"standard green (moderate chlorophyll ~{chl:.1f} μg/cm²)"
    else:            chl_desc = f"pale, yellowish green (low chlorophyll ~{chl:.1f} μg/cm²)"

    if   car >= 15: car_desc = f"yellow tints at edges (high carotenoid ~{car:.1f})"
    elif car >= 10: car_desc = f"healthy green (typical carotenoid ~{car:.1f})"
    else:           car_desc = f"pale/yellowing (low carotenoid ~{car:.1f})"

    if   ant >= 1:   ant_desc = f"purple/reddish hues (high anthocyan ~{ant:.2f})"
    elif ant > 0.1:  ant_desc = f"slight purple tint (moderate anthocyan ~{ant:.2f})"
    else:            ant_desc = f"no purple (low anthocyan ~{ant:.2f})"

    if   brn >= 0.3: brn_desc = f"brown/necrotic spots ({brn:.2f})"
    elif brn >  0.1: brn_desc = f"slight browning ({brn:.2f})"
    else:            brn_desc = f"fresh healthy leaves ({brn:.2f})"

    if   nlay >= 1.7: nlay_desc = f"thick/leathery ({nlay:.2f} layers)"
    elif nlay >= 1.4: nlay_desc = f"normal thickness ({nlay:.2f} layers)"
    else:             nlay_desc = f"thin/translucent ({nlay:.2f} layers)"

    if   wmass >= 0.02:  water_desc = f"glossy/turgid ({wmass:.3f} g/cm²)"
    elif wmass >= 0.012: water_desc = f"normal turgor ({wmass:.3f} g/cm²)"
    else:                water_desc = f"wilted/dry ({wmass:.3f} g/cm²)"

    if   spec >= 18.3: spec_desc = f"very shiny, reflective (high gloss ~{spec:.1f})"
    elif spec >= 16.7: spec_desc = f"slight gloss (moderate gloss ~{spec:.1f})"
    else:              spec_desc = f"matte, dull (low gloss ~{spec:.1f})"

    # Leaf pitch
    if   leaf_pitch >= 30:  pitch_desc = f"upward, spiky/pointy leaves (~{leaf_pitch:.0f}°)"
    elif leaf_pitch >= -20: pitch_desc = f"horizontal, plush leaves (~{leaf_pitch:.0f}°)"
    else:                   pitch_desc = f"drooping, wilted leaves (~{leaf_pitch:.0f}°)"

    reasoning += (
        f"4. Leaf optics: Leaves appear {chl_desc}. "
        f"{car_desc.capitalize()}. {ant_desc.capitalize()}. {brn_desc.capitalize()}. "
        f"Leaf structure: {nlay_desc}. Water: {water_desc}. {spec_desc.capitalize()}. "
        f"Architecture: {pitch_desc}. "
        f"Dry mass ~{dmass:.4f} g/cm2."
    )

    return reasoning

def clean_json_fields(params: Dict) -> Dict:
    """Clean XML and soil_color fields from params to avoid confusion."""
    cleaned = copy.deepcopy(params)
    
    # Clean xml fields in plants array (now nested in plots)
    if 'field' in cleaned and 'plots' in cleaned['field']:
        for plot in cleaned['field']['plots']:
            if 'plants' in plot:
                for plant in plot['plants']:
                    if 'xml' in plant:
                        del plant['xml']
    
    # Remove soil_color to avoid confusion with soil reflectivity selection
    if 'environment' in cleaned and 'soil' in cleaned['environment']:
        if 'soil_color' in cleaned['environment']['soil']:
            del cleaned['environment']['soil']['soil_color']
            
    # Simplify plant_properties: keep only chlorophyll, specular_exponent, leaf_pitch
    if 'plant_properties' in cleaned:
        pp = cleaned['plant_properties']
        
        # Prune leaf_optics
        if 'leaf_optics' in pp:
            lo = pp['leaf_optics']
            # Fields to keep
            to_keep = {'chlorophyll_content', 'specular_exponent'}
            for key in list(lo.keys()):
                if key not in to_keep:
                    del lo[key]
        
        # Prune architecture
        if 'architecture' in pp:
            arch = pp['architecture']
            if 'phytomer_parameters' in arch:
                phyt = arch['phytomer_parameters']
                for key in list(phyt.keys()):
                    if key != 'leaf_pitch':
                        del phyt[key]
            # Remove flower probability
            if 'flower_bud_break_probability' in arch:
                del arch['flower_bud_break_probability']
    
    return cleaned

def load_few_shot_examples(
    n_examples: int = 3, 
    seed: int = 42, 
    target_image: Optional[Path] = None,
    dap_values: Optional[List[int]] = None,
    golden_json_path: Optional[Path] = Path(__file__).parent / 'golden_fewshot_set.json',
    dataset_dir: Optional[Path] = None
) -> List[Tuple[Path, Dict, str]]:
    """Load few-shot examples with images, params, and descriptions."""
    
    if dap_values is None:
        dap_values = FEWSHOT_DAP_VALUES
    
    # Use provided dataset_dir or fallback to global DATA_DIR
    search_dir = Path(dataset_dir) if dataset_dir is not None else (Path(DATA_DIR) if DATA_DIR is not None else None)
    
    if search_dir is None:
        print("⚠ WARNING: search_dir (DATA_DIR) is None, cannot load few-shot examples")
        return []
    
    selected_pairs = []
    
    # Check if pre-calculated golden set JSON is present
    if golden_json_path and golden_json_path.exists():
        try:
            with open(golden_json_path, 'r') as f:
                golden_set = json.load(f)
            
            for g in golden_set:
                if dap_values and g.get('dap') not in dap_values:
                    continue
                    
                img_path = search_dir / g['img_path']
                # Construct params path dynamically instead of relying on absolute paths from json
                params_path = img_path.parent / f"{img_path.stem}_params.json"
                
                # Make sure the golden paths actually exist, and it's not the target image itself
                if img_path.exists() and params_path.exists():
                    if target_image and img_path.resolve() == target_image.resolve():
                        continue
                    # Clean JSON fields to simplify prompt scope
                    with open(params_path, 'r') as f:
                        params = json.load(f)
                    params = clean_json_fields(params)
                    selected_pairs.append((img_path, params))
                    # print(f"\n  Loaded Golden DAP {g['dap']} example: {img_path.name}")
        except Exception as e:
            print(f"Failed to load golden json: {e}")
            selected_pairs = [] # Fallback to scan if failed
            
    # If golden set was not used or failed, fallback to scanning directory
    if not selected_pairs:
        pairs_by_dap = defaultdict(list)
        
        # Group images by DAP
        for img_path in search_dir.glob("*.jpeg"):
            if target_image and img_path.resolve() == target_image.resolve():
                continue
                
            params_path = img_path.parent / f"{img_path.stem}_params.json"
            if params_path.exists():
                try:
                    with open(params_path, 'r') as f:
                        params = json.load(f)
                    dap = params['metadata']['dap']
                    pairs_by_dap[dap].append((img_path, params_path))
                except:
                    continue
        
        # Select one example from EACH DAP to ensure diverse coverage
        for dap in sorted(dap_values):  # Sort to ensure consistent order
            available = pairs_by_dap.get(dap, [])
            if available:
                # Use different seed offset for each DAP to ensure diversity
                random.seed(seed + dap)
                selected_pairs.append(random.choice(available))
                print(f"\n  Selected DAP {dap} random few-shot example: {selected_pairs[-1][0].name}")
        
        # Reset seed
        random.seed(seed)
        
    # Trim to n_examples if needed
    selected_pairs = selected_pairs[:n_examples]

    examples = []
    for img_path, params_path in selected_pairs:
        try:
            with open(params_path, 'r') as f:
                params = json.load(f)
            
            params = clean_json_fields(params)
            
            age = params['metadata']['dap']
            sun_az = params['environment']['sun']['azimuth_degrees']
            reasoning = generate_reasoning_for_params(params)
            params_with_reasoning = {
                "reasoning": reasoning,
                **params
            }
            
            examples.append((img_path, params_with_reasoning))
            
        except Exception as e:
            print(f"Error loading {params_path.name}: {e}")
            continue
    
    return examples

def extract_grounding_info(
    image_path: Path, 
    use_baseline_gt: bool = False, 
    plot_idx: int = None,
    baseline_dataset: 'DroneOrthoDataset' = None,
    coco_annotations_dir: Path = None,
    image_width: int = 0,
    image_height: int = 0,
    dataset_dir: Path = None,
    planting_date_str: str = "2025-05-27"
) -> Dict[str, Any]:
    """
    Extract ground truth grounding information for an image.
    
    Args:
        image_path: Path to the image file
        use_baseline_gt: If True, use baseline GT from BASELINE_GT_CACHE (for real_ortho mode)
        plot_idx: Plot index (required if use_baseline_gt=True)
        baseline_dataset: DroneOrthoDataset for baseline image (required if use_baseline_gt=True)
        coco_annotations_dir: Directory containing COCO JSON annotations (optional)
    """
    
    # For real_cropped, we don't have plant-level GT, only image-level metadata like DAP
    if dataset_dir and ("real_cropped" in str(dataset_dir) or "HELIOS_2024" in str(dataset_dir)):
         # Robust regex to handle dap_XX_plot_BED_ROW_orig or dap_XX_plot_BED_ROW
         m = re.search(r"dap_(\d+)_plot_(\d+)_(\d+)", image_path.stem)
         if m:
             return {
                 "dap": int(m.group(1)),
                 "bed": int(m.group(2)),
                 "row": int(m.group(3))
             }
         return {}

    # For real_ortho mode, use baseline GT plant locations
    if use_baseline_gt:
        if plot_idx is None:
            print(f"Warning: plot_idx is required for baseline GT extraction")
            return {}
        
        # Check cache first
        if plot_idx not in BASELINE_GT_CACHE:
            if baseline_dataset is None:
                print(f"Warning: baseline_dataset is required for GT extraction")
                return {}
            
            # Extract plant locations on-demand for this specific plot
            print(f"Extracting baseline GT for plot {plot_idx}...")
            try:
                baseline_image, meta = baseline_dataset[plot_idx]
                bed = meta['bed']
                row = meta['row']
                
                # Fetch physical dimensions of the plot
                try:
                    plot_width_m, plot_height_m = get_plot_dimensions_meters(str(baseline_dataset.geojson_path), row, meta.get('column', bed))
                except Exception as e:
                    print(f"Warning: Could not get dimensions from geojson, defaulting to 1x1.5m. {e}")
                    plot_width_m, plot_height_m = 1.0, 1.5
                
                # Try to load COCO annotations first (for plots 1-8)
                plants = None
                source = 'automatic_detection'
                
                if coco_annotations_dir is not None:
                    coco_json_path = coco_annotations_dir / f"dap_10_plot_{bed}_{row}_orig.json"
                    if coco_json_path.exists():
                        print(f"  Loading COCO annotations from {coco_json_path.name}")
                        coco_plants, coco_w, coco_h = load_coco_rectangles(coco_json_path)
                        
                        if coco_plants and coco_w > 0 and coco_h > 0:
                            # Use original image dimensions from COCO instead of baseline_image
                            baseline_width = coco_w
                            baseline_height = coco_h
                            
                            plants = coco_plants
                            source = 'coco_annotations'
                            print(f"  ✓ Loaded {len(plants)} plants from COCO annotations")
                
                # Fallback to automatic detection if COCO not available
                if plants is None:
                    baseline_plants = baseline_dataset.localize_plants(plot_idx)
                    plants = baseline_plants
                    print(f"  Using automatic detection: {len(plants)} plants found")
                
                    baseline_width = np.array(baseline_image).shape[1]
                    baseline_height = np.array(baseline_image).shape[0]
                
                # Store in cache
                BASELINE_GT_CACHE[plot_idx] = {
                    'plants': plants,
                    'width': baseline_width,
                    'height': baseline_height,
                    'source': source,
                    'bed': bed,
                    'row': row,
                    'plot_width_m': plot_width_m,
                    'plot_height_m': plot_height_m
                }
            except Exception as e:
                print(f"Error extracting baseline GT for plot {plot_idx}: {e}")
                return {}
        
        # Get baseline GT from cache
        gt_info = BASELINE_GT_CACHE[plot_idx]
        plants = gt_info['plants']
        
        # Use passed image dimensions
        # image_width, image_height are already available from unified_inference_method
        
        # Extract relative locations [0,1] from plant center pixels
        baseline_width = gt_info['width']
        baseline_height = gt_info['height']
        locations = []
        for plant in plants:
            if 'center' in plant and plant['center'] is not None:
                center_x_px, center_y_px = plant['center']
                rx = round(center_x_px / baseline_width, 3)
                ry = round(center_y_px / baseline_height, 3)
                rx = max(0.0, min(1.0, rx))
                ry = max(0.0, min(1.0, ry))
                locations.append((rx, ry))
        plant_count = len(plants)
        
        bed = gt_info.get('bed', 1)
        row = gt_info.get('row', 1)
        plot_width_m = gt_info.get('plot_width_m', 1.0)
        plot_height_m = gt_info.get('plot_height_m', 1.0)
        
        m = re.match(r"^dap_(\d+)_plot_(\d+)_(\d+)", image_path.stem)
        dap = int(m.group(1)) if m else 10
        
        cam_aspect = (image_width / image_height) if image_height and image_height > 0 else 1.0
        field_aspect = (plot_width_m / plot_height_m) if plot_height_m and plot_height_m > 0 else 1.0
        aspect_ratio_diff = abs(cam_aspect - field_aspect) / field_aspect if field_aspect > 0 else 0
        aspect_ratio_valid = aspect_ratio_diff < 0.01

        res = {
            'image_width': image_width,
            'image_height': image_height,
            'plant_count': plant_count,
            'locations': locations,
            'source': gt_info.get('source', 'baseline_gt'),
            'dap': dap,
            'field_size_x': round(plot_width_m, 4),
            'field_size_y': round(plot_height_m, 4),
            'field_size_z': 0.2,
            'num_beds': bed,
            'num_rows': row,
            'num_plots': 1,
            'aspect_ratio_valid': aspect_ratio_valid,
            'aspect_ratio_diff_pct': round(aspect_ratio_diff * 100, 2)
        }
        
        # Calculate sun position
        if baseline_dataset and hasattr(baseline_dataset, 'geojson_path'):
            try:
                import pandas as pd # used for pvlib if available
                daps_dir = str(baseline_dataset.ortho_path.parent) if hasattr(baseline_dataset, 'ortho_path') else str(dataset_dir)
                el, az = get_gt_sun_position_from_filename(
                    image_path.stem, 
                    str(baseline_dataset.geojson_path), 
                    daps_dir, 
                    planting_date_str
                )
                if el is not None and az is not None:
                    res['sun_elevation'] = round(el, 1)
                    res['sun_azimuth'] = round(az, 1)
            except Exception as e:
                print(f"Warning: Could not calculate sun position: {e}")
                
        return res
    
    # For synthetic dataset, use params.json
    params_path = image_path.parent / f"{image_path.stem}_params.json"
    
    # Fallback search for common naming patterns (e.g., _orig vs _0000)
    if not params_path.exists():
        # Case 1: image is '..._orig' but params is '..._0000_params'
        if "_orig" in image_path.stem:
            alt_path = image_path.parent / f"{image_path.stem.replace('_orig', '_0000')}_params.json"
            if alt_path.exists():
                params_path = alt_path
        
        # Case 2: Broad search matching the base prefix
        if not params_path.exists():
            base_prefix = image_path.stem.split('_orig')[0].split('_0000')[0]
            candidates = sorted(list(image_path.parent.glob(f"{base_prefix}*_params.json")))
            if candidates:
                params_path = candidates[0]

    if not params_path.exists():
        return {}
    
    try:
        with open(params_path, 'r') as f:
            params = json.load(f)
        
        # Metadata
        dap = params['metadata']['dap']
        
        # Aggregate all plants from all plots
        all_plants = []
        for plot in params['field']['plots']:
            all_plants.extend(plot['plants'])
        
        plant_count = len(all_plants)
        
        # Field layout dimensions
        field_size_x = params['field']['layout']['plot_size_x']
        field_size_y = params['field']['layout']['plot_size_y']
        field_size_z = params['field']['layout']['plot_size_z']
        
        cam_res_x = params['camera']['sensor']['resolution_x']
        cam_res_y = params['camera']['sensor']['resolution_y']
        
        # Convert meter locations (x,y) to relative positions (rx, ry) between 0.0 and 1.0
        # This format is much easier for VLMs to understand than absolute pixels
        locations = []
        for plant in all_plants:
            if 'x' in plant and 'y' in plant:
                # X relative: maps -field_size_x/2 to 0.0, +field_size_x/2 to 1.0
                rx = round(plant['x'] / field_size_x + 0.5, 3)
                # Y relative: maps +field_size_y/2 to 0.0 (top), -field_size_y/2 to 1.0 (bottom)
                # Since image y is flipped relative to meter coordinates
                ry = round(-plant['y'] / field_size_y + 0.5, 3)
                # Ensure values are strictly between 0 and 1
                rx = max(0.0, min(1.0, rx))
                ry = max(0.0, min(1.0, ry))
                locations.append((rx, ry))
        
        # Number of beds and rows
        num_beds = params['field']['layout']['num_beds']
        num_rows = params['field']['layout']['num_rows']
        
        # Number of plots
        num_plots = len(params['field']['plots'])
        
        # Sun position
        sun_elevation = params['environment']['sun']['elevation_degrees']
        sun_azimuth = params['environment']['sun']['azimuth_degrees']
        
        # Plant architecture
        leaf_pitch = params['plant_properties']['architecture']['phytomer_parameters']['leaf_pitch']
        flower_prob = params['plant_properties']['architecture']['flower_bud_break_probability']
        
        # Leaf optics
        chlorophyll = params['plant_properties']['leaf_optics']['chlorophyll_content']
        carotenoid = params['plant_properties']['leaf_optics']['carotenoid_content']
        
        # Camera properties
        cam_res_x = params['camera']['sensor']['resolution_x']
        cam_res_y = params['camera']['sensor']['resolution_y']
        cam_aspect = cam_res_x / cam_res_y
        field_aspect = field_size_x / field_size_y
        aspect_ratio_diff = abs(cam_aspect - field_aspect) / field_aspect
        aspect_ratio_valid = aspect_ratio_diff < 0.01  # 1% tolerance
        
        return {
            'image_width': image_width,
            'image_height': image_height,
            'dap': dap,
            'plant_count': plant_count,
            'locations': locations,
            'field_size_x': field_size_x,
            'field_size_y': field_size_y,
            'field_size_z': field_size_z,
            'num_beds': num_beds,
            'num_rows': num_rows,
            'num_plots': num_plots,
            'sun_elevation': round(sun_elevation, 1),
            'sun_azimuth': round(sun_azimuth, 1),
            'leaf_pitch': round(leaf_pitch, 1),
            'flower_probability': round(flower_prob, 2),
            'chlorophyll': round(chlorophyll, 1),
            'carotenoid': round(carotenoid, 1),
            'aspect_ratio_valid': aspect_ratio_valid,
            'aspect_ratio_diff_pct': round(aspect_ratio_diff * 100, 2),
            'source': 'params_json'
        }
    except Exception as e:
        print(f"Error extracting grounding info: {e}")
        return {}

def load_ground_truth(image_path: Path) -> Optional[Dict]:
    """Load ground truth params.json for an image."""
    params_path = image_path.parent / f"{image_path.stem}_params.json"
    
    if params_path.exists():
        try:
            with open(params_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading ground truth {params_path.name}: {e}")
    return None

def load_prompt_source_json(image_path: Path) -> Optional[Dict]:
    """Load the source JSON used to preserve original distributions for prompt generation."""
    stem = image_path.stem
    if stem.endswith("_0000"):
        stem = stem[:-5]

    preferred_paths = [
        image_path.parent / f"{stem}.json",
    ]

    for json_path in preferred_paths:
        if not json_path.exists():
            continue
        try:
            with open(json_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading prompt source {json_path.name}: {e}")

    return None

def load_dataset_master_params(dataset_dir: Union[Path, str]) -> Optional[Dict]:
    """Load the master params.json for the entire dataset."""
    dataset_dir = Path(dataset_dir)
    params_path = dataset_dir / "params.json"
    if params_path.exists():
        try:
            with open(params_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading master params {params_path.name}: {e}")
    return None

def extract_image_metadata(
    image_path: Path,
    baseline_dataset: Optional['DroneOrthoDataset'] = None,
    plot_idx: Optional[int] = None
) -> Dict[str, Any]:
    """Extract structural properties and plot dimensions for prompt preparation."""
    try:
        with Image.open(image_path) as img:
            image_width, image_height = img.size
    except Exception as e:
        image_width, image_height = "Unknown", "Unknown"
        print(f"Error reading image dimensions: {e}")

    plot_width, plot_height = "Unknown", "Unknown"
    gt_params = load_prompt_source_json(image_path) or load_ground_truth(image_path)
    if gt_params:
        try:
            plot_width = gt_params['field']['layout']['plot_size_x']
            plot_height = gt_params['field']['layout']['plot_size_y']
        except (KeyError, TypeError):
            pass
    
    if plot_width == "Unknown" and baseline_dataset is not None and plot_idx is not None:
        try:
            _, meta = baseline_dataset[plot_idx]
            pw, ph = get_plot_dimensions_meters(str(baseline_dataset.geojson_path), meta['row'], meta.get('column', meta['bed']))
            plot_width, plot_height = round(pw, 4), round(ph, 4)
        except Exception:
            pass

    return {
        "image_width": image_width,
        "image_height": image_height,
        "plot_width": plot_width,
        "plot_height": plot_height
    }

def _render_source_value(value: Any, default_text: str = "Unknown", precision: int = 1) -> str:
    """Render a raw value or distribution object as compact prompt text with rounding."""
    def fmt(v):
        try:
            val = float(v)
            if val.is_integer(): return str(int(val))
            return f"{val:.{precision}f}"
        except: return str(v)

    if value is None:
        return default_text

    if isinstance(value, dict):
        distribution = value.get("distribution")
        if isinstance(distribution, dict):
            dist_type = distribution.get("type")
            params = distribution.get("params", {}) or {}

            if dist_type == "uniform" and "min" in params and "max" in params:
                return f"uniform({fmt(params['min'])}-{fmt(params['max'])})"
            if dist_type == "constant" and "value" in params:
                return f"constant({fmt(params['value'])})"
            if dist_type == "categorical" and "categories" in params:
                return f"categorical({', '.join(map(fmt, params['categories']))})"

    return fmt(value)

def build_parameter_reference_prompt(
    params_distribution: Optional[Dict[str, Any]],
    metadata: Dict[str, Any],
    image_width: Any,
    image_height: Any,
    plot_width: Any,
    plot_height: Any,
) -> str:
    """Build the prompt reference section from a single params_distribution object."""
    params_distribution = params_distribution or {}

    metadata_src = params_distribution.get("metadata", {}) or {}
    env_src = params_distribution.get("environment", {}) or {}
    soil_src = env_src.get("soil", {}) or {}
    sun_src = env_src.get("sun", {}) or {}
    field_src = params_distribution.get("field", {}) or {}
    layout_src = field_src.get("layout", {}) or {}
    plant_props_src = params_distribution.get("plant_properties", {}) or {}
    leaf_optics_src = plant_props_src.get("leaf_optics", {}) or {}
    arch_src = plant_props_src.get("architecture", {}) or {}
    camera_src = params_distribution.get("camera", {}) or {}
    sensor_src = camera_src.get("sensor", {}) or {}
    positioning_src = camera_src.get("positioning", {}) or {}

    year = metadata_src.get("year", 2025)
    location = metadata_src.get("location", "Davis")
    plant_type = metadata_src.get("plant_type", "cowpea")

    # 1. Extract global ranges from master dataset params (for dynamic defaults)
    dap_min, dap_max = 10, 120
    chl_min, chl_max = 1.0, 30.0
    spec_min, spec_max = 1.0, 5.0
    soil_spec_min, soil_spec_max = 2.0, 4.0
    pitch_min, pitch_max = -90.0, 90.0

    if params_distribution:
        try:
            dap_info = params_distribution.get("metadata", {}).get("dap", {})
            dap_dist = dap_info.get("distribution", {}).get("params", {}) if isinstance(dap_info, dict) else {}
            dap_min = dap_dist.get("min", dap_min)
            dap_max = dap_dist.get("max", dap_max)
        except: pass
        
        try:
            chl_info = params_distribution.get("plant_properties", {}).get("leaf_optics", {}).get("chlorophyll_content", {})
            chl_dist = chl_info.get("distribution", {}).get("params", {}) if isinstance(chl_info, dict) else {}
            chl_min = chl_dist.get("min", chl_min)
            chl_max = chl_dist.get("max", chl_max)
        except: pass

        try:
            lspec_info = params_distribution.get("plant_properties", {}).get("leaf_optics", {}).get("specular_exponent", {})
            lspec_dist = lspec_info.get("distribution", {}).get("params", {}) if isinstance(lspec_info, dict) else {}
            spec_min = lspec_dist.get("min", spec_min)
            spec_max = lspec_dist.get("max", spec_max)
        except: pass

        try:
            sspec_info = params_distribution.get("environment", {}).get("soil", {}).get("specular_exponent", {})
            sspec_dist = sspec_info.get("distribution", {}).get("params", {}) if isinstance(sspec_info, dict) else {}
            soil_spec_min = sspec_dist.get("min", soil_spec_min)
            soil_spec_max = sspec_dist.get("max", soil_spec_max)
        except: pass

        try:
            pitch_info = params_distribution.get("plant_properties", {}).get("architecture", {}).get("phytomer_parameters", {}).get("leaf_pitch", {})
            pitch_dist = pitch_info.get("distribution", {}).get("params", {}) if isinstance(pitch_info, dict) else {}
            pitch_min = pitch_dist.get("min", pitch_min)
            pitch_max = pitch_dist.get("max", pitch_max)
        except: pass

    # 2. Render individual parameter strings using dynamic defaults
    soil_reflectivity = _render_source_value(
        soil_src.get("spectral_data", {}).get("reflectivity"),
        "soil_reflectivity_0003"
    )
    soil_specular = _render_source_value(soil_src.get("specular_exponent"), f"{soil_spec_min:.1f}-{soil_spec_max:.1f}")
    sun_elevation = _render_source_value(sun_src.get("elevation_degrees"), "0-90")
    sun_azimuth = _render_source_value(sun_src.get("azimuth_degrees"), "0-360")

    layout_mode = layout_src.get("mode", "manual")
    plot_size_x = layout_src.get("plot_size_x", plot_width)
    plot_size_y = layout_src.get("plot_size_y", plot_height)
    plot_size_z = layout_src.get("plot_size_z", 0.2)
    num_beds = layout_src.get("num_beds", 1)
    num_rows = layout_src.get("num_rows", 1)

    chlorophyll_content = _render_source_value(leaf_optics_src.get("chlorophyll_content"), f"{chl_min:.1f}-{chl_max:.1f}")
    specular_exponent = _render_source_value(leaf_optics_src.get("specular_exponent"), f"{spec_min:.1f}-{spec_max:.1f}")
    leaf_pitch = _render_source_value(arch_src.get("phytomer_parameters", {}).get("leaf_pitch"), f"{pitch_min:.1f}-{pitch_max:.1f}")

    focal_plane_distance_difference = _render_source_value(sensor_src.get("focal_plane_distance_difference"), "0.5")
    exposure_mode = sensor_src.get("exposure_mode", "auto")
    iso = sensor_src.get("ISO", 100)
    shutter_speed = sensor_src.get("shutter_speed", "1/125")
    lens_diameter = _render_source_value(sensor_src.get("lens_diameter"), "0.0028")
    resolution_x = sensor_src.get("resolution_x", image_width)
    resolution_y = sensor_src.get("resolution_y", image_height)
    model = sensor_src.get("model", "Basler_acA2500-20gc")

    focusing_plants = positioning_src.get("focusing_plants", False)
    camera_height = positioning_src.get("camera_height", 5.0)
    distance_from_center = _render_source_value(positioning_src.get("distance_from_center"), "0.01")
    azimuth_angle = _render_source_value(positioning_src.get("azimuth_angle"), "0.0")
    lookat_offset_x = _render_source_value(positioning_src.get("lookat_offset_x"), "0.0")
    lookat_offset_y = _render_source_value(positioning_src.get("lookat_offset_y"), "0.0")
    lookat_offset_z = _render_source_value(positioning_src.get("lookat_offset_z"), "0.0")

    dap_range_hint = f"{dap_min}-{dap_max}"
    plant_count_hint = "Unknown"
    
    # 3. Calculate dynamic intervals for descriptions
    def get_intervals(min_val, max_val):
        mi, ma = float(min_val), float(max_val)
        r = ma - mi
        if r > 0:
            return mi + r/3, mi + 2*r/3
        return mi, mi

    # Calculate intervals (scalars used in f-strings below)
    c_low_h, c_mid_h = get_intervals(chl_min, chl_max)
    ls_low_h, ls_mid_h = get_intervals(spec_min, spec_max)
    ss_low_h, ss_mid_h = get_intervals(soil_spec_min, soil_spec_max)

    # Plant Count range
    try:
        pc_info = params_distribution.get("field", {}).get("layout", {}).get("sampling", {}).get("plant_count", {})
        pc_dist = pc_info.get("distribution", {}).get("params", {}) if isinstance(pc_info, dict) else {}
        if "min" in pc_dist and "max" in pc_dist:
            plant_count_hint = f"{pc_dist['min']}-{pc_dist['max']}"
    except: pass

    prompt_lines = [
        "0. simulation_state",
        f"- seed: An integer representing the unique random initialization of the simulation.",
        "",
        "1. metadata",
        f"- year: {year} (integer)",
        f"- location: {location!r} (string)",
        f"- plant_type: {plant_type!r} (string)",
        f"- dap: Days after planting (integer, range: {dap_range_hint}). Always include this field.",
        "    Estimate from plant development stage:",
        "    10-20 days: small seedlings, 2-4 leaves",
        "    30-50 days: medium plants, vegetative growth",
        "    60-90 days: mature plants, flowering",
        "    90+ days: late stage, pods visible",
        "",
        "2. environment",
        "",
        "2a. environment.soil",
        f"- use_obj_ground: {soil_src.get('use_obj_ground', False)} (boolean)",
        f"- rotate_obj: {soil_src.get('rotate_obj', 90.0)} (float)",
        f"- obj_file_path: {soil_src.get('obj_file_path', '../../../obj/dirt_rocks.obj')} (string)",
        f"- spectral_data.reflectivity: Select based on soil appearance ({soil_reflectivity})",
        "    Options: \"soil_reflectivity_0000\" (Kearney, Parlier CA),",
        "                     \"soil_reflectivity_0001\" (Coachella Valley),",
        "                     \"soil_reflectivity_0002\" (UC Davis Veg Crops),",
        "                     \"soil_reflectivity_0003\" (UC Davis dry soil, most common)",
        f"- specular_exponent: Soil shininess ({soil_specular})",
        f"    High, Moist, smooth: ~{ss_mid_h:.1f}-{soil_spec_max:.1f}",
        f"    Mid, Normal: ~{ss_low_h:.1f}-{ss_mid_h:.1f}",
        f"    Low, Dry, rough soil: ~{soil_spec_min:.1f}-{ss_low_h:.1f}",
        "",
        "2b. environment.sun",
        f"- elevation_degrees: Sun angle above horizon ({sun_elevation})",
        "    No shadows: 70-90",
        "    Short shadows: 45-70",
        "    Medium shadows: 30-45",
        "    Long shadows: 5-30",
        f"- azimuth_degrees: Sun compass direction ({sun_azimuth})",
        "    0=N, 45=NE, 90=E, 135=SE, 180=S, 225=SW, 270=W, 315=NW",
        "    Rule: shadows point opposite the sun. azimuth = (shadow_direction + 180) mod 360",
        f"- shadow: {sun_src.get('shadow', True)} (boolean)",
        "",
        "3. field",
        "",
        "3a. field.layout",
        f"- mode: {layout_mode!r} (string)",
        f"- plot_size_x: Plot width in meters ({plot_size_x})",
        f"- plot_size_y: Plot length in meters ({plot_size_y})",
        f"- plot_size_z: {plot_size_z} (float)",
        f"- num_beds: Number of beds ({num_beds})",
        f"- num_rows: Number of rows ({num_rows})",
        f"- plant_count: Expected number of plants in the plot (range: {plant_count_hint})",
        "    Counting Guidance:",
        "    - Early stage (DAP < 30): Count every visible seedling individually.",
        "    - Late stage (DAP > 60): Canopy closure (overlapping plants) is common. ",
        "      Precise counting will be difficult; estimate the total based on plot density ",
        "      and ensure the count stays within the expected range.",
        "",
        "3b. field.plots",
        "Array of plot objects, each containing:",
        "- bed: Bed number from 1 (integer)",
        "- row: Row number from 1 (integer)",
        "- plants: Array of plant objects:",
        "        x: X-coordinate in meters (float), range [-plot_size_x/2, +plot_size_x/2]",
        "        y: Y-coordinate in meters (float), range [-plot_size_y/2, +plot_size_y/2]",
        "        z: 0.0 (float)",
        "        xml: \"\" (empty string)",
        "",
        "4. plant_properties",
        "",
        "4a. plant_properties.leaf_optics — PROSPECT model",
        "Estimate from visual leaf appearance:",
        "",
        f"- chlorophyll_content: Chlorophyll content in ug/cm2 (Range/Value: {chlorophyll_content})",
        f"    High, Darker, deeper green: ~{c_mid_h:.1f}-{chl_max:.1f}",
        f"    Mid, Standard green: ~{c_low_h:.1f}-{c_mid_h:.1f}",
        f"    Low, Pale, yellowish green: ~{chl_min:.1f}-{c_low_h:.1f}",
        "",
        f"- specular_exponent: Leaf glossiness (Range/Value: {specular_exponent})",
        f"    High, Very shiny, reflective: ~{ls_mid_h:.1f}-{spec_max:.1f}",
        f"    Mid, Slight gloss: ~{ls_low_h:.1f}-{ls_mid_h:.1f}",
        f"    Low, Matte, dull: ~{spec_min:.1f}-{ls_low_h:.1f}",
        "",
        "4b. plant_properties.architecture",
        f"- phytomer_parameters.leaf_pitch: Leaf angle in degrees (Range/Value: {leaf_pitch})",
        "    Upward, Spiky/pointy look; plant looks \"skinny\" with less coverage: (+30 to +90)",
        "    Horizontal, Maximum coverage; plant looks \"full\" and plush from above: (-20 to +20)",
        "    Drooping, Looks wilted or thirsty (like it hasn't been watered): (-90 to -30)",
        "",
        "5. camera",
        "",
        "5a. camera.sensor",
        f"- focal_plane_distance_difference: {focal_plane_distance_difference} (float)",
        f"- exposure_mode: {exposure_mode!r} (string)",
        f"- ISO: {iso} (integer)",
        f"- shutter_speed: {shutter_speed!r} (string)",
        f"- lens_diameter: {lens_diameter} (float)",
        f"- resolution_x: {resolution_x} (integer)",
        f"- resolution_y: {resolution_y} (integer)",
        "    Note: resolution_x/resolution_y should match plot_size_x/plot_size_y aspect ratio",
        f"- model: {model!r} (string)",
        "",
        "5b. camera.positioning",
        f"- focusing_plants: {focusing_plants} (boolean)",
        f"- camera_height: Height above ground in meters ({camera_height})",
        "    Typical drone height: 1.5m for close-up, 3-5m for overhead",
        f"- distance_from_center: {distance_from_center} (float)",
        f"- azimuth_angle: {azimuth_angle} (float)",
        f"- lookat_offset_x: {lookat_offset_x} (float)",
        f"- lookat_offset_y: {lookat_offset_y} (float)",
        f"- lookat_offset_z: {lookat_offset_z} (float)"
    ]
    return "\n".join(prompt_lines).strip()

def prepare_phenotyping_prompt(
    metadata: Dict[str, Any],
    json_template: str = "{}",
    add_json_schema: bool = False,
    params_distribution: Optional[Dict[str, Any]] = None
) -> str:
    """Construct the base expert phenotyping prompt with metadata placeholders."""
    plot_width = metadata.get("plot_width", "Unknown")
    plot_height = metadata.get("plot_height", "Unknown")
    image_width = metadata.get("image_width", "Unknown")
    image_height = metadata.get("image_height", "Unknown")

    prompt = f"""You are a plant phenotyping expert analyzing Helios 3D plant simulator images.
Extract all simulation parameters that produced this image and output them as JSON.

--- Parameter Reference ---

{build_parameter_reference_prompt(params_distribution, metadata, image_width, image_height, plot_width, plot_height)}
"""
    if add_json_schema and json_template:
        prompt += f"\nJSON Schema:\n```json\n{json_template}\n```\n"

    prompt += '''
--- Output Requirements ---

Include a "reasoning" key at the top of the JSON. Reason through these four logical steps:

1. Lighting & Perspective: Identify shadow direction to compute Sun Azimuth (shadow_dir + 180). Estimate shadow length for Sun Elevation. Note the camera height/position (drone perspective).

2. Days after planting (DAP): Assess plant size, canopy density, and presence of flowers to estimate metadata.dap. Stay within the expected range provided in the reference section.

3. Plant Localization: Scan the image methodically. 
   - Strategy: Early stage (count seedlings); Late stage (density-based estimation if canopy is closed).
   - Grounding: List every plant in tuples (rel_x, rel_y).
   - Math: Use x = (rx - 0.5) * plot_size_x, y = -(ry - 0.5) * plot_size_y where (rx, ry) is the relative position in [0,1] with (0,0) as top-left.

4. Surface & Architecture: Analyze leaf color for chlorophyll_content, glossiness for specular_exponent, and leaf angle for leaf_pitch.

Output rules:
- Produce a single valid JSON inside a ```json``` code block.
- Required top-level keys: reasoning, seed, metadata, environment, field, plant_properties, camera. 
- seed: An integer representing the specific random state of the simulation.
- Coordinate Consistency: Plant (x,y) values must fall strictly within plot boundaries.
- Aspect Ratio: resolution_x/y should match the plot_size_x/y aspect ratio.
- Integrity: List ALL plants. Do not truncate the plants array or summarize with "..." or "N more plants".
'''
    return prompt

def parse_item_id(item_id: str, dataset_type: str) -> Tuple[int, int, str]:
    """
    Parse item_id to extract sorting keys for proper numeric sorting.
    
    For plot-based datasets:
        Format: plot_BED_ROW_SUFFIX (e.g., "plot_1_1_0000", "plot_10_14_0000")
        Returns: (bed_number, row_number, suffix)
    
    For synthetic/genotype datasets:
        Format: genotype_X_scene_Y (e.g., "genotype_0_scene_0", "genotype_9_scene_4")
        Returns: (genotype_number, scene_number, "")
    """
    if dataset_type == "synthetic_plot" or dataset_type == "real_cropped":
        # Format for real_cropped: dap_DAP_plot_BED_TIER_orig.png
        # Format for plot: plot_BED_ROW_SUFFIX (legacy)
        m = re.match(r"dap_(\d+)_plot_(\d+)_(\d+)", item_id)
        if m:
            dap, bed, tier = int(m.group(1)), int(m.group(2)), int(m.group(3))
            return (bed, tier, f"{dap:04d}")

        m = re.match(r"plot_(\d+)_(\d+)_(\d+)", item_id)
        if m:
            return (int(m.group(1)), int(m.group(2)), m.group(3))
        
        # Fallback to simple numeric extract
        nums = re.findall(r"\d+", item_id)
        if len(nums) >= 2:
            return (int(nums[0]), int(nums[1]), "_".join(nums[2:]))
        return (0, 0, item_id)
    elif dataset_type == "synthetic_random":
        # Format: genotype_X_scene_Y
        parts = item_id.split('_')
        # Expected format: ['genotype', 'X', 'scene', 'Y']
        if len(parts) >= 4 and parts[0] == 'genotype' and parts[2] == 'scene':
            try:
                genotype = int(parts[1])
                scene = int(parts[3])
                return (genotype, scene, "")
            except ValueError:
                pass
    
    # Fallback: return high values so invalid entries sort to end
    return (9999, 9999, item_id)

def get_items_with_images(
    dap_values: List[int] = None, 
    dataset_dir: Optional[Path] = None,
    dataset_type: Optional[str] = None
) -> Tuple[List[Tuple[str, List[Path]]], str]:
    """
    Get all items (plots or genotype-scene combinations) with their images, filtered by DAP values.
    Items are sorted numerically.
    
    Args:
        dap_values: List of DAP values to include (e.g., [10, 30, 50, 70, 90])
                   If None, uses default DAP_VALUES.
    
    Returns:
        Tuple of (list of (item_id, [image_paths]), dataset_type)
        - For plot-based: item_id = "plot_1_1_0000", dataset_type = "synthetic_plot"
        - For randomized synthetic: item_id = "genotype_0_scene_0", dataset_type = "synthetic_random"
    
    Example filenames:
        Plot-based: dap_10_plot_1_1_0000.jpeg
        Synthetic: genotype_0_dap_10_scene_0.jpeg
    """
    if dap_values is None:
        dap_values = DAP_VALUES
    
    # Use provided dataset_dir or fallback to global DATA_DIR
    search_dir = Path(dataset_dir) if dataset_dir is not None else (Path(DATA_DIR) if DATA_DIR is not None else None)
    
    if search_dir is None:
        print("ERROR: DATA_DIR or dataset_dir must be specified")
        return [], "unknown"
        
    # Use explicit dataset_type if provided, otherwise detect
    if dataset_type is not None:
        print(f"Using provided dataset type: {dataset_type}")
    else:
        # Detect dataset type by checking file patterns
        all_pngs = sorted(list(search_dir.glob("*.png")))
        all_jpegs = sorted(list(search_dir.glob("*.jpeg")))
        sample_images = (all_jpegs + all_pngs)[:20]
        
        # Prioritize JPEG detection as standard synthetic_plot data
        if all_jpegs:
            dataset_type = "synthetic_plot"
        else:
            for img_path in sample_images:
                filename = img_path.stem
                if "plot_" in filename and filename.startswith("dap_"):
                    dataset_type = "synthetic_plot"
                    break
                elif "genotype_" in filename and "_scene_" in filename:
                    dataset_type = "synthetic_random"
                    break
        
        if dataset_type is None:
            print("ERROR: Could not detect dataset type from filenames")
            return [], "unknown"
        
        print(f"Detected dataset type: {dataset_type}")
    
    # Group images by item identifier
    images_by_item = defaultdict(list)
    
    # Support both .jpeg and .png (for real dataset conversion)
    image_extensions = (".jpeg", ".jpg", ".png")
    valid_images = [p for p in search_dir.glob("*") if p.suffix.lower() in image_extensions]
    for img_path in valid_images:
        filename = img_path.stem
        
        if dataset_type == "synthetic_plot" and "_orig" in filename:
            continue
            
        parts = filename.split('_')
        
        if dataset_type == "synthetic_plot":
            # Extract DAP and plot identifier
            # Format: dap_XX_plot_BED_ROW_SUFFIX (e.g., dap_10_plot_1_1_0000.jpeg, dap_46_plot_15_1_orig.png)
            if len(parts) >= 2 and parts[0] == 'dap':
                try:
                    dap = int(parts[1])
                    # If dap_values is specified, filter by it
                    if dap_values is not None and dap not in dap_values:
                        continue
                        
                    # Plot identifier: everything after "dap_XX_"
                    item_id = '_'.join(parts[2:])  # e.g., "plot_1_1_0000" or "plot_15_1_orig"
                    images_by_item[item_id].append((dap, img_path))
                except (ValueError, IndexError):
                    continue
        
        elif dataset_type == "synthetic_random":
            # Extract genotype, DAP, and scene
            # Format: genotype_X_dap_XX_scene_Y.jpeg
            if len(parts) >= 6 and parts[0] == 'genotype' and parts[2] == 'dap' and parts[4] == 'scene':
                try:
                    genotype = int(parts[1])
                    dap = int(parts[3])
                    scene = int(parts[5])
                    
                    if dap in dap_values:
                        # Item identifier: genotype_X_scene_Y
                        item_id = f"genotype_{genotype}_scene_{scene}"
                        images_by_item[item_id].append((dap, img_path))
                except (ValueError, IndexError):
                    continue
    
    # Sort items numerically using appropriate parser
    sorted_item_ids = sorted(images_by_item.keys(), key=lambda x: parse_item_id(x, dataset_type))
    
    # Build result list with images sorted by DAP within each item
    items_with_images = []
    for item_id in sorted_item_ids:
        # Sort by DAP within each item
        dap_images = sorted(images_by_item[item_id], key=lambda x: x[0])
        image_paths = [img for _, img in dap_images]
        items_with_images.append((item_id, image_paths))
    
    return items_with_images, dataset_type

def normalize_model_folder(model_id: str) -> str:
    """
    Standardize model name for folder creation.
    Example: qwen3-vl:8b -> qwen3-vl_8b
    Example: google/gemma-3-12b-it -> gemma3_12b
    """
    # Strip org and lowercase
    name = model_id.split('/')[-1].lower()
    
    def append_finetuned_suffix(base_name: str) -> str:
        if "finetuned" in name:
            start_idx = name.find("finetuned")
            suffix = name[start_idx:]
            return f"{base_name}_{suffix}"
        return base_name

    # Pattern: qwen3-vl-32b-instruct-fp8 -> qwen3-vl_32b
    if "qwen3-vl" in name:
        match = re.search(r"(\d+b)", name)
        base = f"qwen3-vl_{match.group(1)}" if match else "qwen3-vl"
        return append_finetuned_suffix(base)
    
    # Pattern: qwen3.5-27b-fp8 -> qwen3.5_27b
    if "qwen3.5" in name:
        match = re.search(r"(\d+b)", name)
        base = f"qwen3.5_{match.group(1)}" if match else "qwen3.5"
        return append_finetuned_suffix(base)
    
    # Pattern: gemma-3-12b-it -> gemma3_12b
    if "gemma" in name:
        match = re.search(r"gemma-?(\d+).*-(\d+b)", name)
        if match: return f"gemma{match.group(1)}_{match.group(2)}"
        
    return name.replace(":", "_").replace("-instruct", "").replace("-fp8", "").replace("-", "_")

def setup_output_directory(model: str, dataset_dir: Path, dataset_type: str, output_dir_arg: Optional[str] = None) -> Path:
    """Centralized logic for creating the output directory."""
    model_folder = normalize_model_folder(model)
    if output_dir_arg:
        output_dir = Path(output_dir_arg) / model_folder
    else:
        dataset_name = dataset_dir.name if dataset_type == "synthetic_random" else "real_ortho"
        output_dir = PROJECT_ROOT / "notebooks/evaluation_results" / dataset_name / model_folder
    
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir

def prepare_dataset_images(
    args: Any, 
    dataset_dir: Path, 
    output_dir: Path,
    dataset_type: str
) -> Tuple[List[Tuple[Path, Optional[int]]], Optional['DroneOrthoDataset'], Optional[Path]]:
    """
    Shared logic to prepare the list of images to process.
    Returns: (list of (image_path, plot_idx), baseline_dataset, coco_annotations_dir)
    """
    baseline_dataset, coco_annotations_dir, imgs = None, None, []
    
    if dataset_type == "real_ortho":
        if not args.baseline_ortho or not args.geojson:
            raise ValueError("For real_ortho mode, --baseline-ortho and --geojson are required")
        
        baseline_dataset = DroneOrthoDataset(args.baseline_ortho, args.geojson)
        coco_annotations_dir = PROJECT_ROOT / "data/raw/2025_Davis/real_data/2025-06-06/patches"
        # Since I'm on a different path structure maybe, I should check if PROJECT_ROOT is correct
        # But both scripts use the same PROJECT_ROOT logic.
        
        temp_crop_dir = output_dir / "temp_crops"
        temp_crop_dir.mkdir(exist_ok=True)
        
        num_plots = len(baseline_dataset)
        plot_indices = list(range(args.start, min(args.end, num_plots)))
        
        # Group images by plot: {(bed, row): [(dap, crop_path, plot_idx), ...]}
        plot_images = defaultdict(list)
        planting_dt = datetime.strptime(args.planting_date, "%Y-%m-%d")
        
        for test_ortho_path in args.test_ortho_paths:
            path_obj = Path(test_ortho_path)
            if not path_obj.exists(): continue
            
            match = re.search(r'(\d{4}-\d{2}-\d{2})', path_obj.name)
            if not match: continue
            
            date_str = match.group(1)
            try:
                current_dt = datetime.strptime(date_str, "%Y-%m-%d")
            except ValueError:
                if '-06-64' in date_str:
                    date_str = date_str.replace('-06-64', '-06-17')
                    current_dt = datetime.strptime(date_str, "%Y-%m-%d")
                else: continue
            
            dap = (current_dt - planting_dt).days
            test_ds = DroneOrthoDataset(test_ortho_path, args.geojson)
            
            for plot_idx in plot_indices:
                img, meta = test_ds[plot_idx]
                bed, row = meta['bed'], meta['row']
                crop_path = temp_crop_dir / f"dap_{dap}_plot_{bed}_{row}_0000.png"
                img.save(crop_path)
                plot_images[(bed, row)].append((dap, crop_path, plot_idx))
        
        # Sort by bed, then row, then DAP
        sorted_plots = sorted(plot_images.keys())
        for key in sorted_plots:
            for dap, crop_path, plot_idx in sorted(plot_images[key], key=lambda x: x[0]):
                imgs.append((crop_path, plot_idx))
    elif dataset_type == "real_cropped":
        # Extract images from dataset_dir (e.g., 2024 Davis real_cropped)
        image_extensions = (".jpeg", ".jpg", ".png")
        valid_images = [p for p in dataset_dir.glob("*") if p.suffix.lower() in image_extensions]
        
        plot_images = defaultdict(list)
        for img_path in valid_images:
            filename = img_path.stem
            parts = filename.split('_')
            
            # Format: dap_XX_plot_BED_ROW_orig
            if len(parts) >= 2 and parts[0] == 'dap':
                try:
                    dap = int(parts[1])
                    item_id = '_'.join(parts[2:]) # e.g. plot_1_1_orig
                    plot_images[item_id].append((dap, img_path))
                except (ValueError, IndexError):
                    continue
        
        # Sort items numerically using appropriate parser
        sorted_item_ids = sorted(plot_images.keys(), key=lambda x: parse_item_id(x, dataset_type))
        items_with_images = []
        for item_id in sorted_item_ids:
            # Sort by DAP within each item
            dap_images = sorted(plot_images[item_id], key=lambda x: x[0])
            items_with_images.append((item_id, [img for _, img in dap_images]))
            
        # Apply subsetting (matching real_ortho behavior)
        items_subset = items_with_images[args.start:args.end]
        for it_id, paths in items_subset:
            for p in paths:
                imgs.append((p, None))

    else:
        # Synthetic / Plot mode
        all_items, _ = get_items_with_images(
            dataset_dir=dataset_dir, 
            dap_values=args.dap,
            dataset_type=dataset_type
        )
        items_subset = all_items[args.start:args.end]
        for it_id, paths in items_subset:
            for p in paths:
                imgs.append((p, None))
                
    return imgs, baseline_dataset, coco_annotations_dir
