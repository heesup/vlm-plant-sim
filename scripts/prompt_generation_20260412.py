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
from collections import defaultdict, Counter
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

# Global constants for schema ordering
PREFERRED_SCHEMA_ORDER = [
    "seed", "metadata", "environment", "field", "plant_properties", "camera",
    "soil", "sun", "layout", "plots", "bed", "row", "plants",
    "leaf_optics", "architecture", "phytomer_parameters", "leaf_pitch",
    "sensor", "positioning"
]

def _get_sort_key(k: str) -> Tuple[int, str]:
    """Helper for deterministic key sorting based on PREFERRED_SCHEMA_ORDER."""
    try:
        return (PREFERRED_SCHEMA_ORDER.index(k), k)
    except ValueError:
        return (999, k)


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

# Broad list of target DAPs for both synthetic and real 2025 Davis datasets
DAP_VALUES = [10, 28, 30, 49, 50, 70, 87, 90]

FEWSHOT_DAP_VALUES = [10, 50, 90]

STRUCTURED_SCHEMA = None

JSON_TEMPLATE = None

USE_STRUCTURED_OUTPUTS = False

BASELINE_GT_CACHE = {}  # plot_idx -> {plants, width, height}

# ---------------------------------------------------------------------------
# Dataset file helpers
# ---------------------------------------------------------------------------

# Tolerance (days) applied when --processing-dap is specified.
# image_dap must satisfy |image_dap - target| <= DAP_TOLERANCE to be included.
DAP_TOLERANCE = 10

# Only files whose stem matches this pattern are treated as valid data images.
# Matches: dap_<N>_plot_<N>_<N>_<SUFFIX>  (e.g. dap_10_plot_1_5_0000)
# Rejects: golden_set_distribution.png, params.json, etc.
_VALID_IMAGE_STEM_RE = re.compile(r'^dap_\d+_plot_\d+_\d+_\w+$')


def _is_valid_data_image(path: Path) -> bool:
    """Return True only for image files matching the dap_N_plot_N_N_SUFFIX naming convention."""
    return bool(_VALID_IMAGE_STEM_RE.match(path.stem))


def _dap_matches(image_dap: int, target_daps: Optional[List[int]], tolerance: int = DAP_TOLERANCE) -> bool:
    """
    Return True if image_dap is within `tolerance` days of any value in target_daps.
    When target_daps is None or empty, every DAP is accepted (process-all default).
    """
    if not target_daps:
        return True
    return any(abs(image_dap - t) <= tolerance for t in target_daps)

# Module-level chlorophyll range cache.
# Updated by build_parameter_reference_prompt() whenever master params are loaded,
# so generate_reasoning_for_params() always uses the active dataset's scale.
_CHL_RANGE: tuple = (5.0, 110.0)  # (min, max) μg/cm² — real_ortho_chl empirical range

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
    """Centralized grounding prompt string generation with labels aligned to Reasoning steps."""
    if not g:
        return ""
    gp = f"Ground truth hints for target image (align these with your reasoning steps):\n"
    if 'sun_elevation' in g and 'sun_azimuth' in g:
        gp += f"- Hint 1 (Sun): {g['sun_elevation']} deg elevation, {g['sun_azimuth']} deg azimuth\n"
    
    if 'dap' in g:
        gp += f"- Hint 2 (DAP): {g['dap']} days after planting\n"
    
    if 'plant_count' in g:
        gp += f"- Hint 3 (Plants): {g['plant_count']} plants total\n"
    
    if 'field_size_x' in g and 'field_size_y' in g:
        gp += f"- Plot dimensions: {g['field_size_x']}m x {g['field_size_y']}m x {g.get('field_size_z', 0.2)}m\n"
    
    locations = g.get('locations')
    if locations is not None:
        scaled_locs = [(int(rx * 1000), int(ry * 1000)) for rx, ry in locations]
        gp += f"- Hint 3 (Locations): Approximate coordinates [0-1000]: {scaled_locs}\n"
    
    if 'field_size_x' in g and 'field_size_y' in g:
        sx = g['field_size_x']
        sy = g['field_size_y']
        gp += f"  (Manual check: x = (rx/1000 - 0.5) * {sx:.3f}, y = -(ry/1000 - 0.5) * {sy:.3f})\n"
    return gp

def generate_messages_for_method(
    method_num: int,
    image_path: Path,
    metadata: Dict[str, Any],
    json_template: str = "{}",
    n_examples: int = 3,
    dataset_dir: Optional[Path] = None,
    ablation_no_image: bool = False,
    fewshot_dir: Optional[Path] = None,
    golden_mapping: Optional[List[Dict[str, Any]]] = None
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
            dataset_dir=fewshot_dir or dataset_dir,
            golden_mapping=golden_mapping
        )
        if config["add_fewshot_images"]: fs_images = ex
        else: fs_jsons = ex

    # 3. Prepare grounding
    gp = None
    if config["add_grounding_info"]:
        g = extract_grounding_info(
            image_path, 
            image_width=metadata['image_width'],
            image_height=metadata['image_height']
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
    # Use 'system' role for the base instructions to provide persistent context.
    # Structure: [system: prompt] [user: Example 1 + img] [assistant: Reasoning + JSON] ...
    messages = []
    
    # 1. System Prompt
    messages.append({"role": "system", "content": prompt})

    # 2. Few-shot examples (user/assistant pairs)
    examples = few_shot_images or few_shot_jsons or []
    for i, (fs_image_path, fs_payload) in enumerate(examples):
        # Extract reasoning if present, otherwise it's just the JSON
        reasoning = fs_payload.pop("reasoning", "") if isinstance(fs_payload, dict) else ""
        
        user_msg = {"role": "user", "content": f"Example {i+1}: Analyze this plant phenotyping image."}
        if few_shot_images:
            user_msg["image_path"] = fs_image_path
        messages.append(user_msg)
        
        # Assistant response: Reasoning text followed by JSON block
        assistant_content = ""
        if reasoning:
            assistant_content += f"{reasoning}\n\n"
        assistant_content += f"```json\n{json.dumps(fs_payload, indent=2)}\n```"
        
        messages.append({"role": "assistant", "content": assistant_content})

    # 3. Final target query
    target_content = ""
    if grounding_prompt:
        target_content += f"{grounding_prompt}\n\n"
    target_content += (
        "Now, analyze this target image. Follow the exact **Output Rules** provided in the system instructions:\n"
        "1. Reasoning Analysis first.\n"
        "2. Strictly valid ```json ... ``` block last."
    )
    
    target_msg = {"role": "user", "content": target_content}
    if not ablation_no_image:
        target_msg["image_path"] = image_path
    messages.append(target_msg)

    return messages
    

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
        
        # Use deterministic ordering instead of alphabetical sort
        sorted_keys = sorted(keys, key=lambda k: _get_sort_key(k))
        
        for k in sorted_keys:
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
    def get_spatial_anchor(rx, ry):
        y_label = "top" if ry < 0.33 else ("bottom" if ry > 0.66 else "center")
        x_label = "left" if rx < 0.33 else ("right" if rx > 0.66 else "middle")
        if x_label == "middle" and y_label == "center": return "center"
        return f"{y_label}-{x_label}"

    locations = []
    spatial_descriptions = []
    for p in all_plants:
        x_m, y_m = p['x'], p['y']
        rx = round(max(0.0, min(1.0,  x_m / plot_width  + 0.5)), 3)
        ry = round(max(0.0, min(1.0, -y_m / plot_height + 0.5)), 3)
        
        # Scale to 0-1000 for Format Consistency
        scaled_rx, scaled_ry = int(rx * 1000), int(ry * 1000)
        locations.append((scaled_rx, scaled_ry))
        spatial_descriptions.append(get_spatial_anchor(rx, ry))

    # Summarize plant positions with spatial anchors to reduce attention drift
    anchor_counts = Counter(spatial_descriptions)
    anchor_str = ", ".join([f"{count} in {anchor}" for anchor, count in anchor_counts.items()])

    reasoning += (
        f"3. Plants: Counted {plant_count} plants. Distribution: {anchor_str}.\n"
        f"  Coordinates (rx, ry) [0-1000]: {locations}\n"
        f"  Convert to meters: x = (rx/1000 - 0.5) * {plot_width:.4f}, y = -(ry/1000 - 0.5) * {plot_height:.4f}\n"
    )

    # -- 4. Leaf optics ----------------------------------------------------------
    # Chlorophyll description: thresholds are terciles of the active dataset range,
    # kept in sync with params.json via the module-level _CHL_RANGE cache.
    chl_exists = 'chlorophyll_content' in leafopt
    if chl_exists:
        chl = leafopt['chlorophyll_content']
        _chl_min, _chl_max = _CHL_RANGE
        _chl_span = max(_chl_max - _chl_min, 1.0)
        _chl_low  = round(_chl_min + _chl_span * (1 / 3), 1)   # ~40 for [5, 110]
        _chl_high = round(_chl_min + _chl_span * (2 / 3), 1)   # ~75 for [5, 110]

        if   chl >= _chl_high: chl_desc = f"darker, deeper green (high chlorophyll ~{chl:.1f} μg/cm², above {_chl_high:.0f})"
        elif chl >= _chl_low:  chl_desc = f"standard green (moderate chlorophyll ~{chl:.1f} μg/cm², {_chl_low:.0f}–{_chl_high:.0f})"
        else:                  chl_desc = f"pale, yellowish green (low chlorophyll ~{chl:.1f} μg/cm², below {_chl_low:.0f})"
    else:
        # User requested to skip description if not provided
        chl_desc = ""
    
    car  = leafopt.get('carotenoid_content', 0)
    ant  = leafopt.get('anthocyan_content', 0)
    brn  = leafopt.get('brown_pigments', 0)
    nlay = leafopt.get('number_layers', 0)
    wmass = leafopt.get('water_mass', 0)
    dmass = leafopt.get('dry_mass', 0)
    spec = leafopt.get('specular_exponent', 0)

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
    golden_json_path: Optional[Path] = None,  # Auto-discovered from dataset_dir if None
    dataset_dir: Optional[Path] = None,
    golden_mapping: Optional[List[Dict[str, Any]]] = None
) -> List[Tuple[Path, Dict, str]]:
    """Load few-shot examples from fewshot_dir (or dataset_dir).

    Resolution order:
    1. If {dataset_dir}/golden_fewshot_set.json exists, load it.
    2. Otherwise scan dataset_dir for valid images, divide unique DAPs into
       terciles (early / mid / late), and sample one from each.

    Supports both synthetic (*_params.json) and real (*.json) naming conventions.
    Stray files are filtered by _is_valid_data_image.
    """
    
    if dap_values is None:
        dap_values = FEWSHOT_DAP_VALUES

    # Use provided dataset_dir or fallback to global DATA_DIR
    search_dir = Path(dataset_dir) if dataset_dir is not None else (Path(DATA_DIR) if DATA_DIR is not None else None)

    if search_dir is None:
        print("⚠ WARNING: search_dir (DATA_DIR) is None, cannot load few-shot examples")
        return []

    # Auto-discover golden set JSON inside the few-shot source directory if no mapping provided
    if golden_mapping is None and golden_json_path is None:
        # Robust discovery: look for the primary name, then any matching pattern
        primary_path = search_dir / "golden_fewshot_set.json"
        if primary_path.exists():
            golden_json_path = primary_path
        else:
            # Try to find any golden_fewshot*.json file
            pattern_matches = list(search_dir.glob("golden_fewshot*.json"))
            if pattern_matches:
                golden_json_path = sorted(pattern_matches)[0] # Take first match
                print(f"  ℹ Auto-discovered golden set: {golden_json_path.name}")
            else:
                golden_json_path = primary_path # Default back to primary for existence check below
    
    # Load from path if not already provided as mapping
    if golden_mapping is None and golden_json_path and golden_json_path.exists():
        try:
            with open(golden_json_path, 'r') as f:
                golden_mapping = json.load(f)
        except Exception as e:
            print(f"  ⚠ Warning: Failed to load golden set {golden_json_path}: {e}")

    selected_pairs: List[tuple] = []

    # ── 1. Try golden set ─────────────────────────────────────────────────────────────────────────
    if golden_mapping:
        try:
            golden_set = golden_mapping

            for g in golden_set:
                img_path = search_dir / g['img_path']
                if not img_path.exists():
                    continue
                if target_image and img_path.resolve() == target_image.resolve():
                    continue

                # Standardize on {stem}_params.json for grounding data
                params_path = img_path.parent / f"{img_path.stem}_params.json"
                if not params_path.exists():
                    continue

                with open(params_path, 'r') as f:
                    params = json.load(f)
                params = clean_json_fields(params)
                selected_pairs.append((img_path, params))
                print(f"\n  Loaded Golden DAP {g.get('dap', '?')} example: {img_path.name}")
        except Exception as e:
            print(f"Failed to load golden json: {e}")
            selected_pairs = []

    # ── 2. Auto-fallback: DAP tercile binning ────────────────────────────────────────────────────
    if not selected_pairs:
        pairs_by_dap: Dict[int, List[tuple]] = defaultdict(list)
        image_extensions = (".jpeg", ".jpg", ".png")

        for img_path in search_dir.glob("*"):
            if img_path.suffix.lower() not in image_extensions:
                continue
            if not _is_valid_data_image(img_path):
                continue
            if target_image and img_path.resolve() == target_image.resolve():
                continue

            # Standardized params lookup
            params_path = img_path.parent / f"{img_path.stem}_params.json"
            if not params_path.exists():
                continue

            try:
                with open(params_path, 'r') as f:
                    params = json.load(f)
                dap = params['metadata']['dap']
                pairs_by_dap[dap].append((img_path, params_path))
            except Exception:
                continue

        # Divide observed DAPs into terciles; pick one sample from each bin
        unique_daps = sorted(pairs_by_dap.keys())
        if unique_daps:
            n = len(unique_daps)
            bins = {
                "early": unique_daps[: max(1, n // 3)],
                "mid":   unique_daps[max(1, n // 3) : max(2, 2 * n // 3)],
                "late":  unique_daps[max(2, 2 * n // 3) :],
            }
            for bin_name, bin_daps in bins.items():
                if not bin_daps:
                    continue
                chosen_dap = bin_daps[len(bin_daps) // 2]  # middle of each bin
                available = pairs_by_dap[chosen_dap]
                if available:
                    random.seed(seed + chosen_dap)
                    selected_pairs.append(random.choice(available))
                    print(f"\n  Auto-selected DAP {chosen_dap} from bin [{bin_name}]: {selected_pairs[-1][0].name}")

        random.seed(seed)

    # Trim to n_examples
    selected_pairs = selected_pairs[:n_examples]

    examples = []
    for img_path, params_or_path in selected_pairs:
        try:
            # params_or_path may be a params dict (from golden path) or a Path
            if isinstance(params_or_path, dict):
                params = clean_json_fields(params_or_path)
            else:
                with open(params_or_path, 'r') as f:
                    params = json.load(f)
                params = clean_json_fields(params)

            reasoning = generate_reasoning_for_params(params)
            params_with_reasoning = {
                "reasoning": reasoning,
                **params
            }
            examples.append((img_path, params_with_reasoning))

        except Exception as e:
            name = img_path.name if hasattr(img_path, 'name') else str(img_path)
            print(f"Error loading example {name}: {e}")
            continue

    return examples


def extract_grounding_info(
    image_path: Path, 
    image_width: int = 0,
    image_height: int = 0
) -> Dict[str, Any]:
    """
    Extract ground truth grounding information for an image from its co-located _params.json.
    """
    # Standardized lookup: every data image must have a corresponding {image_stem}_params.json
    params_path = image_path.parent / f"{image_path.stem}_params.json"

    if not params_path.exists():
        return {}
    
    try:
        with open(params_path, 'r') as f:
            params = json.load(f)
        
        # 1. Safe metadata/dap extraction
        metadata_src = params.get('metadata', {})
        dap = metadata_src.get('dap', 10)
        
        # 2. Field layout and plant extraction
        field_src = params.get('field', {})
        layout_src = field_src.get('layout', {})
        
        all_plants = []
        for plot in field_src.get('plots', []):
            all_plants.extend(plot.get('plants', []))
        
        plant_count = len(all_plants)
        
        # 3. Dimensions with defaults
        field_size_x = layout_src.get('plot_size_x', 1.0)
        field_size_y = layout_src.get('plot_size_y', 1.0)
        field_size_z = layout_src.get('plot_size_z', 0.2)
        
        # 4. Location conversion
        locations = []
        for plant in all_plants:
            px, py = plant.get('x'), plant.get('y')
            if px is not None and py is not None:
                rx = round(px / field_size_x + 0.5, 3)
                ry = round(-py / field_size_y + 0.5, 3)
                rx = max(0.0, min(1.0, rx))
                ry = max(0.0, min(1.0, ry))
                locations.append((rx, ry))
        
        num_beds = layout_src.get('num_beds', 1)
        num_rows = layout_src.get('num_rows', 1)
        num_plots = len(field_src.get('plots', []))
        
        # 5. Environment
        env_src = params.get('environment', {})
        sun_src = env_src.get('sun', {})
        sun_elevation = sun_src.get('elevation_degrees', 45.0)
        sun_azimuth = sun_src.get('azimuth_degrees', 180.0)
        
        # 6. Plant properties
        props_src = params.get('plant_properties', {})
        arch_src  = props_src.get('architecture', {})
        phytomer  = arch_src.get('phytomer_parameters', {})
        leafopt   = props_src.get('leaf_optics', {})
        
        leaf_pitch  = phytomer.get('leaf_pitch', 30.0)
        flower_prob = arch_src.get('flower_bud_break_probability', 0.0)
        chlorophyll = leafopt.get('chlorophyll_content', 40.0)
        carotenoid  = leafopt.get('carotenoid_content', 10.0)
        
        # 7. Camera resolution (handle dist blocks or direct numbers)
        def _get_dim(v, default):
            if isinstance(v, dict): 
                return v.get('distribution', {}).get('params', {}).get('value', default)
            return v if v is not None else default

        sensor = params.get('camera', {}).get('sensor', {})
        res_x = _get_dim(sensor.get('resolution_x'), 720)
        res_y = _get_dim(sensor.get('resolution_y'), 720)
        
        cam_aspect = res_x / res_y
        field_aspect = field_size_x / field_size_y
        aspect_ratio_diff = abs(cam_aspect - field_aspect) / field_aspect if field_aspect > 0 else 0
        aspect_ratio_valid = aspect_ratio_diff < 0.05
        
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
    """
    Load the meta-parameters for the dataset providing the distribution context.
    Standardized to load 'params.json' from the dataset root (image's parent directory).
    """
    params_path = image_path.parent / "params.json"
    if params_path.exists():
        try:
            with open(params_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading master distribution {params_path.name}: {e}")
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
    image_path: Path
) -> Dict[str, Any]:
    """
    Unified metadata extraction for an image.
    Standardized to use _params.json for image-specific grounding
    and params.json for dataset-level distribution context.
    """
    # 1. Load basic image info
    try:
        from PIL import Image
        with Image.open(image_path) as img:
            image_width, image_height = img.size
    except Exception as e:
        print(f"Warning: Could not open image {image_path.name}: {e}")
        image_width, image_height = 0, 0

    # 2. Extract grounding data from {image_stem}_params.json
    grounding = extract_grounding_info(
        image_path, 
        image_width=image_width, 
        image_height=image_height
    )
    
    # 3. Extract plot-level metadata from filename
    m = re.search(r"dap_(\d+)_plot_(\d+)_(\d+)", image_path.stem)
    dap = int(m.group(1)) if m else grounding.get('dap', 10)
    bed = int(m.group(2)) if m else 1
    row = int(m.group(3)) if m else 1

    # Standardize result
    meta = {
        'image_width': image_width,
        'image_height': image_height,
        'dap': dap,
        'bed': bed,
        'row': row,
        'plant_count': grounding.get('plant_count', 0),
        'locations': grounding.get('locations', []),
        'sun_elevation': grounding.get('sun_elevation', 45.0),
        'sun_azimuth': grounding.get('sun_azimuth', 180.0),
        'plot_size_x': grounding.get('field_size_x', 1.0),
        'plot_size_y': grounding.get('field_size_y', 1.0),
        'aspect_ratio_valid': grounding.get('aspect_ratio_valid', True)
    }

    return meta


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
    global _CHL_RANGE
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
    chl_min, chl_max = 5.0, 110.0   # Updated to match real_ortho_chl dataset (N=120, range 5.45–107.52)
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

    # Publish the active chlorophyll range so generate_reasoning_for_params() can use it
    _CHL_RANGE = (float(chl_min), float(chl_max))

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
        "    *Calibration Note*: Low sun elevation (0-5°) can make plants appear excessively bright or yellowish due to scattering; do not assume low chlorophyll solely because of this brightness.",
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
Your task is to extract all simulation parameters that produced the provided image.

--- Parameter Reference ---

{build_parameter_reference_prompt(params_distribution, metadata, image_width, image_height, plot_width, plot_height)}
"""
    if add_json_schema and json_template:
        prompt += f"\nJSON Schema:\n```json\n{json_template}\n```\n"

    prompt += '''
--- Output Requirements ---

For each analysis, you MUST follow this structure:
1. **Reasoning Analysis**: Provide a detailed verbal analysis of the image features.
2. **JSON Result**: Provide the final parameters in a strictly valid JSON code block.

### Step-by-Step Reasoning Analysis:
Perform the following four steps before generating the JSON. If "Ground truth hints" are provided for the target image, search for corresponding "Hint #" labels and explicitly incorporate them into your analysis to verify your visual observations.

1. Lighting & Perspective: Identify the orientation and direction of shadows. 
   - Rule: Sun Azimuth = (Shadow Direction + 180) mod 360.
   - Estimate Sun Elevation from the relative length of shadows.
   - Note the camera height (drone perspective: overhead vs. close-up).

2. Days After Planting (DAP): Assess the plant development stage.
   - Analyze leaf count, canopy size, and reproductive structures.
   - Refer to the **Parameter Reference (Section 1)** for stage-to-DAP mapping.

3. Plant Localization & Geometry: 
   - Methodology: Refer to **Counting Guidance (Section 3a)** for stage-specific density estimation.
   - Spatial Anchors: Identify clusters in the top-left, center, bottom-right, etc.
   - Grounding: List coordinates (rx, ry) [0, 1000] for each plant.
   - Transformation: Calculate meters: x = (rx/1000 - 0.5) * plot_size_x, y = -(ry/1000 - 0.5) * plot_size_y.

4. Biophysical Properties:
   - Chlorophyll: Analyze the specific shade of green (dark vs. pale). **Lighting Correction**: If Hint 1 show sun elevation < 5°, account for "over-illumination" scattering which makes leaves look yellower than they actually are.
   - Specular: Note the leaf glossiness and highlights.
   - Architecture: Determine leaf_pitch (upward/spiky vs. drooping/wilted).

--- Output Rules [CRITICAL] ---
- MANDATORY STEP: Produce a detailed reasoning text first.
- MANDATORY STEP: Immediately following the reasoning, produce exactly ONE valid JSON code block enclosed in triple backticks: ```json <content> ```.
- FAILURE CONDITION: A response without a ```json ... ``` block is invalid and will be rejected. 
- Required top-level JSON keys: seed, metadata, environment, field, plant_properties, camera.
- The JSON must NOT contain a "reasoning" key; keep the reasoning in the verbal section.
- Integrity: List ALL plants. Do not truncate the plants array.
- Syntactic Purity: No comments or extra text inside the JSON block.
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
    
    # Identify all parameter files as the ground truth anchors
    params_files = list(search_dir.glob("*_params.json"))
    
    # Fallback for older convention
    if not params_files:
        params_files = [p for p in search_dir.glob("dap_*.json") 
                        if not any(x in p.name for x in ["_camera", "_masks", "_boxes"])]

    # Group images by item identifier
    images_by_item = defaultdict(list)
    
    for p_file in params_files:
        filename = p_file.stem
        
        # 1. Parse DAP
        # Format: dap_<N>_... or genotype_<G>_dap_<N>_...
        dap = None
        m_dap = re.search(r'dap_(\d+)', filename)
        if m_dap:
            try:
                dap = int(m_dap.group(1))
            except ValueError:
                continue
            
        if dap is None or dap not in dap_values:
            continue

        # 2. Resolve image stem and item ID
        if filename.endswith("_params"):
            stem = filename[:-7]
        else:
            stem = filename
            
        # Extract item identifier (e.g. plot_1_1_0000)
        # We strip the 'dap_N_' prefix or normalize genotype patterns
        item_id = stem
        if stem.startswith(f"dap_{dap}_"):
             item_id = stem[len(f"dap_{dap}_"):]
        elif f"_dap_{dap}_" in stem:
             # Handle genotype_G_dap_N_scene_S
             item_id = stem.replace(f"_dap_{dap}", "")

        # 3. Resolve paired image
        img_match = None
        for ext in [".jpeg", ".png", ".jpg"]:
            img_path = search_dir / f"{stem}{ext}"
            if img_path.exists():
                img_match = img_path
                break
        
        if img_match:
            images_by_item[item_id].append((dap, img_match))

    # Sort items and their images
    sorted_items = []
    item_ids = sorted(images_by_item.keys(), key=lambda x: parse_item_id(x, dataset_type))
    
    for item_id in item_ids:
        # Sort images by DAP
        dap_imgs = sorted(images_by_item[item_id], key=lambda x: x[0])
        sorted_items.append((item_id, [img for _, img in dap_imgs]))

    return sorted_items, dataset_type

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
) -> List[Tuple[Path, Optional[int]]]:
    """
    Prepare the ordered list of (image_path, plot_idx) to process.

    The real_ortho branch (live TIF cropping, DroneOrthoDataset) has been removed.
    Offline orthophoto cropping is handled by construct_real_chl_dataset.py.

    Both 'real_cropped' and synthetic modes share the same logic:
    - Glob all images from dataset_dir.
    - Filter stray files via _is_valid_data_image.
    - Apply optional DAP tolerance filter (args.processing_dap).
    - Group by plot key, sort, then slice [args.start : args.end].
    """
    processing_dap = getattr(args, 'processing_dap', None)
    image_extensions = (".jpeg", ".jpg", ".png")

    if dataset_type in ("real_cropped", "synthetic_plot", "synthetic_random"):
        # Use our standardized, Grounding-First discovery logic
        processing_dap = getattr(args, 'processing_dap', None)
        if isinstance(processing_dap, int):
            dap_values = [processing_dap]
        else:
            dap_values = DAP_VALUES # Default to all configured DAPs

        all_items_with_images, _ = get_items_with_images(
            dap_values=dap_values,
            dataset_dir=dataset_dir,
            dataset_type=dataset_type
        )

        # Apply slicing [args.start : args.end]
        items_subset = all_items_with_images[args.start:args.end]
        
        # Flatten the grouped images into the simple list format expected by the inference runner
        imgs = []
        for it_id, paths in items_subset:
            for p in paths:
                imgs.append((p, None))
        return imgs

    else:
        raise ValueError(
            f"Unsupported dataset_type '{dataset_type}'. "
            f"Valid types: 'real_cropped', 'synthetic_plot', 'synthetic_random'."
        )
