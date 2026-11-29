#!/usr/bin/env python3
import os
import re
import csv
from pathlib import Path
from datetime import datetime
from PIL import Image
import argparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Convert 2024 Davis Real TIFF dataset to PNG")
    parser.add_argument("--source", type=str, default=str(PROJECT_ROOT / "data/raw/2024_Davis_Real_tifs"), help="Source TIFF directory")
    parser.add_argument("--target", type=str, default=str(PROJECT_ROOT / "data/raw/2024_Davis_Real/HELIOS_2024"), help="Target PNG directory")
    parser.add_argument("--mapping", type=str, default=str(PROJECT_ROOT / "data/raw/2024_Davis_Real_tifs/All grain legumes_2024 trial_for Earl.csv"), help="Mapping CSV")
    parser.add_argument("--planting-date", type=str, default="2024-05-23", help="Planting date (YYYY-MM-DD)")
    return parser.parse_args()

def load_mapping(mapping_path):
    mapping = {}
    with open(mapping_path, mode='r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                plot_id = int(row['Plot'])
                bed = int(row['Bed'])
                tier = int(row['Tier'])
                mapping[plot_id] = (bed, tier)
            except (ValueError, KeyError):
                continue
    return mapping

def process_image(img_path, target_path, dap, bed, tier):
    try:
        with Image.open(img_path) as img:
            # Rotate CCW 90 degrees
            img = img.rotate(90, expand=True)
            
            # Resize longest side to 1080
            w, h = img.size
            if w > h:
                new_w = 1080
                new_h = int(h * (1080 / w))
            else:
                new_h = 1080
                new_w = int(w * (1080 / h))
            
            img = img.resize((new_w, new_h), Image.LANCZOS)
            
            # Save as PNG
            img.save(target_path, "PNG")
            return True
    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return False

def main():
    args = parse_args()
    source_dir = Path(args.source)
    target_dir = Path(args.target)
    target_dir.mkdir(parents=True, exist_ok=True)
    
    mapping = load_mapping(args.mapping)
    planting_date = datetime.strptime(args.planting_date, "%Y-%m-%d")
    
    tif_files = list(source_dir.rglob("*.tif"))
    print(f"Found {len(tif_files)} TIFF files.")
    
    count = 0
    for tif_path in tif_files:
        # Expected format: MM_DD_YYYY_P{PlotID}.tif
        # Example: 07_08_2024_P15.tif
        match = re.match(r"(\d{2})_(\d{2})_(\d{4})_P(\d+)", tif_path.stem)
        if not match:
            continue
            
        month, day, year, plot_id_str = match.groups()
        plot_id = int(plot_id_str)
        
        if plot_id not in mapping:
            print(f"Warning: Plot {plot_id} not found in mapping. Skipping {tif_path.name}")
            continue
            
        bed, tier = mapping[plot_id]
        
        # Calculate DAP
        file_date = datetime(int(year), int(month), int(day))
        dap = (file_date - planting_date).days
        
        # Target filename: dap_{dap}_plot_{bed}_{tier}_orig.png
        target_name = f"dap_{dap}_plot_{bed}_{tier}_orig.png"
        target_path = target_dir / target_name
        
        if process_image(tif_path, target_path, dap, bed, tier):
            count += 1
            if count % 10 == 0:
                print(f"Processed {count} images...")

    print(f"Finished. Total processed: {count}")

if __name__ == "__main__":
    main()
