import sys
import os
from pathlib import Path
from datetime import date

# Add scripts to path
sys.path.append(os.path.abspath("../scripts"))
from prompt_generation import get_gt_sun_position_from_filename

PROJECT_ROOT = Path(os.getcwd()).parent
REAL_ORTHO_GEOJSON = PROJECT_ROOT / "data/raw/2025_Davis/Plot-Boundary-WGS84.geojson"
REAL_DATA_ROOT = PROJECT_ROOT / "data/raw/2025_Davis/real_data"
PLANTING_DATE = date(2025, 5, 27)
PLANTING_DATE_STR = PLANTING_DATE.strftime("%Y-%m-%d")

test_stem = "dap_49_plot_3_4_0000"
el, az = get_gt_sun_position_from_filename(test_stem)

print(f"Test Stem: {test_stem}")
print(f"GeoJSON: {REAL_ORTHO_GEOJSON} (Exists: {REAL_ORTHO_GEOJSON.exists()})")
print(f"Data Root: {REAL_DATA_ROOT} (Exists: {REAL_DATA_ROOT.exists()})")
print(f"Planting Date: {PLANTING_DATE_STR}")
print(f"Result: Elevation={el}, Azimuth={az}")

# Check TIF files in Data Root
tif_files = list(Path(REAL_DATA_ROOT).glob("*-RGB.tif"))
print(f"Found {len(tif_files)} TIF files in {REAL_DATA_ROOT}")
if tif_files:
    print(f"First TIF: {tif_files[0].name}")
