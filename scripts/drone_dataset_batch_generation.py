#!/usr/bin/env python3
"""
Drone Dataset Batch Generation Script for SLURM
================================================
Generates synthetic drone dataset from HELIOS simulation.
Supports two modes:
1. drone_ds: Based on real drone orthophoto plots
2. virtual_genotype: Based on synthetic genotypes and scenes

Usage:
    # Drone orthophoto mode
    python drone_dataset_batch_generation.py --start 0 --end 20 --mode drone_ds --dap 10,30,50
    
    # Virtual genotype mode
    python drone_dataset_batch_generation.py --start 0 --end 50 --mode virtual_genotype
    
Arguments:
    --start: Start index (inclusive)
    --end: End index (exclusive)
    --mode: Generation mode: 'drone_ds' or 'virtual_genotype'
    --dap: DAP values (comma-separated, only for drone_ds mode, default: 10,30,50,70,90)
    --dataset-dir: Output directory for generated dataset
"""

import os
import sys
import json
import argparse
import subprocess
import shutil
import re
import time
import traceback
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from tqdm.auto import tqdm
import numpy as np

# Set matplotlib to non-interactive backend BEFORE importing
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend to prevent GUI hangs

# Import heavy dependencies only when needed (not for counting)
cv2 = None
plt = None
patches = None
measure = None

# --- Simulator source locations ---------------------------------------------
# The simulator sources live in the vendored `simulator/` directory. The internal
# `Digital-Crops` submodule is only used as a fallback (it still holds the
# notebooks and the pre-built binary trees that are not vendored).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIMULATOR_DIR = PROJECT_ROOT / "simulator"
DIGITAL_CROPS_PATH = PROJECT_ROOT / "Digital-Crops"
LEGACY_SIMULATOR_PATH = DIGITAL_CROPS_PATH / "projects" / "syntheticdata_generation"

# Build directory names that may hold a compiled Helios binary.
HELIOS_BUILD_DIR_NAMES = ("build", "build_release", "build_ellie")


def _has_helios_build(directory: Path) -> bool:
    """True when `directory` holds a compiled Helios build tree or binary."""
    if (directory / "main").is_file():
        return True
    return any((directory / name).is_dir() for name in HELIOS_BUILD_DIR_NAMES)


def _select_simulator_dir() -> Path:
    """Prefer the vendored `simulator/` tree.

    Falls back to the internal `Digital-Crops` checkout when `simulator/` has
    neither a build directory nor a compiled binary.
    """
    if _has_helios_build(SIMULATOR_DIR):
        return SIMULATOR_DIR
    if LEGACY_SIMULATOR_PATH.is_dir():
        return LEGACY_SIMULATOR_PATH
    return SIMULATOR_DIR


SYNTH_DATA_PATH = _select_simulator_dir()

# `simulator/` takes precedence over `Digital-Crops/projects/syntheticdata_generation`.
for _import_path in (DIGITAL_CROPS_PATH, LEGACY_SIMULATOR_PATH, SIMULATOR_DIR):
    if _import_path.is_dir() and str(_import_path) not in sys.path:
        sys.path.insert(0, str(_import_path))

# Import required modules
import rasterio
from rasterio.mask import mask
import geopandas as gpd
from shapely.geometry import box, mapping
from PIL import Image

# Import DroneOrthoDataset - will be loaded dynamically when needed
DroneOrthoDataset = None


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def is_valid_image(image_path):
    """
    Check if an image file exists and can be opened.
    
    Args:
        image_path: Path to image file
        
    Returns:
        bool: True if file exists and is a valid image, False otherwise
    """
    if not os.path.exists(image_path):
        return False

    try:
        with Image.open(image_path) as img:
            img.verify()  # Verify that it's a valid image
        return True
    except Exception as e:
        # Image exists but is corrupted or cannot be opened
        print(f"Warning: Invalid image file {image_path}: {e}")
        return False


def is_scene_complete(dataset_dir, output_stem):
    """
    Check whether a rendered scene has all required output artifacts.

    Args:
        dataset_dir: Output dataset directory
        output_stem: Base output name used by HELIOS (without extension)

    Returns:
        bool: True if required scene outputs exist and image is valid
    """
    required_files = [
        f"{output_stem}_0000.jpeg",
        f"{output_stem}_0000_camera.json",
        f"{output_stem}_0000_boxes.txt",
        f"{output_stem}_0000_masks.json",
    ]

    image_path = os.path.join(dataset_dir, f"{output_stem}_0000.jpeg")
    if not is_valid_image(image_path):
        return False

    for filename in required_files[1:]:
        if not os.path.exists(os.path.join(dataset_dir, filename)):
            return False

    return True


def run_helios_with_timeout(params_path, output_dir, helios_path, seed=None, timeout_seconds=1800):
    """Run HELIOS with a timeout to prevent indefinite hangs on problematic scenes."""
    output_name = Path(params_path).stem
    command = ["./main", "-h", "1.0", "-o", str(output_dir), "-n", output_name, "-f", str(params_path), "--xml"]
    if seed is not None:
        command.extend(["-s", str(seed)])

    try:
        result = subprocess.run(
            command,
            cwd=str(helios_path),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        return result
    except subprocess.TimeoutExpired as e:
        raise TimeoutError(
            f"HELIOS timed out after {timeout_seconds}s for params: {params_path}"
        ) from e


def write_helios_debug_log(log_path, command, returncode=None, stdout_text="", stderr_text="", elapsed_seconds=None, timeout=False):
    """Write a per-scene HELIOS debug log file."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("HELIOS Debug Log\n")
        f.write("=" * 80 + "\n")
        f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        if elapsed_seconds is not None:
            f.write(f"Elapsed Seconds: {elapsed_seconds:.2f}\n")
        if returncode is not None:
            f.write(f"Return Code: {returncode}\n")
        f.write(f"Timeout: {timeout}\n")
        f.write(f"Command: {' '.join(command)}\n\n")
        f.write("STDOUT\n")
        f.write("-" * 80 + "\n")
        f.write(stdout_text or "(empty)\n")
        f.write("\nSTDERR\n")
        f.write("-" * 80 + "\n")
        f.write(stderr_text or "(empty)\n")


def write_helios_debug_start(log_path, command):
    """Write a start marker so debug files appear immediately when a scene begins."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("HELIOS Debug Log\n")
        f.write("=" * 80 + "\n")
        f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        f.write("Status: started\n")
        f.write(f"Command: {' '.join(command)}\n")


def append_helios_failure_debug(log_path, scene_name, stage, error_text, traceback_text):
    """Append failure context for a scene so exceptions never fail silently."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 80 + "\n")
        f.write("FAILURE CONTEXT\n")
        f.write("=" * 80 + "\n")
        f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        f.write(f"Scene: {scene_name}\n")
        f.write(f"Stage: {stage}\n")
        f.write(f"Error: {error_text}\n\n")
        f.write("Traceback\n")
        f.write("-" * 80 + "\n")
        f.write(traceback_text)


# =============================================================================
# HELPER FUNCTIONS FROM NOTEBOOK
# =============================================================================

def calculate_required_fov(camera_height, plot_width, plot_height, image_width, image_height, margin_factor=1.1, verbose=False):
    """
    Calculate required HFOV and VFOV to cover the entire plot area.
    
    Args:
        camera_height: Camera height above ground (meters)
        plot_width: Plot width in meters (X direction)
        plot_height: Plot height in meters (Y direction)
        image_width: Image width in pixels
        image_height: Image height in pixels
        margin_factor: Safety margin to ensure full coverage (default: 1.1 = 10% margin)
    
    Returns:
        tuple: (HFOV_degrees, VFOV_degrees)
    """
    import math
    
    # Calculate required FOV to see the entire plot with margin
    required_width_coverage = plot_width * margin_factor
    required_height_coverage = plot_height * margin_factor
    
    # Calculate FOV angles in radians
    HFOV_rad = 2.0 * math.atan(required_width_coverage / (2.0 * camera_height))
    VFOV_rad = 2.0 * math.atan(required_height_coverage / (2.0 * camera_height))
    
    # Convert to degrees
    HFOV_deg = math.degrees(HFOV_rad)
    VFOV_deg = math.degrees(VFOV_rad)
    
    if verbose:
        actual_width_coverage = 2.0 * camera_height * math.tan(HFOV_rad / 2.0)
        actual_height_coverage = 2.0 * camera_height * math.tan(VFOV_rad / 2.0)
        print(f"Camera height: {camera_height:.2f} m")
        print(f"Calculated HFOV: {HFOV_deg:.2f}°, VFOV: {VFOV_deg:.2f}°")
        print(f"Ground coverage: {actual_width_coverage:.2f} m x {actual_height_coverage:.2f} m")
    
    return HFOV_deg, VFOV_deg


# =============================================================================
# COUNT FUNCTIONS (for pre-calculation)
# =============================================================================

def count_drone_ds_tasks(ortho_path, geojson_path, dap_values):
    """
    Count total number of plots from drone orthophoto dataset.
    
    Returns:
        int: Total number of tasks (plots × DAPs)
    """
    # Import DroneOrthoDataset dynamically
    # This assumes the class is defined in the notebook or a separate module
    # For now, we'll just count plots from the GeoJSON directly
    import geopandas as gpd
    
    # Read GeoJSON to count plots
    plots_gdf = gpd.read_file(geojson_path)
    num_plots = len(plots_gdf)
    num_daps = len(dap_values)
    total_tasks = num_plots * num_daps
    
    print(f"Drone DS Mode:")
    print(f"  - Number of plots: {num_plots}")
    print(f"  - Number of DAPs: {num_daps} {dap_values}")
    print(f"  - Total tasks: {total_tasks}")
    
    return total_tasks, num_plots


def count_virtual_genotype_tasks(num_genotypes, num_scenes, num_daps):
    """
    Count total number of tasks for virtual genotype mode.
    
    Returns:
        int: Total number of tasks (genotypes × scenes × DAPs)
    """
    total_tasks = num_genotypes * num_scenes * num_daps
    
    print(f"Virtual Genotype Mode:")
    print(f"  - Number of genotypes: {num_genotypes}")
    print(f"  - Number of scenes per genotype: {num_scenes}")
    print(f"  - Number of DAPs: {num_daps}")
    print(f"  - Total tasks: {total_tasks}")
    
    return total_tasks


# =============================================================================
# DRONE DS MODE (Based on real orthophoto plots)
# =============================================================================

def generate_drone_ds(start_idx, end_idx, dap_values, ortho_path, geojson_path, dem_path,
                     dataset_dir, params_template, helios_path="build_release", job_id=None,
                     num_jobs=None, helios_timeout=1800, helios_debug=False, helios_log_dir=None):
    """
    Generate dataset from drone orthophoto plots.
    
    Args:
        start_idx: Start plot index (inclusive) - used if job_id is None
        end_idx: End plot index (exclusive) - used if job_id is None
        dap_values: List of DAP values to generate
        ortho_path: Path to orthophoto TIFF
        geojson_path: Path to plot boundary GeoJSON
        dem_path: Path to DEM TIFF (optional)
        dataset_dir: Output directory
        params_template: Template parameters dictionary
        helios_path: Path to HELIOS build directory
        job_id: Job ID for round-robin distribution (0-indexed)
        num_jobs: Total number of jobs for round-robin distribution
        helios_timeout: Maximum seconds to wait for a single HELIOS run
        helios_debug: Enable per-scene HELIOS debug logging
        helios_log_dir: Directory for HELIOS debug logs
    """
    # Load heavy dependencies
    global cv2, plt, patches, measure
    if cv2 is None:
        import cv2 as cv2_module
        cv2 = cv2_module
    if plt is None:
        import matplotlib.pyplot as plt_module
        plt = plt_module
        # Ensure non-interactive backend
        plt.ioff()  # Turn off interactive mode
    if patches is None:
        import matplotlib.patches as patches_module
        patches = patches_module
    if measure is None:
        from skimage import measure as measure_module
        measure = measure_module
    
    # Load the notebook to get DroneOrthoDataset class
    # This is a workaround - ideally the class should be in a separate module
    import nbformat
    from nbconvert import PythonExporter
    
    print(f"\n{'='*80}")
    print(f"Drone DS Mode: Processing plots {start_idx} to {end_idx-1}")
    print(f"{'='*80}\n")
    
    # Load notebook and extract DroneOrthoDataset class
    # The notebook is not vendored, so look in the simulator tree first and
    # then in the internal Digital-Crops checkout.
    notebook_path = None
    for _candidate_dir in (SIMULATOR_DIR, LEGACY_SIMULATOR_PATH):
        _candidate = _candidate_dir / "generate_dataset_drone.ipynb"
        if _candidate.exists():
            notebook_path = _candidate
            break
    if notebook_path is None:
        raise FileNotFoundError(
            "generate_dataset_drone.ipynb not found in "
            f"{SIMULATOR_DIR} nor {LEGACY_SIMULATOR_PATH}"
        )
    
    print(f"Loading DroneOrthoDataset class from notebook: {notebook_path}")
    
    # Read notebook
    with open(notebook_path, 'r') as f:
        nb = nbformat.read(f, as_version=4)
    
    # Find cell containing DroneOrthoDataset class definition
    drone_dataset_code = None
    for cell in nb.cells:
        if cell.cell_type == 'code' and 'class DroneOrthoDataset:' in cell.source:
            drone_dataset_code = cell.source
            break
    
    if drone_dataset_code is None:
        raise RuntimeError("Could not find DroneOrthoDataset class in notebook")
    
    # Execute the class definition in the current namespace
    # Replace plt.show() with plt.close('all') to prevent GUI hangs
    drone_dataset_code = drone_dataset_code.replace('plt.show()', 'plt.close("all")')
    # Also disable any show=True parameters
    drone_dataset_code = drone_dataset_code.replace('show=True', 'show=False')
    
    exec(drone_dataset_code, globals())
    
    # Now initialize dataset
    drone_ds = DroneOrthoDataset(
        ortho_path=Path(ortho_path),
        dem_path=Path(dem_path) if dem_path else None,
        geojson_path=Path(geojson_path),
        program_path=helios_path,
        use_sam=False,
        debug=False
    )
    
    total_plots = len(drone_ds)
    
    # Determine which plots to process
    if job_id is not None and num_jobs is not None:
        # Round-robin distribution: job processes plots where (plot_idx % num_jobs) == job_id
        plot_indices = [i for i in range(total_plots) if i % num_jobs == job_id]
        print(f"Round-robin mode: Job {job_id}/{num_jobs} processing {len(plot_indices)} plots")
        print(f"  Plot indices: {plot_indices[0]}, {plot_indices[1]}, ..., {plot_indices[-1]} (every {num_jobs}th plot)")
    else:
        # Linear distribution: process plots from start_idx to end_idx
        if end_idx > total_plots:
            print(f"Warning: end_idx ({end_idx}) exceeds total plots ({total_plots}). Adjusting to {total_plots}")
            end_idx = total_plots
        plot_indices = list(range(start_idx, end_idx))
        print(f"Linear mode: Processing plots {start_idx} to {end_idx-1}")
    
    os.makedirs(dataset_dir, exist_ok=True)

    if helios_log_dir:
        os.makedirs(helios_log_dir, exist_ok=True)
    if helios_debug:
        print(f"HELIOS debug logging enabled: {helios_log_dir}", flush=True)

    # Build task list first so tqdm reflects real render workload.
    tasks_to_render = []
    total_candidates = len(plot_indices) * len(dap_values)
    for idx in plot_indices:
        meta = drone_ds._files[idx]
        for dap in dap_values:
            output_stem = f"dap_{dap}_plot_{meta['bed']}_{meta['row']}"
            if not is_scene_complete(dataset_dir, output_stem):
                tasks_to_render.append((idx, dap, meta))
    
    # Track statistics
    skipped = total_candidates - len(tasks_to_render)
    generated = 0
    failed = 0

    print(f"Total candidate scenes: {total_candidates}")
    print(f"Missing scenes to render: {len(tasks_to_render)}")
    print(f"Already complete (skip): {skipped}")
    if helios_debug and tasks_to_render:
        preview = [f"dap_{dap}_plot_{meta['bed']}_{meta['row']}" for _, dap, meta in tasks_to_render[:5]]
        print(f"[DEBUG] First missing scenes: {preview}", flush=True)

    if len(tasks_to_render) == 0:
        print("No missing scenes. Nothing to render.")
        print(f"\n{'='*80}")
        print(f"Drone DS Generation Complete")
        print(f"  - Generated: {generated}")
        print(f"  - Skipped (already exists): {skipped}")
        print(f"  - Failed: {failed}")
        print(f"{'='*80}\n")
        return
    
    # Iterate over only missing scene tasks.
    for idx, dap, meta in tqdm(tasks_to_render, desc="Rendering missing scenes", total=len(tasks_to_render)):
        output_stem = f"dap_{dap}_plot_{meta['bed']}_{meta['row']}"
        scene_label = f"plot={idx} bed={meta['bed']} row={meta['row']} dap={dap}"
        debug_log_path = os.path.join(helios_log_dir, f"{output_stem}.log") if helios_log_dir else None
        stage = "start"
        scene_start = time.time()

        try:
            if helios_debug:
                print(f"[SCENE] Begin {scene_label}", flush=True)

            # Load image and localize plants
            stage = "load_plot_image"
            t0 = time.time()
            img, _ = drone_ds[idx]
            if helios_debug:
                print(f"[SCENE] {output_stem}: loaded image in {time.time() - t0:.2f}s", flush=True)

            stage = "localize_plants"
            t0 = time.time()
            results = drone_ds.localize_plants(idx=idx, min_size=5, histogram_norm=False, use_sam=False, show=False)
            if helios_debug:
                try:
                    n_results = len(results)
                except Exception:
                    n_results = "unknown"
                print(f"[SCENE] {output_stem}: localized plants={n_results} in {time.time() - t0:.2f}s", flush=True)

            # Generate params
            stage = "generate_params"
            t0 = time.time()
            params_path = drone_ds.generate_params(
                idx,
                results,
                params_template,
                age=dap,
                use_dem_ground=False,
                dem_scale_z=0.1,
                camera_height=5.0,
                plot_size_buffer=1.0,
                dem_subsample=1,
                output_dir=dataset_dir,
                output_suffix=f"dap_{dap}"
            )
            if helios_debug:
                print(f"[SCENE] {output_stem}: generated params {params_path} in {time.time() - t0:.2f}s", flush=True)

            stage = "prepare_helios"
            helios_cmd = ["./main", "-h", "1.0", "-o", str(dataset_dir), "-n", output_stem, "-f", str(params_path), "--xml", "-s", str(idx)]
            if helios_debug:
                print(f"[HELIOS] Starting scene {output_stem}", flush=True)
                if debug_log_path:
                    print(f"[HELIOS] Debug log path: {debug_log_path}", flush=True)
                    write_helios_debug_start(debug_log_path, helios_cmd)
                print(f"[HELIOS] Timeout configured: {helios_timeout}s", flush=True)

            # Run HELIOS with timeout to avoid indefinite hangs.
            stage = "run_helios"
            run_start = time.time()
            try:
                helios_result = run_helios_with_timeout(
                    params_path=params_path,
                    output_dir=dataset_dir,
                    helios_path=helios_path,
                    seed=idx,
                    timeout_seconds=helios_timeout,
                )
                elapsed = time.time() - run_start
                if helios_debug and debug_log_path:
                    write_helios_debug_log(
                        debug_log_path,
                        helios_cmd,
                        returncode=helios_result.returncode,
                        stdout_text=helios_result.stdout,
                        stderr_text=helios_result.stderr,
                        elapsed_seconds=elapsed,
                        timeout=False,
                    )
                if helios_debug:
                    print(f"[HELIOS] Completed scene {output_stem} in {elapsed:.1f}s (rc={helios_result.returncode})", flush=True)
            except TimeoutError:
                elapsed = time.time() - run_start
                if helios_debug and debug_log_path:
                    write_helios_debug_log(
                        debug_log_path,
                        helios_cmd,
                        returncode=None,
                        stdout_text="",
                        stderr_text=f"Timeout after {helios_timeout}s",
                        elapsed_seconds=elapsed,
                        timeout=True,
                    )
                if helios_debug:
                    print(f"[HELIOS] Timeout scene {output_stem} after {elapsed:.1f}s", flush=True)
                raise

            stage = "validate_helios_result"
            if helios_result.returncode != 0:
                stderr_tail = (helios_result.stderr or "").strip().splitlines()
                stderr_tail = " | ".join(stderr_tail[-3:]) if stderr_tail else "(no stderr)"
                raise RuntimeError(
                    f"HELIOS failed with exit code {helios_result.returncode}. stderr tail: {stderr_tail}"
                )
            generated += 1
            if helios_debug:
                print(f"[SCENE] Success {output_stem} total={time.time() - scene_start:.2f}s", flush=True)

        except Exception as e:
            tb_text = traceback.format_exc()
            print(f"Error processing plot {idx} (bed {meta['bed']}, row {meta['row']}), DAP {dap}: {e}")
            print(f"[SCENE] Failure {output_stem} at stage={stage}")
            print(tb_text)
            if debug_log_path:
                append_helios_failure_debug(
                    debug_log_path,
                    scene_name=output_stem,
                    stage=stage,
                    error_text=str(e),
                    traceback_text=tb_text,
                )
            failed += 1
    
    print(f"\n{'='*80}")
    print(f"Drone DS Generation Complete")
    print(f"  - Generated: {generated}")
    print(f"  - Skipped (already exists): {skipped}")
    print(f"  - Failed: {failed}")
    print(f"{'='*80}\n")


# =============================================================================
# VIRTUAL GENOTYPE MODE (Based on synthetic genotypes)
# =============================================================================

def generate_virtual_genotypes(start_idx, end_idx, num_genotypes, num_scenes, dap_start, dap_end, dap_step,
                              dataset_dir, helios_path="build_release", seed=42):
    """
    Generate dataset from virtual genotypes.
    
    Args:
        start_idx: Start task index (inclusive) - corresponds to (genotype, scene, dap) combinations
        end_idx: End task index (exclusive)
        num_genotypes: Number of genotypes
        num_scenes: Number of scenes per genotype per DAP
        dap_start: Starting DAP value
        dap_end: Ending DAP value (inclusive)
        dap_step: DAP step size
        dataset_dir: Output directory
        helios_path: Path to HELIOS build directory
        seed: Random seed for genotype generation
    """
    print(f"\n{'='*80}")
    print(f"Virtual Genotype Mode: Processing tasks {start_idx} to {end_idx-1}")
    print(f"{'='*80}\n")
    
    # Generate genotypes (same for all tasks)
    genotypes = generate_genotypes(num_genotypes, seed)
    dap_values = list(range(dap_start, dap_end + 1, dap_step))
    
    os.makedirs(dataset_dir, exist_ok=True)
    
    # Calculate task mapping: task_idx -> (genotype_idx, scene_idx, dap_idx)
    # Total tasks = num_genotypes × num_scenes × num_daps
    num_daps = len(dap_values)
    total_tasks = num_genotypes * num_scenes * num_daps
    
    if end_idx > total_tasks:
        print(f"Warning: end_idx ({end_idx}) exceeds total tasks ({total_tasks}). Adjusting to {total_tasks}")
        end_idx = total_tasks
    
    # Build pending task list so tqdm reflects real render workload.
    all_task_indices = list(range(start_idx, end_idx))
    pending_task_indices = []
    for task_idx in all_task_indices:
        genotype_idx = task_idx // (num_scenes * num_daps)
        remainder = task_idx % (num_scenes * num_daps)
        dap_idx = remainder // num_scenes
        scene_idx = remainder % num_scenes
        dap = dap_values[dap_idx]
        output_stem = f"genotype_{genotype_idx}_dap_{dap}_scene_{scene_idx}"
        if not is_scene_complete(dataset_dir, output_stem):
            pending_task_indices.append(task_idx)

    # Track statistics
    skipped = len(all_task_indices) - len(pending_task_indices)
    generated = 0
    failed = 0

    print(f"Total candidate scenes: {len(all_task_indices)}")
    print(f"Missing scenes to render: {len(pending_task_indices)}")
    print(f"Already complete (skip): {skipped}")

    if len(pending_task_indices) == 0:
        print("No missing scenes. Nothing to render.")
        print(f"\n{'='*80}")
        print(f"Virtual Genotype Generation Complete")
        print(f"  - Generated: {generated}")
        print(f"  - Skipped (already exists): {skipped}")
        print(f"  - Failed: {failed}")
        print(f"{'='*80}\n")
        return
    
    for task_idx in tqdm(pending_task_indices, desc="Rendering missing scenes", total=len(pending_task_indices)):
        # Convert linear task_idx to (genotype_idx, dap_idx, scene_idx)
        genotype_idx = task_idx // (num_scenes * num_daps)
        remainder = task_idx % (num_scenes * num_daps)
        dap_idx = remainder // num_scenes
        scene_idx = remainder % num_scenes
        
        dap = dap_values[dap_idx]
        genotype = genotypes[genotype_idx]
        
        try:
            # Generate scene for this genotype, DAP, and scene
            generate_scene(genotype_idx, genotype, scene_idx, dap, dataset_dir, helios_path)
            generated += 1
            
        except FileExistsError:
            # Scene already exists, skip
            skipped += 1
            
        except Exception as e:
            print(f"Error generating genotype {genotype_idx}, scene {scene_idx}, DAP {dap}: {e}")
            failed += 1
    
    print(f"\n{'='*80}")
    print(f"Virtual Genotype Generation Complete")
    print(f"  - Generated: {generated}")
    print(f"  - Skipped (already exists): {skipped}")
    print(f"  - Failed: {failed}")
    print(f"{'='*80}\n")


def generate_genotypes(num_genotypes, seed=42):
    """Generate randomized genotypes."""
    np.random.seed(seed)
    genotypes = []
    
    for i in range(num_genotypes):
        # Generate min and max values ensuring min < max
        plant_count_min = int(np.random.uniform(3, 8))
        plant_count_max = int(np.random.uniform(plant_count_min + 1, 15))
        
        spacing_x_min = np.random.uniform(0.3, 0.5)
        spacing_x_max = np.random.uniform(spacing_x_min + 0.1, 1.0)
        
        spacing_y_min = np.random.uniform(0.3, 0.6)
        spacing_y_max = np.random.uniform(spacing_y_min + 0.2, 1.4)
        
        leaf_pitch_min = np.random.uniform(-120.0, -60.0)
        leaf_pitch_max = np.random.uniform(60.0, 120.0)
        
        flower_bud_min = np.random.uniform(0.0, 0.2)
        flower_bud_max = np.random.uniform(flower_bud_min + 0.4, 1.0)
        
        chlorophyll_min = np.random.uniform(1.0, 20.0)
        chlorophyll_max = np.random.uniform(chlorophyll_min + 10.0, 60.0)
        
        carotenoid_min = np.random.uniform(5.0, 10.0)
        carotenoid_max = np.random.uniform(carotenoid_min + 2.0, 20.0)
        
        genotype = {
            "plant_count": {"min": plant_count_min, "max": plant_count_max},
            "plant_spacing_x": {"min": spacing_x_min, "max": spacing_x_max},
            "plant_spacing_y": {"min": spacing_y_min, "max": spacing_y_max},
            "leaf_pitch": {"min": leaf_pitch_min, "max": leaf_pitch_max},
            "flower_bud_break_probability": {"min": flower_bud_min, "max": flower_bud_max},
            "chlorophyll_content": {"min": chlorophyll_min, "max": chlorophyll_max},
            "carotenoid_content": {"min": carotenoid_min, "max": carotenoid_max}
        }
        genotypes.append(genotype)
    
    return genotypes


def generate_scene(genotype_idx, genotype, scene_idx, dap, dataset_dir, helios_path):
    """Generate a single scene for a given genotype, scene index, and DAP."""
    
    # Skip only when all required outputs for this scene already exist.
    output_stem = f"genotype_{genotype_idx}_dap_{dap}_scene_{scene_idx}"
    if is_scene_complete(dataset_dir, output_stem):
        raise FileExistsError(f"Scene already complete: {output_stem}")

    params_name = f"{output_stem}.json"
    
    # Use scene-specific random seed
    scene_seed = genotype_idx * 10000 + dap * 100 + scene_idx
    np.random.seed(scene_seed)
    
    # Randomize camera height
    camera_height = np.random.uniform(1.0, 10.0)
    
    # Randomize plant locations using genotype distributions
    num_plants = np.random.randint(genotype["plant_count"]["min"], genotype["plant_count"]["max"] + 1)
    
    # Determine grid layout
    num_rows = np.random.randint(1, 5)
    num_cols = max(1, (num_plants + num_rows - 1) // num_rows)
    
    plants = []
    plant_idx = 0
    for row in range(num_rows):
        for col in range(num_cols):
            if plant_idx >= num_plants:
                break
            
            spacing_x = np.random.uniform(genotype["plant_spacing_x"]["min"], genotype["plant_spacing_x"]["max"])
            spacing_y = np.random.uniform(genotype["plant_spacing_y"]["min"], genotype["plant_spacing_y"]["max"])
            
            x = col * spacing_x - (num_cols - 1) * spacing_x / 2
            y = row * spacing_y - (num_rows - 1) * spacing_y / 2
            plants.append({
                "bed": 1,
                "row": 1,
                "x": float(x),
                "y": float(y),
                "z": 0.0,
                "xml": ""
            })
            plant_idx += 1
    
    # Compute ground size
    if plants:
        xs = [plant['x'] for plant in plants]
        ys = [plant['y'] for plant in plants]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        margin = np.random.uniform(0.5, 2.0)
        size_x = max_x - min_x + margin
        size_y = max_y - min_y + margin
    else:
        size_x = 2.5
        size_y = 5.0
    
    # Calculate resolution and FOV
    area = 1280 * 720
    res_x = int(np.round(np.sqrt(area * size_x / size_y)))
    res_y = int(np.round(size_y / size_x * res_x))
    res_x = int(np.round(res_y * size_x / size_y))
    HFOV_deg, VFOV_deg = calculate_required_fov(camera_height, size_x, size_y, res_x, res_y)
    
    # Build scene parameters
    scene_params = {
        "seed": int(np.random.randint(0, 10000)),
        "field": {
            "year": 2025,
            "location": "drone_ortho",
            "plant_type": "cowpea",
            "plant_age": dap,
            "plot_shape": {
                "plot_height": 0.2,
                "plot_width": float(size_x),
                "plot_length": float(size_y),
                "plot_heading": 0,
                "soil_color": [0.61, 0.58, 0.55],
                "use_obj_ground": True,
                "obj_file_path": "../../../obj/dirt_rocks.obj",
                "specular_exponent": float(np.random.uniform(2.0, 4.0)),
                "size_x": float(size_x),
                "size_y": float(size_y)
            },
            "mode": "manual",
            "plants": plants,
            "num_beds": 1,
            "num_rows": 1
        },
        "sun_position": {
            "elevation_degrees": float(np.random.uniform(0, 90)),
            "azimuth_degrees": float(np.random.uniform(0, 360)),
            "shadow": True
        },
        "plantarchitecture": {
            "phytomer_parameters": {
                "leaf_pitch": float(np.random.uniform(genotype["leaf_pitch"]["min"], genotype["leaf_pitch"]["max"]))
            },
            "flower_bud_break_probability": float(np.random.uniform(genotype["flower_bud_break_probability"]["min"], 
                                                                     genotype["flower_bud_break_probability"]["max"]))
        },
        "cameraproperties": {
            "camera_height": float(camera_height),
            "focal_plane_distance_difference": 0.5,
            "lens_diameter": 0.0028,
            "HFOV": float(HFOV_deg),
            "camera_resolution_x": res_x,
            "camera_resolution_y": res_y,
            "camera_positioning": {
                "distance_from_center": 0.01,
                "center_plants": False,
                "azimuth_angle": 0,
                "lookat_offset_x": 0.0,
                "lookat_offset_y": 0.0,
                "lookat_offset_z": 0.0
            }
        },
        "radiationmodel": {
            "bandlabels": ["red", "green", "blue"],
            "cameralabel": "camera",
            "soil_surface_spectral_data": {
                "reflectivity": f"soil_reflectivity_{np.random.randint(0, 4):04d}"
            },
            "camera_spectral_data": {
                "camera_type": "Basler_acA2500-20gc"
            }
        },
        "leafoptics": {
            "number_layers": float(np.random.uniform(1.2, 2.0)),
            "chlorophyll_content": float(np.random.uniform(genotype["chlorophyll_content"]["min"], 
                                                          genotype["chlorophyll_content"]["max"])),
            "carotenoid_content": float(np.random.uniform(genotype["carotenoid_content"]["min"], 
                                                         genotype["carotenoid_content"]["max"])),
            "anthocyan_content": float(np.random.uniform(0.0, 2.0)),
            "brown_pigments": float(np.random.uniform(0.0, 0.5)),
            "water_mass": float(np.random.uniform(0.005, 0.025)),
            "dry_mass": float(np.random.uniform(0.001, 0.01)),
            "protein": 0.0,
            "carbon_constituents": 0.0,
            "specular_exponent": float(np.random.uniform(1.0, 5.0))
        }
    }
    
    # Generate params file
    params_file = os.path.join(dataset_dir, params_name)
    with open(params_file, 'w') as f:
        json.dump(scene_params, f, indent=2)
    
    # Run HELIOS
    command = ["./main", "-f", params_file, "--xml", "-o", dataset_dir, "-n", params_name.split(".")[0]]
    result = subprocess.run(command, cwd=f"./{helios_path}/", capture_output=True, text=True)
    
    if result.returncode != 0:
        raise RuntimeError(f"HELIOS execution failed: {result.stderr}")


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Drone Dataset Batch Generation")
    parser.add_argument("--start", type=int, help="Start index (inclusive, for linear mode)")
    parser.add_argument("--end", type=int, help="End index (exclusive, for linear mode)")
    parser.add_argument("--job-id", type=int, help="Job ID for round-robin distribution (0-indexed)")
    parser.add_argument("--num-jobs", type=int, help="Total number of jobs for round-robin distribution")
    parser.add_argument("--mode", type=str, required=True, choices=["drone_ds", "virtual_genotype"],
                       help="Generation mode: drone_ds or virtual_genotype")
    
    # Drone DS specific arguments
    parser.add_argument("--dap", type=str, default="10,30,50,70,90",
                       help="DAP values (comma-separated, for drone_ds mode)")
    parser.add_argument("--ortho-path", type=str,
                       default=str(PROJECT_ROOT / "data/raw/2025_Davis/real_data/2025-06-06/Drone/2025-06-06-RGB.tif"),
                       help="Path to orthophoto TIFF")
    parser.add_argument("--geojson-path", type=str,
                       default=str(PROJECT_ROOT / "data/raw/2025_Davis/Plot-Boundary-WGS84.geojson"),
                       help="Path to plot boundary GeoJSON")
    parser.add_argument("--dem-path", type=str, default=None,
                       help="Path to DEM TIFF (optional)")
    parser.add_argument("--params-template", type=str,
                       default=str(SYNTH_DATA_PATH / "params.json"),
                       help="Path to params template JSON")
    
    # Virtual genotype specific arguments
    parser.add_argument("--num-genotypes", type=int, default=10,
                       help="Number of genotypes (virtual_genotype mode)")
    parser.add_argument("--num-scenes", type=int, default=10,
                       help="Number of scenes per genotype per DAP (virtual_genotype mode)")
    parser.add_argument("--dap-start", type=int, default=10,
                       help="Starting DAP value (virtual_genotype mode)")
    parser.add_argument("--dap-end", type=int, default=120,
                       help="Ending DAP value (virtual_genotype mode)")
    parser.add_argument("--dap-step", type=int, default=10,
                       help="DAP step size (virtual_genotype mode)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for genotype generation")
    
    # Common arguments
    parser.add_argument("--dataset-dir", type=str, required=True,
                       help="Output directory for generated dataset")
    parser.add_argument("--helios-path", type=str, default="build_release",
                       help="Path to HELIOS build directory")
    parser.add_argument("--helios-timeout", type=int, default=1800,
                       help="Timeout in seconds per HELIOS run (drone_ds mode)")
    parser.add_argument("--helios-debug", action="store_true",
                       help="Enable HELIOS per-scene debug logging")
    parser.add_argument("--helios-log-dir", type=str, default=None,
                       help="Directory for HELIOS debug logs (used with --helios-debug)")
    parser.add_argument("--count-only", action="store_true",
                       help="Only count total tasks and exit (don't generate)")
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.job_id is not None or args.num_jobs is not None:
        # Round-robin mode
        if args.job_id is None or args.num_jobs is None:
            parser.error("Both --job-id and --num-jobs must be specified for round-robin mode")
        if args.job_id < 0 or args.job_id >= args.num_jobs:
            parser.error(f"job-id must be between 0 and {args.num_jobs-1}")
        distribution_mode = "round-robin"
    else:
        # Linear mode
        if args.start is None or args.end is None:
            parser.error("Both --start and --end must be specified for linear mode")
        distribution_mode = "linear"
    
    # Change to the simulator source directory (vendored `simulator/`, or the
    # internal Digital-Crops checkout when `simulator/` has no build)
    os.chdir(SYNTH_DATA_PATH)
    
    print(f"\n{'='*80}")
    print(f"Drone Dataset Batch Generation")
    print(f"Mode: {args.mode}")
    print(f"Distribution: {distribution_mode}")
    if distribution_mode == "round-robin":
        print(f"Job ID: {args.job_id} of {args.num_jobs}")
    else:
        print(f"Start Index: {args.start}")
        print(f"End Index: {args.end}")
    print(f"Dataset Directory: {args.dataset_dir}")
    print(f"{'='*80}\n")
    
    if args.mode == "drone_ds":
        # Parse DAP values
        dap_values = [int(d.strip()) for d in args.dap.split(",")]
        
        # Count total tasks
        if args.count_only:
            count_drone_ds_tasks(args.ortho_path, args.geojson_path, dap_values)
            return
        
        # Load params template
        with open(args.params_template, 'r') as f:
            params_template = json.load(f)
        
        # Generate dataset
        generate_drone_ds(
            args.start if args.start else 0,
            args.end if args.end else 0,
            dap_values,
            args.ortho_path, args.geojson_path, args.dem_path,
            args.dataset_dir, params_template, args.helios_path,
            job_id=args.job_id, num_jobs=args.num_jobs,
            helios_timeout=args.helios_timeout,
            helios_debug=args.helios_debug,
            helios_log_dir=args.helios_log_dir,
        )
    
    elif args.mode == "virtual_genotype":
        # Count total tasks
        dap_values = list(range(args.dap_start, args.dap_end + 1, args.dap_step))
        num_daps = len(dap_values)
        
        if args.count_only:
            count_virtual_genotype_tasks(args.num_genotypes, args.num_scenes, num_daps)
            return
        
        # Generate dataset
        generate_virtual_genotypes(
            args.start, args.end,
            args.num_genotypes, args.num_scenes,
            args.dap_start, args.dap_end, args.dap_step,
            args.dataset_dir, args.helios_path, args.seed
        )


if __name__ == "__main__":
    main()
