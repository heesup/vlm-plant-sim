#!/usr/bin/env python3
"""
Minimal Parameter Sweep Batch Generator for Helios
Generates synthetic images by sweeping specified parameters.
Supports both linear (start/end) and round-robin (job-id/num-jobs) task distribution.
"""

import argparse
import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
import itertools

import numpy as np


# Default paths
# The simulator sources live in the vendored `simulator/` directory; the internal
# `Digital-Crops` checkout is only used as a fallback when `simulator/` has no
# compiled Helios binary.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIMULATOR_DIR = PROJECT_ROOT / "simulator"
LEGACY_SIMULATOR_DIR = PROJECT_ROOT / "Digital-Crops" / "projects" / "syntheticdata_generation"


def _select_simulator_dir() -> Path:
    """Prefer the vendored `simulator/` tree, fall back to the internal checkout."""
    if (SIMULATOR_DIR / "build_release" / "main").is_file():
        return SIMULATOR_DIR
    if LEGACY_SIMULATOR_DIR.is_dir():
        return LEGACY_SIMULATOR_DIR
    return SIMULATOR_DIR


BASE_DIR = _select_simulator_dir()
EXECUTABLE = BASE_DIR / "build_release" / "main"
PARAMS_CONFIG = BASE_DIR / "params.json"

# Available parameters to sweep (name, JSON path as list)
SWEEP_PARAMETERS = {
    "DAP": ["metadata", "dap"],
    "Sun_Elevation": ["environment", "sun", "elevation_degrees"],
    "Sun_Azimuth": ["environment", "sun", "azimuth_degrees"],
    "Leaf_Layers": ["plant_properties", "leaf_optics", "number_layers"],
    "Chlorophyll": ["plant_properties", "leaf_optics", "chlorophyll_content"],
    "Leaf_Pitch": ["plant_properties", "architecture", "phytomer_parameters", "leaf_pitch"],
}


def get_nested(data: Dict, path: List[str]) -> Any:
    """Retrieve nested value from dict using list of keys."""
    for key in path:
        data = data[key]
    return data


def set_nested(data: Dict, path: List[str], value: Any) -> None:
    """Set nested value in dict using list of keys."""
    for key in path[:-1]:
        data = data[key]
    data[path[-1]] = value


def get_range(dist_obj: Any) -> Optional[Tuple[float, float]]:
    """Extract min/max range from a distribution object."""
    if "distribution" not in dist_obj:
        return None
    
    d = dist_obj["distribution"]
    if d["type"] == "uniform":
        return d["params"]["min"], d["params"]["max"]
    elif d["type"] == "constant":
        v = d["params"]["value"]
        return v, v
    return None


def replace_with_medians(obj: Any) -> Any:
    """Recursively replace all distributions with their median values."""
    if isinstance(obj, dict):
        if "distribution" in obj:
            d = obj["distribution"]
            if d["type"] == "uniform":
                return (d["params"]["min"] + d["params"]["max"]) / 2
            elif d["type"] == "constant":
                return d["params"]["value"]
            elif d["type"] == "categorical":
                return d["params"]["categories"][0]
            return None
        return {k: replace_with_medians(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [replace_with_medians(v) for v in obj]
    return obj


def generate_sweep_image(
    base_config: Dict,
    median_config: Dict,
    param_name: str,
    param_path: List[str],
    value: float,
    output_dir: Path,
    output_name: str,
    radiation: bool = True,
    max_retries: int = 0,
) -> Optional[Path]:
    """
    Generate a single Helios image with a specific parameter value.
    Returns path to generated image if successful, None otherwise.
    """
    # Create config for this value
    current_config = copy.deepcopy(median_config)
    set_nested(current_config, param_path, float(value))
    current_config["seed"] = 42
    
    return render_from_config(
        current_config=current_config,
        output_dir=output_dir,
        output_name=output_name,
        radiation=radiation,
        max_retries=max_retries,
    )


def render_from_config(
    current_config: Dict,
    output_dir: Path,
    output_name: str,
    radiation: bool,
    max_retries: int,
) -> Optional[Path]:
    """Render one image and retry if the expected output file is missing."""
    # Write temp config
    config_path = output_dir / f"{output_name}.json"
    with open(config_path, 'w') as f:
        json.dump(current_config, f, indent=2)

    # Build command
    cmd = [
        str(EXECUTABLE),
        "-f", str(config_path.resolve()),
        "-o", str(output_dir.resolve()),
        "-n", output_name,
        "-i", "1",
        "--radiation", "true" if radiation else "false",
    ]

    img_path = output_dir / f"{output_name}_0000.jpeg"
    attempts = max_retries + 1
    for attempt in range(1, attempts + 1):
        try:
            subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=str(EXECUTABLE.parent),
                timeout=300,
                check=False,
            )
        except subprocess.TimeoutExpired:
            print(f"  ERROR: Helios timeout (attempt {attempt}/{attempts})")
        except Exception as e:
            print(f"  ERROR: Failed to run Helios (attempt {attempt}/{attempts}): {e}")

        if img_path.exists():
            return img_path

        if attempt < attempts:
            print(f"  WARNING: Output missing, retrying ({attempt}/{max_retries})")

    print(f"  WARNING: Expected image not found at {img_path}")
    return None


def load_failed_task_ids(path: Path, total_tasks: int) -> List[int]:
    """Load task IDs to rerun from a plain-text file (one ID per line)."""
    if not path.exists():
        print(f"ERROR: Failed tasks file not found: {path}")
        sys.exit(1)

    ids = set()
    with open(path, 'r') as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith('#'):
                continue

            # Accept formats like: 635, 000635, task_000635
            match = re.fullmatch(r"(?:task_)?0*([0-9]+)", line)
            if not match:
                print(f"WARNING: Skipping invalid task ID line: {line}")
                continue

            task_id = int(match.group(1))
            if 0 <= task_id < total_tasks:
                ids.add(task_id)
            else:
                print(f"WARNING: Task ID out of range (0-{total_tasks - 1}): {task_id}")

    return sorted(ids)


def sweep_parameter(
    base_config: Dict,
    median_config: Dict,
    param_name: str,
    param_path: List[str],
    num_samples: int,
    output_dir: Path,
    radiation: bool = True,
) -> List[Tuple[float, Path]]:
    """
    Sweep a single parameter across num_samples values.
    Returns list of (value, image_path) tuples.
    """
    dist_obj = get_nested(base_config, param_path)
    value_range = get_range(dist_obj)
    
    if value_range is None:
        print(f"  Skipping {param_name} (no range found)")
        return []
    
    low, high = value_range
    if low == high:
        values = [low] * num_samples
    else:
        values = np.linspace(low, high, num_samples)
    
    results = []
    for i, val in enumerate(values):
        output_name = f"{param_name}_{i}"
        print(f"  Rendering {param_name}: value {float(val):.4f} ({i+1}/{num_samples})")
        
        img_path = generate_sweep_image(
            base_config,
            median_config,
            param_name,
            param_path,
            val,
            output_dir,
            output_name,
            radiation=radiation,
        )
        
        if img_path:
            results.append((float(val), img_path))
    
    return results


def count_total_tasks(parameters: List[str], num_samples: int, sweep_mode: str = "sequential") -> int:
    """Calculate total number of tasks.
    
    Sequential: len(parameters) * num_samples (each parameter swept independently)
    Factorial: num_samples ^ len(parameters) (all parameter combinations)
    """
    if sweep_mode == "factorial":
        return num_samples ** len(parameters)
    else:  # sequential
        return len(parameters) * num_samples


def generate_factorial_task_list(
    param_names: List[str], 
    num_samples: int,
    base_config: Dict,
) -> List[Tuple[int, Dict[str, float]]]:
    """Generate factorial task list: all combinations of parameter values.
    
    Returns list of (task_idx, param_value_dict) tuples where each dict maps
    param_name to sampled value for that task.
    """
    import itertools
    
    # For each parameter, get its sample values
    param_value_lists = {}
    for param_name in param_names:
        param_path = SWEEP_PARAMETERS[param_name]
        dist_obj = get_nested(base_config, param_path)
        value_range = get_range(dist_obj)
        
        if value_range is None:
            print(f"ERROR: Cannot get range for {param_name}")
            return []
        
        low, high = value_range
        if low == high:
            values = [low] * num_samples
        else:
            values = np.linspace(low, high, num_samples)
        param_value_lists[param_name] = [float(v) for v in values]
    
    # Generate all combinations
    tasks = []
    for task_idx, combo in enumerate(itertools.product(*[param_value_lists[p] for p in param_names])):
        param_dict = {param_names[i]: combo[i] for i in range(len(param_names))}
        tasks.append((task_idx, param_dict))
    
    return tasks


def main():
    parser = argparse.ArgumentParser(
        description="Minimal parameter sweep batch generator for Helios images"
    )
    parser.add_argument(
        "--start",
        type=int,
        help="Start parameter index (for linear mode)",
    )
    parser.add_argument(
        "--end",
        type=int,
        help="End parameter index (for linear mode)",
    )
    parser.add_argument(
        "--job-id",
        type=int,
        help="Job ID (for round-robin mode)",
    )
    parser.add_argument(
        "--num-jobs",
        type=int,
        help="Total number of jobs (for round-robin mode)",
    )
    parser.add_argument(
        "--parameters",
        type=str,
        default="DAP,Sun_Elevation,Sun_Azimuth,Chlorophyll,Leaf_Pitch",
        help="Comma-separated parameter names to sweep",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=5,
        help="Number of sample values per parameter",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for generated images",
    )
    parser.add_argument(
        "--params-config",
        type=Path,
        default=PARAMS_CONFIG,
        help="Path to params.json config file",
    )
    parser.add_argument(
        "--sweep-mode",
        type=str,
        choices=["sequential", "factorial"],
        default="sequential",
        help="Sequential: sweep each parameter independently (5 params × 5 samples = 25 tasks). \
              Factorial: sweep all parameter combinations (5^5 = 3125 tasks for 5 params × 5 samples)",
    )
    radiation_group = parser.add_mutually_exclusive_group()
    radiation_group.add_argument(
        "--radiation",
        dest="radiation",
        action="store_true",
        help="Enable radiation rendering",
    )
    radiation_group.add_argument(
        "--no-radiation",
        dest="radiation",
        action="store_false",
        help="Disable radiation rendering",
    )
    parser.set_defaults(radiation=True)
    parser.add_argument(
        "--count-only",
        action="store_true",
        help="Only count total tasks and exit",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=0,
        help="How many times to retry a task if output image is missing (default: 0)",
    )
    parser.add_argument(
        "--retry-failed-from",
        type=Path,
        help="Path to text file listing task IDs to rerun (one task ID per line)",
    )
    parser.add_argument(
        "--failed-tasks-file",
        type=Path,
        help="Path to write failed task IDs for rerun",
    )
    parser.add_argument(
        "--strict-fail",
        action="store_true",
        help="Exit with non-zero status if any task fails",
    )
    
    args = parser.parse_args()

    if args.max_retries < 0:
        print("ERROR: --max-retries must be >= 0")
        sys.exit(1)
    
    # Validate executable
    if not EXECUTABLE.exists():
        print(f"ERROR: Helios executable not found at {EXECUTABLE}")
        sys.exit(1)
    
    # Validate config
    if not args.params_config.exists():
        print(f"ERROR: Config file not found at {args.params_config}")
        sys.exit(1)
    
    # Load config
    with open(args.params_config, 'r') as f:
        base_config = json.load(f)
    
    median_config = replace_with_medians(base_config)
    
    # Parse parameters
    param_names = [p.strip() for p in args.parameters.split(",")]
    invalid_params = [p for p in param_names if p not in SWEEP_PARAMETERS]
    if invalid_params:
        print(f"ERROR: Invalid parameters: {invalid_params}")
        print(f"Available: {', '.join(SWEEP_PARAMETERS.keys())}")
        sys.exit(1)
    
    # Calculate total tasks
    total_tasks = count_total_tasks(param_names, args.num_samples, sweep_mode=args.sweep_mode)
    
    # Determine distribution mode (only needed if not counting)
    distribution_mode = "unknown"
    start_idx = 0
    end_idx = 0
    
    if not args.count_only:
        if args.job_id is not None or args.num_jobs is not None:
            if args.job_id is None or args.num_jobs is None:
                print("ERROR: Both --job-id and --num-jobs must be specified")
                sys.exit(1)
            if args.job_id < 0 or args.job_id >= args.num_jobs:
                print(f"ERROR: job-id must be between 0 and {args.num_jobs - 1}")
                sys.exit(1)
            distribution_mode = "round-robin"
            start_idx = args.job_id
            end_idx = args.job_id + 1
        else:
            if args.start is None or args.end is None:
                print("ERROR: Both --start and --end must be specified for linear mode")
                sys.exit(1)
            distribution_mode = "linear"
            start_idx = args.start
            end_idx = args.end
    
    print(f"\n{'='*80}")
    print(f"Parameter Sweep Batch Generator")
    print(f"{'='*80}")
    print(f"Sweep mode: {args.sweep_mode}")
    print(f"Parameters: {', '.join(param_names)}")
    print(f"Samples per parameter: {args.num_samples}")
    print(f"Total tasks: {total_tasks}")
    print(f"Distribution: {distribution_mode}")
    if distribution_mode == "round-robin":
        print(f"Job ID: {args.job_id} of {args.num_jobs}")
        print(f"Processing every {args.num_jobs}th parameter")
    else:
        print(f"Task range: {start_idx} to {end_idx}")
    print(f"Output directory: {args.output_dir}")
    print(f"Radiation enabled: {args.radiation}")
    print(f"{'='*80}\n")
    
    if args.count_only:
        print(f"Total tasks: {total_tasks}")
        return
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate task list based on sweep mode
    if args.sweep_mode == "factorial":
        # Factorial mode: all parameter combinations
        all_tasks_tuples = generate_factorial_task_list(param_names, args.num_samples, base_config)
    else:
        # Sequential mode: each parameter swept independently
        all_tasks_tuples = []
        for param_idx, param_name in enumerate(param_names):
            for sample_idx in range(args.num_samples):
                task_idx = param_idx * args.num_samples + sample_idx
                param_dict = {param_name: None}  # Will set value during processing
                all_tasks_tuples.append((task_idx, param_dict, param_name, sample_idx))
    
    # Filter tasks based on distribution mode
    if args.sweep_mode == "factorial":
        # For factorial, tasks are (task_idx, param_value_dict)
        if distribution_mode == "linear":
            tasks_to_process = [
                (task_idx, param_dict)
                for task_idx, param_dict in all_tasks_tuples
                if start_idx <= task_idx < end_idx
            ]
        else:  # round-robin
            tasks_to_process = [
                (task_idx, param_dict)
                for task_idx, param_dict in all_tasks_tuples
                if task_idx % args.num_jobs == args.job_id
            ]
    else:
        # For sequential, tasks are (task_idx, param_dict, param_name, sample_idx)
        if distribution_mode == "linear":
            tasks_to_process = [
                (task_idx, param_dict, param_name, sample_idx)
                for task_idx, param_dict, param_name, sample_idx in all_tasks_tuples
                if start_idx <= task_idx < end_idx
            ]
        else:  # round-robin
            tasks_to_process = [
                (task_idx, param_dict, param_name, sample_idx)
                for task_idx, param_dict, param_name, sample_idx in all_tasks_tuples
                if (task_idx // args.num_samples) % args.num_jobs == args.job_id
            ]
    
    print(f"Processing {len(tasks_to_process)} tasks\n")

    if args.retry_failed_from:
        retry_task_ids = set(load_failed_task_ids(args.retry_failed_from, total_tasks))
        if args.sweep_mode == "factorial":
            tasks_to_process = [
                (task_idx, param_dict)
                for task_idx, param_dict in tasks_to_process
                if task_idx in retry_task_ids
            ]
        else:
            tasks_to_process = [
                (task_idx, param_dict, param_name, sample_idx)
                for task_idx, param_dict, param_name, sample_idx in tasks_to_process
                if task_idx in retry_task_ids
            ]
        print(f"Retry mode enabled: loaded {len(retry_task_ids)} task IDs from {args.retry_failed_from}")
        print(f"Processing {len(tasks_to_process)} retry tasks\n")

    failed_task_ids: List[int] = []
    
    # Process tasks
    if args.sweep_mode == "factorial":
        for task_idx, param_dict in tasks_to_process:
            param_values_str = ", ".join([f"{k}={v:.3f}" for k, v in param_dict.items()])
            print(f"Task {task_idx}: {param_values_str}")
            
            # Create config with all parameter values from this task
            current_config = copy.deepcopy(median_config)
            for param_name, value in param_dict.items():
                param_path = SWEEP_PARAMETERS[param_name]
                set_nested(current_config, param_path, float(value))
            current_config["seed"] = 42
            
            # Generate output name from all parameters
            output_name = f"task_{task_idx:06d}_" + "_".join([f"{k}{v:.2f}".replace(".", "p") for k, v in param_dict.items()])
            
            img_path = render_from_config(
                current_config=current_config,
                output_dir=args.output_dir,
                output_name=output_name,
                radiation=args.radiation,
                max_retries=args.max_retries,
            )
            if img_path:
                print(f"  ✓ Generated: {img_path.name}\n")
            else:
                print(f"  ✗ Failed to generate after retries\n")
                failed_task_ids.append(task_idx)
    else:
        # Sequential mode
        for task_idx, param_dict_dummy, param_name, sample_idx in tasks_to_process:
            print(f"Task {task_idx}: Sweeping {param_name} (sample {sample_idx + 1}/{args.num_samples})")
            
            param_path = SWEEP_PARAMETERS[param_name]
            dist_obj = get_nested(base_config, param_path)
            value_range = get_range(dist_obj)
            
            if value_range is None:
                print(f"  Skipping (no range found)\n")
                continue
            
            low, high = value_range
            if low == high:
                values = [low] * args.num_samples
            else:
                values = np.linspace(low, high, args.num_samples)
            
            val = values[sample_idx]
            output_name = f"{param_name}_{sample_idx}"
            
            print(f"  Value: {float(val):.4f}")
            img_path = generate_sweep_image(
                base_config,
                median_config,
                param_name,
                param_path,
                val,
                args.output_dir,
                output_name,
                radiation=args.radiation,
                max_retries=args.max_retries,
            )
            
            if img_path:
                print(f"  ✓ Generated: {img_path.name}\n")
            else:
                print(f"  ✗ Failed to generate image\n")
                failed_task_ids.append(task_idx)

    if args.failed_tasks_file:
        args.failed_tasks_file.parent.mkdir(parents=True, exist_ok=True)
        with open(args.failed_tasks_file, 'w') as f:
            f.write("# Failed task IDs (one per line)\n")
            for task_id in failed_task_ids:
                f.write(f"{task_id}\n")
        print(f"Failed task list written to: {args.failed_tasks_file}")

    if failed_task_ids:
        print(f"Failed tasks: {len(failed_task_ids)}")
        print("Task IDs:", ", ".join(str(t) for t in failed_task_ids))
        if args.strict_fail:
            print("Exiting non-zero because --strict-fail was set")
            sys.exit(2)
    
    print(f"{'='*80}")
    print(f"Batch generation complete")
    print(f"Output directory: {args.output_dir}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
