#!/usr/bin/env python3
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
from typing import Dict, List, Tuple, Optional, Any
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

# Try importing pvlib, but fail gracefully if not available
try:
    import pvlib
    HAS_PVLIB = True
except ImportError:
    HAS_PVLIB = False

# Import everything from prompt_generation to avoid redefining globals/classes
from prompt_generation import *

def call_ollama_vision(
    image_path: Path,
    prompt: str,
    model: str = "qwen3-vl:8b",
    stream: bool = False,
    few_shot_images: Optional[List[Tuple[Path, Dict]]] = None,
    few_shot_jsons: Optional[List[Tuple[Path, Dict]]] = None,
    format_schema: Optional[str] = None,
    grounding_prompt: Optional[str] = None,
    ablation_no_image: bool = False
) -> Tuple[str, list]:
    """Call Ollama vision model API with multi-turn messages."""
    
    # 1. Construct messages using centralized utility
    raw_messages = construct_inference_messages(
        image_path=image_path,
        prompt=prompt,
        few_shot_images=few_shot_images,
        few_shot_jsons=few_shot_jsons,
        grounding_prompt=grounding_prompt,
        ablation_no_image=ablation_no_image
    )
    
    # 2. Encode images for Ollama format
    messages = []
    for msg in raw_messages:
        ollama_msg = {
            "role": msg["role"],
            "content": msg["content"]
        }
        if "image_path" in msg:
            ollama_msg["images"] = [encode_image_to_base64(msg["image_path"])]
        messages.append(ollama_msg)
    
    # Get context length
    try:
        context_length = int(os.environ.get("OLLAMA_CONTEXT_LENGTH", 32768))
    except ValueError:
        context_length = 32768

    payload = {
        "model": model,
        "messages": messages,
        "stream": stream,
        "options": {
            "num_ctx": context_length,
        }
    }
    
    if format_schema is not None:
        payload["format"] = format_schema
        payload["options"]["temperature"] = 0
    
    # Use OLLAMA_HOST env variable if set, otherwise default to localhost:11434
    ollama_host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
    
    # Clean up the host and construct the API URL to avoid "http://http://" issues
    if ollama_host.startswith(("http://", "https://")):
        api_url = f"{ollama_host.rstrip('/')}/api/chat"
    else:
        api_url = f"http://{ollama_host}/api/chat"
    
    try:
        response = requests.post(api_url, json=payload, timeout=2400)
        response.raise_for_status()
        
        result = response.json()
        if 'message' in result and 'content' in result['message']:
            return result['message']['content'], messages
        return '', messages
            
    except requests.exceptions.RequestException as e:
        print(f"Error calling Ollama API: {e}")
        return None, []

def unified_inference_method(
    image_path: Path,
    method_num: int,
    model: str,
    n_examples: int = 3,
    use_baseline_gt: bool = False,
    plot_idx: int = None,
    baseline_dataset: 'DroneOrthoDataset' = None,
    coco_annotations_dir: Path = None,
    dataset_dir: Path = None,
    planting_date_str: str = "2025-05-27",
    ablation_no_image: bool = False
) -> Tuple[str, Optional[Dict], float, str, list]:
    # 2. Override FEWSHOT_DAP_VALUES if custom dap values specified
    import prompt_generation as _pg
    fewshot_dap = getattr(args, 'fewshot_dap', None) or _pg.FEWSHOT_DAP_VALUES
    original_dap_values = _pg.FEWSHOT_DAP_VALUES
    _pg.FEWSHOT_DAP_VALUES = fewshot_dap
    n_examples = len(fewshot_dap)

    # 3. Generate messages for the specific method (Logical Parity Core)
    messages, base_prompt = generate_messages_for_method(
        method_num=method_num,
        image_path=image_path,
        metadata=metadata,
        json_template=JSON_TEMPLATE,
        n_examples=n_examples,
        use_baseline_gt=use_baseline_gt,
        plot_idx=plot_idx,
        baseline_dataset=baseline_dataset,
        coco_annotations_dir=coco_annotations_dir,
        dataset_dir=dataset_dir,
        fewshot_dir=Path(args.fewshot_dir) if getattr(args, 'fewshot_dir', None) else None,
        planting_date_str=planting_date_str,
        ablation_no_image=ablation_no_image
    )

    start_time = time.time()
    
    # 3. Call Ollama with the generated messages
    config = METHODS.get(method_num)
    format_schema = STRUCTURED_SCHEMA if USE_STRUCTURED_OUTPUTS and config["add_json_schema"] else None
    
    response, final_messages = call_ollama_vision_with_messages(
        messages=messages,
        model=model,
        format_schema=format_schema
    )
    
    inference_time = time.time() - start_time
    
    if response is None:
        return base_prompt, None, inference_time, "API call failed", final_messages
    
    if response:
        parsed_json = parse_json_response(response)
        return base_prompt, parsed_json, inference_time, response, final_messages
    
    return base_prompt, None, inference_time, "Empty response", final_messages

def call_ollama_vision_with_messages(
    messages: List[Dict[str, Any]],
    model: str = "qwen3-vl:8b",
    stream: bool = False,
    format_schema: Optional[str] = None
) -> Tuple[str, list]:
    """Lower-level caller that takes a list of messages and encodes images for Ollama."""
    ollama_messages = []
    for msg in messages:
        m = {"role": msg["role"], "content": msg["content"]}
        if "image_path" in msg:
            m["images"] = [encode_image_to_base64(msg["image_path"])]
        ollama_messages.append(m)

    # Get context length
    try:
        context_length = int(os.environ.get("OLLAMA_CONTEXT_LENGTH", 32768))
    except ValueError:
        context_length = 32768

    payload = {
        "model": model,
        "messages": ollama_messages,
        "stream": stream,
        "options": {"num_ctx": context_length}
    }
    
    if format_schema is not None:
        payload["format"] = format_schema
        payload["options"]["temperature"] = 0
    
    ollama_host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
    if ollama_host.startswith(("http://", "https://")):
        api_url = f"{ollama_host.rstrip('/')}/api/chat"
    else:
        api_url = f"http://{ollama_host}/api/chat"
    
    try:
        response = requests.post(api_url, json=payload, timeout=2400)
        response.raise_for_status()
        result = response.json()
        if 'message' in result and 'content' in result['message']:
            return result['message']['content'], ollama_messages
        return '', ollama_messages
    except Exception as e:
        print(f"Error calling Ollama API: {e}")
        return None, []

def run_batch_inference(
    start_index: int,
    end_index: int,
    model: str,
    output_dir_arg: Optional[str],
    data_dir_path: Path,
    methods: List[int] = None,
    dap_values: List[int] = None,
    retry_failed: bool = False,
    dataset_type: str = "synthetic",
    baseline_ortho_path: str = None,
    test_ortho_paths: List[str] = None,
    geojson_path: str = None,
    planting_date: str = "2025-05-27",
    ablation_no_image: bool = False,
    args: Any = None
):
    """Run batch inference on a subset of items using Ollama."""
    global STRUCTURED_SCHEMA, JSON_TEMPLATE, DATA_DIR
    
    # 1. Setup paths and directories
    DATA_DIR = data_dir_path
    output_dir = setup_output_directory(model, DATA_DIR, dataset_type, output_dir_arg)
    
    # 2. Build schema from few-shot examples only (never from params.json)
    fewshot_dap = getattr(args, 'fewshot_dap', None) or FEWSHOT_DAP_VALUES
    schema_source_dir = Path(args.fewshot_dir) if getattr(args, 'fewshot_dir', None) else DATA_DIR
    STRUCTURED_SCHEMA, JSON_TEMPLATE = build_structured_schema_from_fewshot_examples(
        n_examples=len(fewshot_dap),
        dap_values=fewshot_dap,
        dataset_dir=schema_source_dir
    )
    if JSON_TEMPLATE and JSON_TEMPLATE != "{}":
        print(f"✓ Built JSON template from few-shot examples in: {schema_source_dir}")
    else:
        print(f"⚠ Could not build schema from few-shot examples in: {schema_source_dir}. Using empty template.")

    # 3. Prepare images using shared helper
    images_to_process, baseline_dataset, coco_annotations_dir = prepare_dataset_images(
        args=args, 
        dataset_dir=DATA_DIR, 
        output_dir=output_dir, 
        dataset_type=dataset_type
    )

    num_images = len(images_to_process)
    print(f"\n{'='*80}")
    print(f"OLLAMA BATCH INFERENCE: {num_images} images")
    print(f"Model: {model} | Output: {output_dir}")
    print(f"{'='*80}\n")

    # 4. Method configuration
    method_configs = [(m_num, m_config["name"], m_config) 
                     for m_num, m_config in METHODS.items() 
                     if not methods or m_num in methods]
    
    # 5. Core execution loop
    total_start = time.time()
    results_summary = []
    
    for img_idx, (image_path, plot_idx) in enumerate(images_to_process):
        print(f"[{img_idx+1}/{num_images}] Processing: {image_path.name}...", end=" ", flush=True)
        
        # Save GT for reference
        gt = load_ground_truth(image_path)
        if gt:
            with open(output_dir / f"{image_path.stem}_ground_truth.json", 'w') as f:
                json.dump(gt, f, indent=2)

        for method_num, method_name, config in method_configs:
            md_file = output_dir / f"{image_path.stem}_{method_name}.md"
            if md_file.exists() and not retry_failed:
                continue

            try:
                use_baseline_gt = (dataset_type == "real_ortho" and plot_idx is not None and config.get("add_grounding_info"))
                
                base_prompt, result, time_taken, raw, messages = unified_inference_method(
                    image_path, method_num, model, 
                    use_baseline_gt=use_baseline_gt,
                    plot_idx=plot_idx,
                    baseline_dataset=baseline_dataset,
                    coco_annotations_dir=coco_annotations_dir,
                    dataset_dir=DATA_DIR,
                    planting_date_str=planting_date,
                    ablation_no_image=ablation_no_image
                )
                
                # Save markdown log
                with open(md_file, 'w') as f:
                    f.write(f"# {method_name}\n\n**Image**: {image_path.name}\n\n**Time**: {time_taken:.2f}s\n\n")
                    f.write(f"## Raw Response\n\n{raw}\n")
                
                if result:
                    with open(output_dir / f"{image_path.stem}_{method_name}.json", 'w') as f:
                        json.dump(result, f, indent=2)
                
                results_summary.append({"image": image_path.name, "method": method_name, "success": result is not None, "time": time_taken})
            except Exception as e:
                print(f"Error: {e}")
                results_summary.append({"image": image_path.name, "method": method_name, "success": False, "error": str(e)})

        print("✓")

    # 6. Final summary
    summary = {
        "model": model,
        "total_time": time.time() - total_start,
        "results": results_summary
    }
    summary_file = output_dir / f"batch_summary_{start_index}_{end_index}.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nBatch complete. Summary saved to {summary_file}")

def main():
    global USE_STRUCTURED_OUTPUTS
    parser = argparse.ArgumentParser(description="Lean Ollama Batch Inference")
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--model", type=str, default="qwen3-vl:8b")
    parser.add_argument("--dataset-type", type=str, default="synthetic", choices=["synthetic", "real_ortho", "real_cropped"])
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--baseline-ortho", type=str)
    parser.add_argument("--test-ortho-paths", type=str, nargs="+")
    parser.add_argument("--geojson", type=str)
    parser.add_argument("--planting-date", type=str, default="2025-05-27")
    parser.add_argument("--method", type=int, nargs="+", default=None)
    parser.add_argument("--dap", type=int, nargs="+", default=[10, 30, 50, 70, 90])
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--json-mode", action="store_true")
    parser.add_argument("--ablation-no-image", action="store_true")
    parser.add_argument(
        "--fewshot-dap", type=int, nargs="+", default=None,
        metavar="DAP",
        help="DAP values for few-shot examples (e.g. 10 50 90)"
    )
    parser.add_argument(
        "--fewshot-dir", type=str, default=None,
        help="Directory to load few-shot examples from"
    )
    
    args = parser.parse_args()
    USE_STRUCTURED_OUTPUTS = args.json_mode
    
    run_batch_inference(
        start_index=args.start,
        end_index=args.end,
        model=args.model,
        output_dir_arg=args.output_dir,
        data_dir_path=Path(args.dataset_dir),
        methods=args.method,
        dap_values=args.dap,
        retry_failed=args.retry_failed,
        dataset_type=args.dataset_type,
        baseline_ortho_path=args.baseline_ortho,
        test_ortho_paths=args.test_ortho_paths,
        geojson_path=args.geojson,
        planting_date=args.planting_date,
        ablation_no_image=args.ablation_no_image,
        args=args
    )

if __name__ == "__main__":
    main()
