#!/usr/bin/env python3
"""
vLLM Batch Inference Script for SLURM
=======================================
Runs vLLM inference on a subset of images using asynchronous requests
to maximize throughput via continuous batching.

Features:
- Dynamic Concurrency: Throttles requests based on real-time KV cache usage (80% target).
- Parity: Reuses prompt generation logic from prompt_generation.py.
- Hardware Optimized: Handles Qwen3/Gemma3 reasoning and thinking budgets.

Standard SLURM Workflow:
    ./slurm_scripts/vllm_generate_slurm_jobs.sh --submit
"""

import os
import sys
import json
import base64
import time
import asyncio
import aiohttp
from aiohttp import TCPConnector
import re
import random
import copy
import argparse
import shutil
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
from datetime import datetime, timedelta, timezone, date
import re
from PIL import Image
import httpx  # For synchronous metric polling if needed, or stick to aiohttp


# Import shared logic from prompt_generation
try:
    from prompt_generation import (
        DroneOrthoDataset, extract_image_metadata, 
        generate_messages_for_method, METHODS,
        load_ground_truth, build_structured_schema_from_fewshot_examples, 
        parse_json_response, PROJECT_ROOT, FEWSHOT_DAP_VALUES,
        normalize_model_folder, setup_output_directory, prepare_dataset_images
    )
except ImportError:
    # If not in path, add current dir
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from prompt_generation import (
        DroneOrthoDataset, extract_image_metadata, 
        generate_messages_for_method, METHODS,
        load_ground_truth, build_structured_schema_from_fewshot_examples, 
        parse_json_response, PROJECT_ROOT, FEWSHOT_DAP_VALUES,
        normalize_model_folder, setup_output_directory, prepare_dataset_images
    )

# =============================================================================
# GLOBAL STATE (Namespaced but shared in spirit)
# =============================================================================
DATA_DIR = None
STRUCTURED_SCHEMA = None
JSON_TEMPLATE = "{}"

# =============================================================================
# DYNAMIC CONCURRENCY & SERVER MONITORING
# =============================================================================

class KVFlowController:
    """
    Monitors vLLM metrics and controls request throughput to maintain 
    target KV cache usage (e.g., 80%).
    """
    def __init__(self, vllm_url: str, target_usage: float = 0.9, max_concurrency: int = 512):
        self.vllm_url = vllm_url.rstrip('/')
        if '/v1' in self.vllm_url: self.vllm_url = self.vllm_url.split('/v1')[0]
        self.metrics_url = f"{self.vllm_url}/metrics"
        self.target_usage = target_usage
        self.max_concurrency = max_concurrency
        self.current_usage = 0.0
        self._condition = asyncio.Condition()
        self._active_requests = 0
        self._poller_started = False

    async def _poll_loop(self, session: aiohttp.ClientSession):
        """Single background task to poll metrics and notify all waiters."""
        print(f"✓ Central Poller started (Interval: 3.0s, Target: {self.target_usage*100}%)")
        while True:
            try:
                async with session.get(self.metrics_url, timeout=5) as resp:
                    if resp.status == 200:
                        text = await resp.text()
                        match = re.search(r'vllm:gpu_cache_usage_percentage\{[^}]*\}\s+([0-9.]+)', text)
                        if match:
                            new_usage = float(match.group(1))
                            self.current_usage = new_usage
                            # Notify all waiters if we are under target
                            if self.current_usage < self.target_usage:
                                async with self._condition:
                                    self._condition.notify_all()
            except Exception as e:
                # Silently catch metrics errors to prevent poller death
                pass
            await asyncio.sleep(3.0) # Fixed 3s interval to eliminate log spam

    async def wait_for_slot(self, session: aiohttp.ClientSession):
        """
        Aggressive, strictly cache-governed scheduling. 
        Wakes up instantly when the background poller signals room.
        """
        # Ensure the single background poller is running
        if not self._poller_started:
            async with self._condition:
                if not self._poller_started:
                    asyncio.create_task(self._poll_loop(session))
                    self._poller_started = True

        while True:
            # 1. Immediate pre-heating: If cache is very low (<50%), allow bypass to fill queue
            if self.current_usage < 0.5:
                async with self._condition:
                    if self._active_requests < self.max_concurrency:
                        self._active_requests += 1
                        return

            # 2. Standard cache governance
            async with self._condition:
                if self._active_requests < self.max_concurrency and self.current_usage < self.target_usage:
                    self._active_requests += 1
                    return
                
                # 3. Wait for poller or a request completion to signal room
                try:
                    await asyncio.wait_for(self._condition.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    pass

    async def release_slot(self):
        """Called when a request finishes to notify other waiting tasks."""
        async with self._condition:
            self._active_requests = max(0, self._active_requests - 1)
            self._condition.notify_all()

async def wait_for_server(url: str, timeout_mins: int = 20):
    """Wait for vLLM server to respond to /v1/models."""
    print(f"Waiting for vLLM server at {url}...")
    start_time = time.time()
    base_url = url.rstrip('/')
    if not base_url.endswith('/v1'): base_url = f"{base_url}/v1"
    models_url = f"{base_url}/models"
    
    async with aiohttp.ClientSession() as session:
        while time.time() - start_time < (timeout_mins * 60):
            try:
                async with session.get(models_url, timeout=5) as resp:
                    if resp.status == 200:
                        print(f"✓ vLLM server is up! (Took {time.time() - start_time:.1f}s)")
                        return True
            except Exception:
                pass
            await asyncio.sleep(5)
    
    print(f"ERROR: vLLM server failed to start within {timeout_mins} minutes.")
    return False

# =============================================================================
# ASYNC vLLM API CLIENT
# =============================================================================

async def encode_image_to_base64_async(path):
    def read_file(p):
        with open(p, 'rb') as f:
            return f.read()
    data = await asyncio.to_thread(read_file, path)
    return base64.b64encode(data).decode('utf-8')

async def call_vllm_vision_async(session, url, model, raw_messages, args=None):
    """
    Converts raw messages (with image_path) into OpenAI-compatible format with base64 images.
    Then sends to vLLM with request-level retries for timeouts.
    Returns: (content, messages_sent, status, error_message)
    """
    msgs = []
    for raw_msg in raw_messages:
        role = raw_msg["role"]
        if role == "assistant":
            msgs.append({"role": role, "content": raw_msg["content"]})
        else:
            content = [{"type": "text", "text": raw_msg["content"]}]
            if "image_path" in raw_msg:
                b64 = await encode_image_to_base64_async(raw_msg["image_path"])
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
                })
            msgs.append({"role": role, "content": content})

    payload = {
        "model": model,
        "messages": msgs,
        "temperature": 0.0,
        "max_tokens": getattr(args, "max_tokens", 8192)
    }

    model_lower = model.lower()
    if "qwen3" in model_lower or "qwen3.5" in model_lower or "qwen3_5" in model_lower:
        disable_thinking = getattr(args, "disable_thinking", False)
        if disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            system_msg = {"role": "system", "content": "You are an expert plant phenotyping assistant. Return the final JSON answer directly."}
            msgs.insert(0, system_msg)
        else:
            budget_val = getattr(args, "thinking_budget", 3000)
            payload["chat_template_kwargs"] = {"enable_thinking": True}
            payload["thinking_token_budget"] = budget_val
            system_msg = {"role": "system", "content": f"You are an expert plant phenotyping assistant. [REASONING BUDGET: {budget_val} tokens] Think concisely."}
            msgs.insert(0, system_msg)

    # Use robust URL formatting
    base_url = url.rstrip('/')
    if '/v1' in base_url: base_url = base_url.split('/v1')[0]
    api_url = f"{base_url}/v1/chat/completions"

    # Multi-attempt retry loop for transient Timeouts
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            # Increase and refine timeout settings
            req_timeout = getattr(args, "request_timeout", 7200)
            timeout = aiohttp.ClientTimeout(
                total=req_timeout, 
                connect=120,    # 2 mins to connect
                sock_read=3600, # 60 mins for generation response (Increased for long vision-reasoning)
                sock_connect=120
            )

            async with session.post(api_url, json=payload, timeout=timeout) as resp:
                if resp.status != 200:
                    error_body = await resp.text()
                    return None, msgs, "http_error", f"Status {resp.status}: {error_body}"
                
                r_json = await resp.json()
                if 'error' in r_json:
                    return None, msgs, "api_internal_error", str(r_json['error'])
                if 'choices' not in r_json or len(r_json['choices']) == 0:
                    return None, msgs, "empty_choices", "No choices returned"
                
                content = r_json['choices'][0]['message']['content']
                
                # Check for empty response and retry if necessary
                if not content or content.strip() == "":
                    if attempt < max_attempts:
                        wait_time = 5 * attempt
                        print(f"⚠ Empty response on attempt {attempt}/{max_attempts} for vLLM request. Retrying in {wait_time}s...")
                        await asyncio.sleep(wait_time)
                        continue
                    else:
                        return None, msgs, "empty_response_text", f"Empty response after {max_attempts} attempts"
                
                return content, msgs, "success", None

        except (asyncio.TimeoutError, aiohttp.ClientError) as e:
            if attempt < max_attempts:
                wait_time = 5 * attempt
                err_type = type(e).__name__
                print(f"⚠ {err_type} on attempt {attempt}/{max_attempts} for vLLM request. Retrying in {wait_time}s...")
                await asyncio.sleep(wait_time)
            else:
                return None, msgs, f"exception_{type(e).__name__}", f"Failed after {max_attempts} attempts: {str(e)}"
        except Exception as e:
            if attempt < max_attempts:
                wait_time = 5 * attempt
                print(f"⚠ Unexpected Exception {type(e).__name__} on attempt {attempt}/{max_attempts}. Retrying in {wait_time}s...")
                await asyncio.sleep(wait_time)
            else:
                return None, msgs, f"exception_{type(e).__name__}", str(e)

# =============================================================================
# UNIFIED ASYNC INFERENCE
# =============================================================================

async def unified_inference_method_async(session, args, image_path, method_num, plot_idx, baseline_dataset, coco_annotations_dir):
    """
    Async implementation of the unified inference method, 
    reusing prompt generation from ollama_batch_inference.
    """
    # 1. Extract metadata using shared logic
    metadata = extract_image_metadata(image_path, baseline_dataset, plot_idx)
    
    # 2. Override FEWSHOT_DAP_VALUES in the generator module if custom values are specified
    import prompt_generation as _pg
    fewshot_dap = getattr(args, 'fewshot_dap', None) or _pg.FEWSHOT_DAP_VALUES
    original_dap_values = _pg.FEWSHOT_DAP_VALUES
    _pg.FEWSHOT_DAP_VALUES = fewshot_dap
    n_examples = len(fewshot_dap)

    # 3. Generate messages for the specific method (Logical Parity Core)
    use_baseline = (args.dataset_type == "real_ortho" and plot_idx is not None)
    try:
        raw_messages, base_prompt = await asyncio.to_thread(
            generate_messages_for_method,
            method_num=method_num,
            image_path=image_path,
            metadata=metadata,
            json_template=JSON_TEMPLATE,
            n_examples=n_examples,
            use_baseline_gt=use_baseline,
            plot_idx=plot_idx,
            baseline_dataset=baseline_dataset,
            coco_annotations_dir=coco_annotations_dir,
            dataset_dir=DATA_DIR,
            fewshot_dir=args.fewshot_dir if args.fewshot_dir else None,
            planting_date_str=args.planting_date,
            ablation_no_image=args.ablation_no_image
        )
        # Fix: deepcopy raw_messages before encoding to avoid side-effects on markdown log
        raw_msgs_copy = copy.deepcopy(raw_messages)
    finally:
        _pg.FEWSHOT_DAP_VALUES = original_dap_values

    # 4. Call vLLM API Async (msgs are base64-encoded OpenAI format — only used for API)
    resp, _, status, err_msg = await call_vllm_vision_async(
        session, args.vllm_url, args.model, raw_messages, args
    )
    
    # Return raw_messages (pre-encoding) so markdown shows clean text + has_image flag
    return base_prompt, resp, time.time(), raw_msgs_copy, status, err_msg

def check_previous_status(md_file: Path) -> str:
    """
    Parses the status of a previous run from the markdown log file.
    Includes fallback for legacy logs without metadata.
    """
    if not md_file.exists():
        return "not_found"
    
    try:
        content = md_file.read_text()
        
        # 1. Primary: Extract from status metadata
        match = re.search(r"\*\*Status\*\*:\s*([a-zA-Z0-9_]+)", content)
        if match:
            return match.group(1)
            
        # 2. Fallback: Legacy logic for None/Empty responses
        parts = content.split("## Raw Response")
        if len(parts) > 1:
            raw_resp = parts[-1].strip()
            # In legacy logs, 'None' or empty white-space after header meant failure
            if not raw_resp or raw_resp == "None":
                return "legacy_none_response"
        
        return "legacy_has_response"
    except Exception:
        return "read_error"

async def process_task(flow_controller, session, image_path, plot_idx, method_info, args, output_dir, baseline_dataset, coco_annotations_dir, pre_encoded_images=None):
    """Handles an individual inference task with state-aware skip logic."""
    method_num, method_name, config = method_info
    md_file = output_dir / f"{image_path.stem}_{method_name}.md"
    json_file = output_dir / f"{image_path.stem}_{method_name}.json"
    
    # 1. Check if valid JSON exists
    is_success = False
    if not args.overwrite and json_file.exists():
        try:
            content = json_file.read_text()
            if content.strip() and json.loads(content):
                is_success = True
        except:
            pass
            
    if is_success:
        return {"image": image_path.name, "method": method_name, "skipped": True, "status": "json_exists"}
    
    # 2. Determine if we should retry based on existing files and status
    should_run = False
    skip_reason = "first_time"
    
    # Retry categories
    NEEDS_RETRY_NONE = {
        "http_error", "api_internal_error", "empty_choices", 
        "empty_response_text", "timeout", "legacy_none_response",
        "exception_TimeoutError", "exception_ClientError"
    }
    NEEDS_RETRY_JSON = {
        "response_invalid_json", "legacy_has_response"
    }

    if args.overwrite:
        should_run = True
        skip_reason = "overwrite_enabled"
    elif not md_file.exists():
        # No MD and (either no JSON or invalid JSON found above)
        should_run = True
        skip_reason = "new_task"
    else:
        # MD exists. Check status.
        prev_status = check_previous_status(md_file)
        
        # Case A: Response was None/Failure
        if prev_status in NEEDS_RETRY_NONE or prev_status.startswith("exception_"):
            if args.retry_none_response:
                should_run = True
                skip_reason = f"retry_none_response ({prev_status})"
            else:
                return {"image": image_path.name, "method": method_name, "skipped": True, "status": f"skipped_{prev_status}"}
        
        # Case B: Response was present but JSON was broken (or MD exists but no valid JSON)
        elif prev_status in NEEDS_RETRY_JSON or prev_status == "success":
            # 'success' but we are here means JSON_FILE is missing or invalid
            if args.retry_broken_json:
                should_run = True
                skip_reason = f"retry_broken_json ({prev_status})"
            else:
                status_label = "invalid_json_skip" if json_file.exists() else "missing_json_skip"
                return {"image": image_path.name, "method": method_name, "skipped": True, "status": status_label}
        
        else:
            # Unknown state
            should_run = True
            skip_reason = f"unknown_prev_status ({prev_status})"

    if not should_run:
        return {"image": image_path.name, "method": method_name, "skipped": True, "status": "unknown_skip"}


    # Copy input image and save ground truth (once per image, not per method)
    img_output_path = output_dir / image_path.name
    if not img_output_path.exists():
        try:
            await asyncio.to_thread(shutil.copy2, str(image_path), str(img_output_path))
        except Exception as e:
            print(f"  ⚠ Warning: Could not copy image: {e}")

    gt_file = output_dir / f"{image_path.stem}_ground_truth.json"
    if not gt_file.exists():
        gt = await asyncio.to_thread(load_ground_truth, image_path)
        if gt:
            await asyncio.to_thread(gt_file.write_text, json.dumps(gt, indent=2))

    await flow_controller.wait_for_slot(session)
    try:
        start_time = time.time()
        # Pass pre-encoded image if available to bypass Base64 overhead during inference
        prompt, response, _, raw_msgs, call_status, err_msg = await unified_inference_method_async(session, args, image_path, method_num, plot_idx, baseline_dataset, coco_annotations_dir)
        time_taken = time.time() - start_time
    finally:
        flow_controller.release_slot()
        
        parsed_data = None
        task_status = call_status
        
        if response:
            try:
                parsed_data = parse_json_response(response)
                if parsed_data:
                    await asyncio.to_thread(json_file.write_text, json.dumps(parsed_data, indent=2))
                    task_status = "success"
                else:
                    task_status = "response_invalid_json"
            except:
                task_status = "response_invalid_json"
        elif task_status == "success":
            # Call returned success but response string was empty
            task_status = "empty_response_text"

        # Build API identifier
        api_backend = f"vLLM ({args.vllm_url})"
        
        # Save markdown
        def write_md():
            with open(md_file, 'w') as f:
                f.write(f"# {method_name}\n\n")
                f.write(f"**Image**: {image_path.name}\n\n")
                f.write(f"**Config**: {config}\n\n")
                f.write(f"**Inference Time**: {time_taken:.2f}s\n\n")
                f.write(f"**Success**: {parsed_data is not None}\n\n")
                f.write(f"**Status**: {task_status}\n\n")
                if err_msg:
                    f.write(f"**Error**: {err_msg}\n\n")
                f.write(f"**API**: {api_backend}\n\n")
                f.write(f"## Messages Sent to API ({len(raw_msgs)} total)\n\n")
                for idx, msg in enumerate(raw_msgs, 1):
                    f.write(f"### Message {idx} ({msg['role'].capitalize()})\n\n")
                    f.write(f"**Has Image**: {'Yes' if 'image_path' in msg else 'No'}\n\n")
                    f.write(f"{msg['content']}\n\n")
                f.write(f"## Raw Response\n\n{response}\n\n")
        await asyncio.to_thread(write_md)
        
        return {
            "image": image_path.name, 
            "method": method_name, 
            "success": parsed_data is not None, 
            "time": time_taken,
            "status": task_status,
            "retry_reason": skip_reason
        }

async def run_vllm_batch(args):
    global DATA_DIR, STRUCTURED_SCHEMA, JSON_TEMPLATE
    DATA_DIR = Path(args.dataset_dir)
    
    # 1. Setup paths and directories using shared helper
    output_dir = setup_output_directory(args.model, DATA_DIR, args.dataset_type, args.output_dir)

    # 2. Build schema from few-shot examples only (never from params.json)
    fewshot_dap = args.fewshot_dap if args.fewshot_dap else FEWSHOT_DAP_VALUES
    schema_source_dir = Path(args.fewshot_dir) if args.fewshot_dir else DATA_DIR
    STRUCTURED_SCHEMA, JSON_TEMPLATE = build_structured_schema_from_fewshot_examples(
        n_examples=len(fewshot_dap),
        dap_values=fewshot_dap,
        dataset_dir=schema_source_dir
    )
    if JSON_TEMPLATE and JSON_TEMPLATE != "{}":
        print(f"✓ Built JSON template from few-shot examples in: {schema_source_dir}")
    else:
        print(f"⚠ Could not build schema from few-shot examples in: {schema_source_dir}. Using empty template.")

    # 3. Prepare images (Synchronized with shared helper)
    imgs, baseline_dataset, coco_annotations_dir = prepare_dataset_images(
        args=args,
        dataset_dir=DATA_DIR,
        output_dir=output_dir,
        dataset_type=args.dataset_type
    )

    # Define methods using shared METHODS config
    method_configs = []
    for m_num, m_config in METHODS.items():
        method_configs.append((m_num, m_config["name"], m_config))
    
    if args.method: 
        method_configs = [m for m in method_configs if m[0] in args.method]

    # 4. Initialize Dynamic Flow Control
    flow_controller = KVFlowController(
        vllm_url=args.vllm_url,
        target_usage=0.7,  # Target 70% KV cache usage
        max_concurrency=args.concurrency
    )

    # 5. Wait for server (Parallel flow: Image prep happened above, now we wait)
    server_ready = await wait_for_server(args.vllm_url)
    if not server_ready:
        print("Aborting due to vLLM server timeout.")
        return

    # Batch execution with Dynamic Flow Control
    # Unlock aiohttp's default connection limit (100) to match client concurrency
    connector = aiohttp.TCPConnector(limit=args.concurrency)
    timeout = aiohttp.ClientTimeout(total=args.request_timeout) # Configurable request timeout
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        tasks = []
        for p, idx in imgs:
            for m in method_configs: 
                tasks.append(process_task(flow_controller, session, p, idx, m, args, output_dir, baseline_dataset, coco_annotations_dir))
        
        if not tasks:
            print("No images found to process.")
            return

        print(f"Starting dynamic batch for {len(imgs)} images, {len(tasks)} total tasks...")
        results = await asyncio.gather(*tasks)
    
    success_count = sum(1 for r in results if r.get('success'))
    skipped_count = sum(1 for r in results if r.get('skipped', False))
    failed_count = sum(1 for r in results if not r.get('success') and not r.get('skipped', False))
    
    # Detailed breakdown by status (only for processed tasks)
    from collections import Counter
    status_counts = Counter(r.get('status', 'unknown') for r in results if not r.get('skipped', False))
    
    print(f"\n{'='*80}")
    print(f"Batch Complete Summary")
    print(f"{'='*80}")
    print(f"Total Tasks: {len(results)}")
    print(f"  ✓ Successful:     {success_count}")
    print(f"  ⊘ Skipped:        {skipped_count}")
    print(f"  ✗ Failed:         {failed_count}")
    
    if status_counts:
        print(f"\nStatus Breakdown (processed tasks):")
        # Sort so 'success' is first, then by count descending
        sorted_statuses = sorted(status_counts.items(), key=lambda x: (x[0] != 'success', -x[1]))
        for status, count in sorted_statuses:
            print(f"  {status:25}: {count}")
    
    print(f"{'='*80}\n")

def main():
    p = argparse.ArgumentParser(description="vLLM Batch Inference with Parity")
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--vllm-url", type=str, default="http://localhost:8000")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--dataset-type", type=str, default="synthetic_plot", choices=["synthetic_plot", "synthetic_random", "real_ortho", "real_cropped"])
    p.add_argument("--dataset-dir", type=str, required=True)
    p.add_argument("--fewshot-dir", type=str, help="Directory to load few-shot examples from (Standardized Synthetic context)")
    p.add_argument("--output-dir", type=str)
    p.add_argument("--method", type=int, nargs="+")
    p.add_argument("--dap", type=int, nargs="+", default=[10, 30, 50, 70, 90])
    p.add_argument(
        "--fewshot-dap", type=int, nargs="+", default=None,
        metavar="DAP",
        help=(
            "DAP values for few-shot examples. "
            "Default (3-shot): 10 50 90. "
            "Extended (4-shot): 10 30 50 90. "
            "Example: --fewshot-dap 10 30 50 90"
        )
    )
    p.add_argument("--retry-none-response", action="store_true", default=True)
    p.add_argument("--retry-broken-json", action="store_true", default=False)
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing results")
    p.add_argument("--ablation-no-image", action="store_true")
    p.add_argument("--baseline-ortho", type=str)
    p.add_argument("--test-ortho-paths", type=str, nargs="+")
    p.add_argument("--geojson", type=str)
    p.add_argument("--planting-date", type=str, default="2025-05-27")
    p.add_argument("--max-tokens", type=int, default=8192, help="Max tokens for generation")
    p.add_argument("--thinking-budget", type=int, default=3000, help="Per-request thinking_token_budget for reasoning models")
    p.add_argument("--disable-thinking", action="store_true", help="Disable reasoning/thinking mode for supported models")
    p.add_argument("--request-timeout", type=int, default=7200, help="Per-request HTTP timeout in seconds")
    args = p.parse_args()
    asyncio.run(run_vllm_batch(args))

if __name__ == "__main__": 
    main()
"""
# 서버 실행
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-VL-8B-Instruct-FP8 --port 8000 --trust-remote-code --limit-mm-per-prompt '{"image": 6}' --max-model-len 32768 --gpu-memory-utilization 0.95 --enforce-eager

# 추론
python scripts/vllm_batch_inference.py --start 0 --end 1 --model Qwen/Qwen3-VL-8B-Instruct-FP8 --vllm-url http://localhost:8000/v1 --dataset-dir "/path/to/data" --output-dir "results" --method 5 --concurrency 2 --fewshot-dap 10 30 50 90
"""
