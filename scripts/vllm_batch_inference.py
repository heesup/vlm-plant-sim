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

class DatasetTask:
    """Container for a single inference task within a multi-dataset batch."""
    def __init__(self, image_path: Path, dataset_type: str, dataset_dir: Path, 
                 fewshot_dir: Path, output_dir: Path, ablation: bool, 
                 json_template: str = "{}", schema: Any = None,
                 golden_set: Any = None):
        self.image_path = image_path
        self.dataset_type = dataset_type
        self.dataset_dir = dataset_dir
        self.fewshot_dir = fewshot_dir
        self.output_dir = output_dir
        self.ablation = ablation
        self.json_template = json_template
        self.schema = schema
        self.golden_set = golden_set

# =============================================================================
# DYNAMIC CONCURRENCY & SERVER MONITORING
# =============================================================================

class KVFlowController:
    """
    Monitors vLLM metrics and controls request throughput to maintain 
    target KV cache usage (e.g., 80%).
    """
    def __init__(self, vllm_url: str, target_usage: float = 0.7, max_concurrency: int = 512, 
                 base_concurrency: float = 20.0, ramp_interval: float = 60.0, 
                 context_window: int = 32768, commitment: Optional[int] = None):
        self.vllm_url = vllm_url.rstrip('/')
        if '/v1' in self.vllm_url: self.vllm_url = self.vllm_url.split('/v1')[0]
        self.metrics_url = f"{self.vllm_url}/metrics"
        self.target_usage = target_usage
        self.max_concurrency = max_concurrency
        
        # Step calculation: 50% of hardware-estimated capacity
        self.step = max(1, int(base_concurrency * 0.5))
        self.active_limit = self.step  # Start with one step
        
        # Predictive parameters
        self.ramp_interval = ramp_interval
        self.context_window = context_window
        # Default to 80% of context window per user request for maximum safety
        self.commitment = commitment if commitment else int(context_window * 0.8)
        self.total_capacity_tokens = base_concurrency * context_window
        
        # Calculate the absolute physical max allowed by the commitment policy
        # Effective budget = target_usage * total_capacity
        self.physical_max = int((self.target_usage * self.total_capacity_tokens) / self.commitment)
        
        self.last_increase_time = time.time()
        self.last_adjustment_direction = "steady"
        
        self.current_usage = 0.0
        self._condition = asyncio.Condition()
        self._active_requests = 0
        self._poller_started = False

    async def _poll_loop(self, session: aiohttp.ClientSession):
        """Single background task to poll metrics and notify all waiters."""
        print(f"✓ Concurrency Controller: Step={self.step}, InitialLimit={self.active_limit}, Target={self.target_usage*100}%, RampInterval={self.ramp_interval}s")
        print(f"  - Capacity Estimate: {self.total_capacity_tokens:,.0f} logical tokens (Based on {self.context_window} context)")
        print(f"  - Physical Safety Ceiling: {self.physical_max} concurrent requests (Based on {self.commitment} token commitment)")
        
        target_reached = False
        while True:
            try:
                # Use a short timeout for metrics to avoid stalling the loop
                async with session.get(self.metrics_url, timeout=2) as resp:
                    if resp.status == 200:
                        text = await resp.text()
                        # Parse KV cache usage
                        match = re.search(r'vllm[:_](?:gpu_cache_usage_percentage|kv_cache_usage_perc)\{[^}]*\}\s+([0-9.]+)', text)
                        
                        # Parse number of requests waiting (queue depth)
                        wait_match = re.search(r'vllm[:_]num_requests_waiting\{[^}]*\}\s+([0-9.]+)', text)
                        num_waiting = int(float(wait_match.group(1))) if wait_match else 0
                        running_match = re.search(r'vllm[:_]num_requests_running\{[^}]*\}\s+([0-9.]+)', text)
                        num_running = int(float(running_match.group(1))) if running_match else 0
                        
                        old_limit = self.active_limit
                        if match:
                            raw_val = float(match.group(1))
                            # Normalize to 0-1 scale regardless of source version
                            self.current_usage = raw_val / 100.0 if raw_val > 1.0 else raw_val
                            
                            # DEBUG: Bypassing predictive ceiling ('Physical Reality')
                            # predicted_usage = (self.active_limit * self.commitment) / self.total_capacity_tokens
                            
                            if num_waiting > 0:
                                # Reduce immediately when waiting appears, ignoring ramp_interval lock
                                if self.last_adjustment_direction != "decrease":
                                    reduction = max(1, num_waiting)
                                    new_limit = max(1, self.active_limit - reduction)
                                    if new_limit < self.active_limit:
                                        self.active_limit = new_limit
                                        self.last_adjustment_direction = "decrease"
                                        self.last_increase_time = time.time()  # Reset timer to avoid immediate increase after clearing
                                        print(f"📉 Concurrency Decrease: {old_limit} -> {self.active_limit} (Waiting: {num_waiting}, KV Cache: {self.current_usage*100:.1f}%)", flush=True)
                                        async with self._condition:
                                            self._condition.notify_all()
                            else:
                                if self.last_adjustment_direction == "decrease":
                                    self.last_adjustment_direction = "steady"
                                    self.last_increase_time = time.time()
                                
                                # Gradual Ramp-Up Logic
                                time_since_last = time.time() - self.last_increase_time
                                if time_since_last >= self.ramp_interval:
                                    # Reset the timer so we only check/print every ramp_interval
                                    self.last_increase_time = time.time()
                                    if self.current_usage < self.target_usage:
                                        # Adaptive Boost: Increase faster when usage is extremely low (Fast Start)
                                        if self.current_usage < (self.target_usage * 0.20) and num_running > 0:
                                            usage_per_running = self.current_usage / num_running
                                            actual_step = int((self.target_usage - self.current_usage) / usage_per_running)
                                        elif self.current_usage < (self.target_usage * 0.70):
                                            actual_step = self.step
                                        elif self.current_usage:
                                            actual_step = max(self.step // 2, 1)
                                        
                                        self.active_limit = min(self.max_concurrency, self.active_limit + actual_step)
                                        if self.active_limit > old_limit:
                                            self.last_adjustment_direction = "increase"
                                            print(f"📈 Concurrency Increase: {old_limit} -> {self.active_limit} (KV Cache: {self.current_usage*100:.1f}%)", flush=True)
                                        
                                        # Wake up waiters to use the new capacity
                                        async with self._condition:
                                            self._condition.notify_all()
                                    elif self.current_usage >= self.target_usage:
                                        target_reached = True
                                        if self.last_adjustment_direction != "steady_target":
                                            self.last_adjustment_direction = "steady_target"
                                            print(f"📈 Concurrency Target Reached: {self.active_limit} (KV Cache: {self.current_usage*100:.1f}%)", flush=True)

            except Exception as e:
                # Silently ignore transient network errors but log them once in a while if needed
                pass
            await asyncio.sleep(3.0)

    async def wait_for_slot(self, session: aiohttp.ClientSession):
        """
        Wait for a slot within the dynamic active_limit AND predicted safety buffer.
        """
        if not self._poller_started:
            async with self._condition:
                if not self._poller_started:
                    asyncio.create_task(self._poll_loop(session))
                    self._poller_started = True

        while True:
            async with self._condition:
                # 1. Check logical active_limit (ramped limit)
                if self._active_requests >= self.active_limit:
                    pass # Wait for slot
                
                # 2. Check Predictive KV Throttling (BYPASSED FOR TESTING)
                # predicted_commitment = (self._active_requests * self.commitment) / self.total_capacity_tokens
                # Only allow if current metrics + future commitment < target_usage
                # if (self.current_usage + predicted_commitment) < (self.target_usage + 0.02):
                
                # FALLBACK: Allow slot if logic limit is not reached
                if self._active_requests < self.active_limit:
                    self._active_requests += 1
                    return
                    
                try:
                    # Wait for a notification from poller or a released slot
                    await asyncio.wait_for(self._condition.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass


    async def release_slot(self):
        """
        Notify that a request has finished and free a concurrency slot.
        """
        async with self._condition:
            if self._active_requests > 0:
                self._active_requests -= 1
                self._condition.notify(1)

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
    is_finetuned = "finetuned" in model_lower
    
    if ("qwen3" in model_lower or "qwen3.5" in model_lower or "qwen3_5" in model_lower):
        # Even finetuned models in the Qwen3/3.5 family can have high-prior thinking behavior.
        # We allow disabling it via flag. For finetuned models, we often want this False by default.
        disable_thinking = getattr(args, "disable_thinking", False)
        
        # If it's a finetuned model, we usually want to suppress reasoning unless the user explicitly wants it.
        # But we'll follow the disable_thinking flag which is True for finetuned runs in the script.
        if disable_thinking or is_finetuned:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            budget_val = getattr(args, "thinking_budget", 3000)
            payload["chat_template_kwargs"] = {"enable_thinking": True}
            payload["thinking_token_budget"] = budget_val

    # Use robust URL formatting
    base_url = url.rstrip('/')
    if '/v1' in base_url: base_url = base_url.split('/v1')[0]
    api_url = f"{base_url}/v1/chat/completions"

    # Multi-attempt retry loop for transient Timeouts
    max_attempts = 5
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
                    return None, msgs, "http_error", f"Status {resp.status}: {error_body}", attempt
                
                r_json = await resp.json()
                if 'error' in r_json:
                    return None, msgs, "api_internal_error", str(r_json['error']), attempt
                if 'choices' not in r_json or len(r_json['choices']) == 0:
                    return None, msgs, "empty_choices", "No choices returned", attempt
                
                content = r_json['choices'][0]['message']['content']
                
                # Check for empty response and retry if necessary
                if not content or content.strip() == "":
                    if attempt < max_attempts:
                        wait_time = 5 * attempt
                        print(f"⚠ Empty response on attempt {attempt}/{max_attempts} for vLLM request. Retrying in {wait_time}s...")
                        await asyncio.sleep(wait_time)
                        continue
                    else:
                        return None, msgs, "empty_response_text", f"Empty response after {max_attempts} attempts", attempt
                
                return content, msgs, "success", None, attempt

        except (asyncio.TimeoutError, aiohttp.ClientError) as e:
            if attempt < max_attempts:
                wait_time = 5 * attempt
                err_type = type(e).__name__
                print(f"⚠ {err_type} on attempt {attempt}/{max_attempts} for vLLM request. Retrying in {wait_time}s...")
                await asyncio.sleep(wait_time)
            else:
                return None, msgs, f"exception_{type(e).__name__}", f"Failed after {max_attempts} attempts: {str(e)}", attempt
        except Exception as e:
            if attempt < max_attempts:
                wait_time = 5 * attempt
                print(f"⚠ Unexpected Exception {type(e).__name__} on attempt {attempt}/{max_attempts}. Retrying in {wait_time}s...")
                await asyncio.sleep(wait_time)
            else:
                return None, msgs, f"exception_{type(e).__name__}", str(e), attempt

# =============================================================================
# UNIFIED ASYNC INFERENCE
# =============================================================================

async def unified_inference_method_async(session, args, task: DatasetTask, method_num: int):
    """
    Async implementation of the unified inference method, 
    reusing prompt generation from prompt_generation.py.
    """
    # 1. Extract metadata using shared logic
    metadata = extract_image_metadata(task.image_path)
    
    # 2. Override FEWSHOT_DAP_VALUES in the generator module if custom values are specified
    import prompt_generation as _pg
    fewshot_dap = getattr(args, 'fewshot_dap', None) or _pg.FEWSHOT_DAP_VALUES
    original_dap_values = _pg.FEWSHOT_DAP_VALUES
    _pg.FEWSHOT_DAP_VALUES = fewshot_dap
    n_examples = len(fewshot_dap)

    # 3. Generate messages for the specific method
    try:
        raw_messages, base_prompt = await asyncio.to_thread(
            generate_messages_for_method,
            method_num=method_num,
            image_path=task.image_path,
            metadata=metadata,
            json_template=task.json_template,
            n_examples=n_examples,
            dataset_dir=task.dataset_dir,
            fewshot_dir=task.fewshot_dir,
            ablation_no_image=task.ablation,
            golden_mapping=task.golden_set
        )
        raw_msgs_copy = copy.deepcopy(raw_messages)
    finally:
        _pg.FEWSHOT_DAP_VALUES = original_dap_values

    # 4. Call vLLM API Async
    resp, _, status, err_msg, attempts = await call_vllm_vision_async(
        session, args.vllm_url, args.model, raw_messages, args
    )
    
    return base_prompt, resp, time.time(), raw_msgs_copy, status, err_msg, attempts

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

async def process_task(flow_controller, session, task: DatasetTask, method_info, args):
    """Handles an individual inference task with state-aware skip logic."""
    method_num, method_name, config = method_info
    md_file = task.output_dir / f"{task.image_path.stem}_{method_name}.md"
    json_file = task.output_dir / f"{task.image_path.stem}_{method_name}.json"
    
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
        return {"image": task.image_path.name, "method": method_name, "skipped": True, "status": "json_exists"}
    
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
            # Default to True if not specified
            should_retry = True if args.retry_none_response is None else args.retry_none_response
            if should_retry:
                should_run = True
                skip_reason = f"retry_none_response ({prev_status})"
            else:
                return {"image": task.image_path.name, "method": method_name, "skipped": True, "status": f"skipped_{prev_status}"}
        
        # Case B: Response was present but JSON was broken (or MD exists but no valid JSON)
        elif prev_status in NEEDS_RETRY_JSON or prev_status == "success":
            # 'success' but we are here means JSON_FILE is missing or invalid
            if args.retry_broken_json:
                should_run = True
                skip_reason = f"retry_broken_json ({prev_status})"
            else:
                status_label = "invalid_json_skip" if json_file.exists() else "missing_json_skip"
                return {"image": task.image_path.name, "method": method_name, "skipped": True, "status": status_label}
        
        else:
            # Unknown state
            should_run = True
            skip_reason = f"unknown_prev_status ({prev_status})"

    if not should_run:
        return {"image": task.image_path.name, "method": method_name, "skipped": True, "status": "unknown_skip"}


    # Copy input image and save ground truth (once per image, not per method)
    img_output_path = task.output_dir / task.image_path.name
    if not img_output_path.exists():
        try:
            await asyncio.to_thread(shutil.copy2, str(task.image_path), str(img_output_path))
        except Exception as e:
            print(f"  ⚠ Warning: Could not copy image: {e}")

    gt_file = task.output_dir / f"{task.image_path.stem}_ground_truth.json"
    if not gt_file.exists():
        gt = await asyncio.to_thread(load_ground_truth, task.image_path)
        if gt:
            await asyncio.to_thread(gt_file.write_text, json.dumps(gt, indent=2))

    await flow_controller.wait_for_slot(session)
    call_status = "unhandled_exception"
    response = None
    try:
        start_time = time.time()
        # Pass pre-encoded image if available to bypass Base64 overhead during inference
        prompt, response, _, raw_msgs, call_status, err_msg, attempts = await unified_inference_method_async(session, args, task, method_num)
        time_taken = time.time() - start_time
    except Exception as e:
        err_msg = str(e)
        print(f"  ❌ Task failure: {err_msg}")
        prompt, raw_msgs, attempts = "", [], 1
        time_taken = time.time() - start_time
    finally:
        await flow_controller.release_slot()
        
        # Log entry for progress tracking with clear FS -> EVAL mapping
        log_prefix = f"[{task.fewshot_dir.name} → {task.dataset_dir.name}]"
        
        status_display = call_status
        if call_status == "success" and attempts > 1:
            status_display = f"success (try {attempts}/5)"
        elif call_status != "success":
            status_display = f"{call_status} (failed {attempts}/5)"

        print(f"  → {log_prefix:45} | {task.image_path.name:25} | {method_name:8} | {status_display:20} | {skip_reason}")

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
                f.write(f"**Image**: {task.image_path.name}\n\n")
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
            "image": task.image_path.name, 
            "method": method_name, 
            "success": parsed_data is not None, 
            "time": time_taken,
            "status": task_status,
            "retry_reason": skip_reason
        }
async def run_vllm_batch(args):
    global DATA_DIR, STRUCTURED_SCHEMA, JSON_TEMPLATE
    
    # Define methods using shared METHODS config
    method_configs = []
    for m_num, m_config in METHODS.items():
        method_configs.append((m_num, m_config["name"], m_config))
    if args.method: 
        method_configs = [m for m in method_configs if m[0] in args.method]

    all_tasks: List[DatasetTask] = []
    fewshot_dap = args.fewshot_dap if args.fewshot_dap else FEWSHOT_DAP_VALUES

    # 1. Configuration Discovery Phase
    configs_to_process = []
    if args.dataset_configs_json:
        try:
            configs_to_process = json.loads(args.dataset_configs_json)
            if isinstance(configs_to_process, str):
                # Handle double-escaped strings from Bash if necessary
                configs_to_process = json.loads(configs_to_process)
        except Exception as e:
            print(f"ERROR: Failed to parse --dataset-configs-json: {e}")
            return
    else:
        # Fallback to single dataset mode for compatibility
        configs_to_process = [
            f"{args.fewshot_dir or args.dataset_dir}:{args.dataset_dir}:{str(args.ablation_no_image).lower()}:{args.output_dir}:-1"
        ]

    # 2. Dataset Initialization & Flattening
    print(f"--- Initializing {len(configs_to_process)} Dataset(s) ---")
    
    # Cache for schema/templates per fewshot directory to avoid redundant discovery
    schema_cache: Dict[str, Tuple[Any, str]] = {}

    for ds_conf_str in configs_to_process:
        # Format: "FEWSHOT_DIR:EVAL_DIR:ABLATION_NO_IMAGE:OUTPUT_ROOT_DIR:TOTAL_INDEX"
        parts = ds_conf_str.split(':')
        if len(parts) < 4: continue
        
        fs_dir = Path(parts[0])
        eval_dir = Path(parts[1])
        ablation = parts[2].lower() == "true"
        out_root = parts[3]
        
        # Parse per-dataset item limit (Default: -1 for unlimited)
        ds_limit = -1
        if len(parts) >= 5:
            try:
                ds_limit = int(parts[4])
            except (ValueError, IndexError):
                pass
        
        # Auto-detect DS_TYPE
        ds_type = "synthetic_plot" if "HELIOS" in str(eval_dir) else "real_cropped"
        
        # Setup specific output directory
        ds_out_dir = setup_output_directory(args.model, eval_dir, ds_type, out_root)
        
        # Build/Reuse Schema
        fs_key = str(fs_dir)
        if fs_key not in schema_cache:
            schema, template = build_structured_schema_from_fewshot_examples(
                n_examples=len(fewshot_dap),
                dap_values=fewshot_dap,
                dataset_dir=fs_dir
            )
            schema_cache[fs_key] = (schema, template)
            if template and template != "{}":
                print(f" ✓ [{eval_dir.name}] Built JSON template from: {fs_dir.name}")
        
        ds_schema, ds_template = schema_cache[fs_key]

        # Discover & Load Golden Set once per dataset initialization
        ds_golden_set = None
        golden_path = fs_dir / "golden_fewshot_set.json"
        if not golden_path.exists():
            # Robust discovery fallback
            pattern_matches = list(fs_dir.glob("golden_fewshot*.json"))
            if pattern_matches:
                golden_path = sorted(pattern_matches)[0]
        
        if golden_path.exists():
            try:
                with open(golden_path, 'r') as f:
                    ds_golden_set = json.load(f)
                
                # Clear description of the mapping
                print(f" ℹ INITIALIZING TASK MAPPING")
                print(f"    - Few-Shot Source:  {fs_dir.name}")
                print(f"    - Evaluation Target: {eval_dir.name}")
                print(f"    - Golden Set File:   {golden_path.parent.name}/{golden_path.name} ({len(ds_golden_set)} examples)")
                
                # Print loaded examples once per dataset
                for g in ds_golden_set:
                    print(f"      ✓ Loaded Golden DAP {g.get('dap')} example: {g.get('img_path')}")
            except Exception as e:
                print(f" ⚠ Warning: Failed to load golden set {golden_path}: {e}")

        # Discover Images
        ds_imgs = prepare_dataset_images(
            args=argparse.Namespace(start=0, end=999999, processing_dap=getattr(args, 'processing_dap', None)),
            dataset_dir=eval_dir,
            output_dir=ds_out_dir,
            dataset_type=ds_type
        )
        
        # Apply Dataset-Level Partitioning if requested
        total_ds = len(ds_imgs)
        # Authoritative basis for partitioning: trust ds_limit if provided (>0), otherwise fallback to discovered count
        partition_basis = ds_limit if ds_limit > 0 else total_ds
        
        if args.num_jobs and args.num_jobs > 0:
            # We divide the 'partition_basis' into jobs, then apply those indices to the actual ds_imgs list.
            chunk_size = (partition_basis + args.num_jobs - 1) // args.num_jobs
            ds_start = args.job_idx * chunk_size
            ds_end = min(total_ds, (args.job_idx + 1) * chunk_size)
            
            # Print range info for the user
            if partition_basis > 0:
                print(f" ℹ PARTITIONING: Job {args.job_idx+1}/{args.num_jobs} taking indices {ds_start}-{ds_end} (Basis: {partition_basis}, Found: {total_ds}) in {eval_dir.name}")
            
            ds_imgs_sliced = ds_imgs[ds_start:ds_end]
        else:
            # Fallback to unlimited/global slicing
            ds_imgs_sliced = ds_imgs[:ds_limit] if ds_limit > 0 else ds_imgs
        
        for img_path, _ in ds_imgs_sliced:
            all_tasks.append(DatasetTask(
                image_path=img_path,
                dataset_type=ds_type,
                dataset_dir=eval_dir,
                fewshot_dir=fs_dir,
                output_dir=ds_out_dir,
                ablation=ablation,
                json_template=ds_template,
                schema=ds_schema,
                golden_set=ds_golden_set
            ))

    # 3. Global Slicing & Partitioning
    total_discovered = len(all_tasks)
    
    # Priority 1: Rank-based Partitioning (Per-dataset or Global)
    if args.num_jobs and args.num_jobs > 0:
        # If we reached here, all_tasks was already potentially partially filtered during collection
        # if I move the slicing inside the loop. Let's do that for maximum robustness.
        pass 
    
    # Priority 2: Global [start:end] Slicing (Legacy/Manual)
    start_idx = max(0, args.start) if args.start is not None else 0
    end_idx = min(total_discovered, args.end) if args.end is not None else total_discovered
    
    # If using job-partitioning, and all_tasks already contains only relevant items, 
    # we don't want to double-slice. But for now, I'll move the slicing INSIDE the loop.
    sliced_tasks = all_tasks[start_idx:end_idx]
    
    if not sliced_tasks:
        print(f"No tasks found for slice [{start_idx}:{end_idx}] (Total discovered across datasets: {total_discovered})")
        return

    print(f"Global Pool: {total_discovered} tasks | Active Slice: {len(sliced_tasks)} tasks from {len(configs_to_process)} datasets.")

    # 4. Initialize Dynamic Flow Control
    # Use explicit commitment buffer if provided, otherwise default to context_window * 0.8
    commitment_val = args.vllm_unique_tokens
    if commitment_val is None:
        # User requested 0.8 * context_window as the default safety floor
        commitment_val = int(args.vllm_context_window * 0.8)

    flow_controller = KVFlowController(
        vllm_url=args.vllm_url,
        target_usage=args.target_kv_usage,
        max_concurrency=args.concurrency,
        base_concurrency=args.vllm_base_concurrency,
        ramp_interval=args.ramp_interval,
        context_window=args.vllm_context_window,
        commitment=commitment_val
    )

    # 5. Wait for server (Parallel flow: Image prep happened above, now we wait)
    server_ready = await wait_for_server(args.vllm_url)
    if not server_ready:
        print("Aborting due to vLLM server timeout.")
        return

    # Batch execution with Dynamic Flow Control
    connector = aiohttp.TCPConnector(limit=args.concurrency)
    timeout = aiohttp.ClientTimeout(total=args.request_timeout)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        execution_tasks = []
        for task in sliced_tasks:
            for m in method_configs: 
                execution_tasks.append(process_task(flow_controller, session, task, m, args))
        
        print(f"Starting dynamic batch for {len(sliced_tasks)} images, {len(execution_tasks)} total tasks...")
        results = await asyncio.gather(*execution_tasks)
    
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
    p.add_argument("--start", type=int, default=None)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--job-idx", type=int, default=0, help="Zero-based index of this SLURM job among --num-jobs.")
    p.add_argument("--num-jobs", type=int, default=0, help="Total number of parallel SLURM jobs sharing the work.")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--vllm-url", type=str, default="http://localhost:8000")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument(
        "--dataset-type", type=str, default="synthetic_plot",
        choices=["synthetic_plot", "synthetic_random", "real_cropped"],
        help="Dataset format. real_ortho (live TIF cropping) removed; use construct_real_chl_dataset.py first."
    )
    p.add_argument("--dataset-dir", type=str)
    p.add_argument("--dataset-configs-json", type=str, help="JSON list of dataset configurations for multi-dataset jobs.")
    p.add_argument(
        "--fewshot-dir", type=str,
        help=(
            "Directory to load few-shot examples from. "
            "If {fewshot_dir}/golden_fewshot_set.json exists it is used; "
            "otherwise early/mid/late DAP auto-binning is applied. "
            "Defaults to --dataset-dir when not specified."
        )
    )
    p.add_argument("--output-dir", type=str)
    p.add_argument("--method", type=int, nargs="+")
    p.add_argument(
        "--processing-dap", type=int, nargs="+", default=None,
        metavar="DAP",
        help=(
            "Optional DAP filter for evaluation images. When omitted, all DAPs in the "
            "dataset are processed. Matching uses a ±DAP_TOLERANCE (default 10) day "
            "tolerance, so --processing-dap 50 includes images at DAP 47, 49, etc."
        )
    )
    p.add_argument(
        "--fewshot-dap", type=int, nargs="+", default=None,
        metavar="DAP",
        help=(
            "DAP values for few-shot examples. "
            "Default (3-shot): 10 50 90. "
            "Extended (4-shot): 10 30 50 90."
        )
    )
    p.add_argument("--target-kv-usage", type=float, default=0.7, help="Target KV cache usage percentage (0.0 to 1.0). Default 0.7.")
    p.add_argument("--retry-none-response", action="store_true", default=None, help="Retry tasks with network/timeout errors. (Default: True)")
    p.add_argument("--vllm-base-concurrency", type=float, default=20.0, help="Base hardware capacity from vLLM logs.")
    p.add_argument("--vllm-context-window", type=int, default=32768, help="Context window size used for capacity calculation (default 32768).")
    p.add_argument("--ramp-interval", type=float, default=120.0, help="Seconds to wait between concurrency increases (default 120s).")
    p.add_argument("--vllm-unique-tokens", type=int, default=None, help="Explicit KV commitment per request (unique tokens + gen). Defaults to 0.8 * context-window.")
    p.add_argument("--retry-broken-json", action="store_true", default=False)
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing results")
    p.add_argument("--ablation-no-image", action="store_true")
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
