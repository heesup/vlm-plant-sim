# %% [markdown]
# # Multi-Dataset Evaluation Configuration
import matplotlib
matplotlib.use('Agg')
# 
# ## Supported Datasets
# 
# This notebook supports evaluation on multiple datasets:
# 
# 1. **HELIOS_Prospect**: Real field images from HELIOS dataset
#    - Location: `data/raw/2025_Davis/HELIOS_Prospect`
#    - Naming pattern: `dap_XX_plot_X_X_XXXX.jpeg` / `dap_XX_plot_X_X_XXXX_params.json`
# 
# 2. **HELIOS_virtual_genotype_prospect**: Synthetic/virtual genotype images  
#    - Location: `data/raw/2025_Davis/HELIOS_virtual_genotype_prospect`
#    - Naming pattern: `genotype_X_dap_XX_scene_X_XXXX.jpeg` / `genotype_X_dap_XX_scene_X_XXXX_params.json`
# 
# ## How to Switch Datasets
# 
# To evaluate a different dataset, modify the `DATASET_NAME` variable in the configuration cell below:
# 
# ```python
# DATASET_NAME = "HELIOS_Prospect"  # or "HELIOS_virtual_genotype_prospect"
# ```
# 
# The notebook will automatically:
# - Load data from the correct folder
# - Save results to `evaluation_results/{DATASET_NAME}/`
# - Handle dataset-specific naming conventions

# %% [markdown]
# # Comprehensive Prompting Strategy Comparison
# 
# This section implements and evaluates **5 different prompting methods** for generating params.json from HELIOS images:
# 
# 1. **Method1_Baseline**: Minimal instruction, just "output as JSON"
# 2. **Method2_+Schema**: Uses Pydantic schema as context-free grammar constraint
# 3. **Method3_+FewshotJSON**: Few-shot with JSON examples only (5 examples from DAP 10, 30, 50, 70, 90)
# 4. **Method4_+FewshotImages**: Few-shot with image+JSON pairs (multimodal, 5 examples)
# 5. **Method5_+Grounding**: Full multimodal with ground truth hints (DAP, plant count, locations)
# 
# ## Key Features
# 
# - **Comprehensive DAP Coverage**: Tests on ALL images from DAP 10, 30, 50, 70, and 90
# - **Strategic Few-Shot Selection**: Selects one example from each DAP (10, 30, 50, 70, 90) for few-shot cases
# - **Data Leakage Prevention**: `use_similar_image` flag available (default: False, random selection excluding test image)
# - **Persistent Results**: All results saved to evaluation folder as JSON files
# - **Metrics from Disk**: Can recalculate metrics by loading saved JSON results
# 
# ## Evaluation Metrics
# 
# - **JSON Integrity**: Syntax errors, key completeness, type validation
# - **N-gram Similarity**: BLEU-1/2/4, ROUGE-1/2/L scores
# - **Biophysical Accuracy**: DAP error, plant count error, location RMSE, parameter MAE/sMAPE
# 

# %% [markdown]
# ## Evaluation Infrastructure
# 
# Batch evaluation pipeline and ground truth loading.

# %%
import sys
import os
import json
import argparse
from pathlib import Path

# Add project root to path to import shared scripts
# We assume the notebook is in 'notebooks/' and scripts are in 'scripts/'
if '__file__' in globals():
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
else:
    PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# Import shared processing logic
try:
    from scripts.prompt_generation import (
        clean_json_fields, 
        infer_json_schema_from_value, 
        _convert_values_to_types,
        build_structured_schema_from_json,
        parse_json_response,
        load_ground_truth,
        calculate_sun_position,
        get_plot_centroid,
        _haversine_m,
        get_plot_dimensions_meters,
        get_flight_datetime_for_dap,
        get_gt_sun_position_from_filename,
        safe_extract_nested,
        to_numeric
    )
    print("✓ Shared processing functions imported from prompt_generation")
except ImportError:
    # Local fallback for direct notebook runs
    sys.path.append(str(PROJECT_ROOT / "scripts"))
    from prompt_generation import (
        clean_json_fields, 
        infer_json_schema_from_value, 
        _convert_values_to_types,
        build_structured_schema_from_json,
        parse_json_response,
        load_ground_truth,
        calculate_sun_position,
        get_plot_centroid,
        _haversine_m,
        get_plot_dimensions_meters,
        get_flight_datetime_for_dap,
        get_gt_sun_position_from_filename,
        safe_extract_nested,
        to_numeric
    )
    print("✓ Shared processing functions imported from scripts path")
from typing import Dict, List, Tuple, Optional, Any, Literal, Union
from dataclasses import dataclass
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import copy

# NLTK setup for BLEU
try:
    import nltk
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        print("Downloading NLTK punkt tokenizer...")
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
    from nltk.translate.bleu_score import sentence_bleu, corpus_bleu
    from nltk.tokenize import word_tokenize
    print("✓ NLTK configured for BLEU")
except Exception as e:
    print(f"⚠ NLTK setup issue: {e}")

# ROUGE using rouge-score library (no torchvision dependency)
try:
    from rouge_score import rouge_scorer
    rouge_metric = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    print("✓ ROUGE metric loaded (rouge-score)")
except Exception as e:
    print(f"⚠ Could not load ROUGE: {e}")
    rouge_metric = None

# %%
@dataclass
class EvaluationResult:
    """Results for a single image evaluation."""
    image_path: Path
    method_name: str
    ground_truth: Optional[Dict]
    generated: Optional[Dict]
    inference_time: float
    raw_response: str
    success: bool
    error_type: Optional[str] = None  # 'api_error', 'json_parsing_error', or None


# (parse_json_response is now imported from scripts/prompt_generation.py)


# Check if it's schema-like (contains type strings)
def has_schema_content(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, str) and v in ["string", "integer", "number", "boolean", "array", "object"]:
                return True
            elif isinstance(v, (dict, list)):
                if has_schema_content(v):
                    return True
    elif isinstance(obj, list):
        for item in obj:
            if has_schema_content(item):
                return True
    return False

def classify_error(raw_response):
    """Classify the type of error from raw response."""
    if raw_response.strip() == "API call failed":
        return "api_error"
    elif raw_response.strip():
        parsed = parse_json_response(raw_response)
        if parsed is None or has_schema_content(parsed):
            return "json_parsing_error"
        else:
            return None  # Valid JSON
    else:
        return "empty_response"


# (load_ground_truth is now imported from scripts/prompt_generation.py)


def load_results_from_folder(
    data_folder: Path,
    eval_folder: Path,
    methods: Optional[List[str]] = None,
    real_ortho: bool = False,
    max_examples: Optional[int] = None,
) -> List[EvaluationResult]:
    """
    Load evaluation results from JSON/markdown files in the evaluation folder.

    Parameters
    ----------
    data_folder : Path
        Directory containing the original images (and *_params.json GT files
        for synthetic datasets).
    eval_folder : Path
        Directory containing per-image result files produced by the model.
    methods : list of str, optional
        Filter by method name.  None = load all methods.
    real_ortho : bool, default False
        When True, ground truth is not expected and the "no ground truth"
        warning is suppressed.  GT will simply be None for every result.
    max_examples : int, optional
        If provided, only load the first N image examples in sorted order.
        All method files for each selected image stem are included.
    """
    results = []
    
    # Find all JSON files (excluding ground truth / summary files)
    json_files = [
        f for f in eval_folder.glob("*.json")
        if not f.name.endswith("_ground_truth.json")
        and "batch_summary" not in f.name
    ]
    
    # Group files by image stem
    files_by_image = defaultdict(dict)
    for json_file in json_files:
        name_parts = json_file.stem.split('_Method')
        if len(name_parts) >= 2:
            image_stem = name_parts[0]
            method_name = 'Method' + '_Method'.join(name_parts[1:])
            files_by_image[image_stem][method_name] = json_file

    md_files = [
        f for f in eval_folder.glob("*.md")
        if not f.name.endswith("_ground_truth.md")
        and not f.name.endswith(".lock")
    ]
    md_files_by_image = defaultdict(dict)
    for md_file in md_files:
        name_parts = md_file.stem.split('_Method')
        if len(name_parts) < 2:
            continue

        image_stem = name_parts[0]
        method_name = 'Method' + '_Method'.join(name_parts[1:])
        md_files_by_image[image_stem][method_name] = md_file

    image_stems = sorted(set(files_by_image.keys()) | set(md_files_by_image.keys()))
    if max_examples is not None:
        image_stems = image_stems[:max_examples]
        print(f"  ↳ Debug load limit: first {len(image_stems)} image examples")
    
    def _load_gt(image_stem: str) -> Optional[Dict]:
        """Resolve ground truth for one image stem."""
        if real_ortho:
            return None   # GT not available — suppress any warning

        gt_file = eval_folder / f"{image_stem}_ground_truth.json"
        if gt_file.exists():
            with open(gt_file, 'r') as f:
                return json.load(f)

        # Try from data directory
        for ext in (".jpeg", ".jpg", ".png"):
            img_file = data_folder / f"{image_stem}{ext}"
            if img_file.exists():
                return load_ground_truth(img_file)

        print(f"⚠ No ground truth found for {image_stem}")
        return None

    # ── Load results, preferring JSON files when available ───────────────────
    for image_stem in image_stems:
        gt = _load_gt(image_stem)

        method_files = files_by_image.get(image_stem, {})
        for method_name, json_file in sorted(method_files.items()):
            if methods and method_name not in methods:
                continue

            try:
                with open(json_file, 'r') as f:
                    generated = json.load(f)

                img_path = data_folder / f"{image_stem}.jpeg"
                if not img_path.exists():
                    img_path = Path(image_stem + ".jpeg")

                results.append(EvaluationResult(
                    image_path=img_path,
                    method_name=method_name,
                    ground_truth=gt,
                    generated=generated,
                    inference_time=0.0,
                    raw_response="",
                    success=True,
                ))

            except json.JSONDecodeError as e:
                print(f"❌ JSON Parse Error in {json_file.name}: Line {e.lineno}, {e.msg}")
            except KeyError as e:
                print(f"❌ Missing Key in {json_file.name}: {e}")
            except Exception as e:
                print(f"❌ Error loading {json_file.name}: {type(e).__name__}: {e}")

        # Fallback to markdown files only for methods not already loaded
        for method_name, md_file in sorted(md_files_by_image.get(image_stem, {}).items()):
            if method_name in method_files:
                continue
            if methods and method_name not in methods:
                continue

            lock_file = eval_folder / f"{md_file.stem}.lock"
            if lock_file.exists() and not md_file.exists():
                continue

            try:
                with open(md_file, 'r') as f:
                    md_content = f.read()

                raw_response = ""
                if "## Raw Response" in md_content:
                    parts = md_content.split("## Raw Response")
                    if len(parts) > 1:
                        raw_response = parts[1].strip()
                        if raw_response.startswith("```\n"):
                            raw_response = raw_response[4:]
                        if raw_response.endswith("```"):
                            raw_response = raw_response[:-3].strip()

                generated = parse_json_response(raw_response)
                error_type = classify_error(raw_response)
                gt = _load_gt(image_stem)

                img_path = data_folder / f"{image_stem}.jpeg"
                if not img_path.exists():
                    img_path = Path(image_stem + ".jpeg")

                results.append(EvaluationResult(
                    image_path=img_path,
                    method_name=method_name,
                    ground_truth=gt,
                    generated=generated,
                    inference_time=0.0,
                    raw_response=raw_response,
                    success=(generated is not None and error_type is None),
                    error_type=error_type,
                ))

            except Exception as e:
                print(f"❌ Error loading {md_file.name}: {type(e).__name__}: {e}")
    
    print(f"✓ Loaded {len(results)} results from {eval_folder}"
          + (" [real_ortho — no GT]" if real_ortho else ""))
    return results

print("✓ Result loading from folder ready")
print("  load_results_from_folder(..., real_ortho=True) → GT warnings suppressed")


# %% [markdown]
# ## Note on Incomplete Evaluations (.lock files)
# 
# **What are .lock files?**
# - Created when evaluation starts for an image+method
# - Deleted when evaluation completes successfully
# - Left behind when evaluation is interrupted (timeout, error, manual stop)
# 
# **Automatic handling:**
# The `load_results_from_folder` function automatically skips `.lock` files and incomplete evaluations. No action needed!
# 
# **Manual cleanup options:**
# 
# ```python
# # Check which evaluations are incomplete
# incomplete = get_incomplete_evaluations(EVAL_OUTPUT)
# print(f"Found {len(incomplete)} incomplete evaluations")
# 
# # Preview cleanup (dry run)
# from pathlib import Path
# for lock in incomplete[:5]:  # Show first 5
#     print(lock.relative_to(EVAL_OUTPUT))
# ```

# %%
def get_incomplete_evaluations(eval_folder: Path) -> List[Path]:
    """
    Find all .lock files that don't have corresponding result files.
    
    Args:
        eval_folder: Path to evaluation folder
        
    Returns:
        List of .lock file paths for incomplete evaluations
    """
    lock_files = list(eval_folder.glob("**/*.lock"))
    incomplete = []
    
    for lock_file in lock_files:
        base_name = lock_file.stem
        parent_dir = lock_file.parent
        
        json_file = parent_dir / f"{base_name}.json"
        md_file = parent_dir / f"{base_name}.md"
        
        # If neither result file exists, this is incomplete
        if not json_file.exists() and not md_file.exists():
            incomplete.append(lock_file)
    
    return incomplete

print("✓ Helper functions for handling incomplete evaluations ready")

# %%
# Example: Check for incomplete evaluations
# Uncomment to run:
# incomplete = get_incomplete_evaluations(EVAL_OUTPUT)
# print(f"Found {len(incomplete)} incomplete evaluation(s)")
# if incomplete:
#     print("\nFirst 5 incomplete:")
#     for lock in incomplete[:5]:
#         print(f"  - {lock.relative_to(EVAL_OUTPUT)}")

# %% [markdown]
# ## Evaluation Metrics: JSON Integrity
# 
# Check syntax validity, key completeness, and type correctness.

# %%



# (clean_json_fields is now imported from scripts/prompt_generation.py)


# (clean_json_fields, infer_json_schema_from_value, _convert_values_to_types,
# and build_structured_schema_from_json are now imported from scripts/prompt_generation.py)


# %%
import subprocess
import tempfile


def check_keys_recursive(
    generated: Dict,
    json_schema: Dict,
    prefix: str = '',
) -> Tuple[int, int, List[str], List[str]]:
    """
    Recursively check keys and types against JSON Schema.
    Returns: (present_count, total_count, missing_keys, type_errors)
    """
    present = 0
    total = 0
    missing = []
    type_errors = []

    properties = json_schema.get('properties', {})

    for key, prop_schema in properties.items():
        total += 1
        full_key = f"{prefix}{key}" if prefix else key

        if key not in generated:
            missing.append(full_key)
        else:
            present += 1
            value = generated[key]
            expected_type = prop_schema.get('type', 'string')

            if expected_type == 'object':
                if isinstance(value, dict):
                    sub_present, sub_total, sub_missing, sub_type_errors = check_keys_recursive(
                        value, prop_schema, f"{full_key}."
                    )
                    present += sub_present
                    total += sub_total
                    missing.extend(sub_missing)
                    type_errors.extend(sub_type_errors)
                else:
                    type_errors.append(f"{full_key}: expected object, got {type(value).__name__}")
            elif expected_type == 'array':
                if not isinstance(value, list):
                    type_errors.append(f"{full_key}: expected array, got {type(value).__name__}")
            elif expected_type == 'integer':
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    type_errors.append(f"{full_key}: expected integer, got {type(value).__name__}")
            elif expected_type == 'number':
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    type_errors.append(f"{full_key}: expected number, got {type(value).__name__}")
            elif expected_type == 'boolean':
                if not isinstance(value, bool):
                    type_errors.append(f"{full_key}: expected boolean, got {type(value).__name__}")
            elif expected_type == 'string':
                if not isinstance(value, str):
                    type_errors.append(f"{full_key}: expected string, got {type(value).__name__}")

    return present, total, missing, type_errors


def evaluate_json_integrity(
    results: List[EvaluationResult],
    reference_json_path: Optional[Path] = None,
    real_ortho: bool = False,
) -> Tuple[Dict, Dict]:
    """
    Evaluate JSON integrity: syntax errors, key completeness, type correctness.

    Parameters
    ----------
    results : list of EvaluationResult
    reference_json_path : Path, optional
        Path to a *_params.json from the synthetic dataset.
        Used as the key schema template (required when real_ortho=True).
    real_ortho : bool, default False
        When True:
        · GT per result is not expected — no "missing ground truth" warnings.
        · Schema is derived *only* from ``reference_json_path`` (no GT fallback).
        · Missing-key errors are measured against that external template.
        When False (synthetic dataset):
        · Tries ``reference_json_path`` first, then falls back to per-result GT.
    """
    metrics_by_method = defaultdict(lambda: {
        'total': 0,
        'image_path': [],
        'syntax_errors': [],
        'missing_keys': [],
        'type_errors': [],
        'top_level_key_completeness': [],
        'nested_key_completeness': [],
        'nested_key_missing_rate': [],
    })

    # ── Build schema ──────────────────────────────────────────────────────────
    schema = None

    if real_ortho:
        # real_ortho mode: schema MUST come from reference_json_path (external template)
        if reference_json_path and Path(reference_json_path).exists():
            schema, _ = build_structured_schema_from_json(Path(reference_json_path))
            print(f"  [real_ortho] Schema template: {Path(reference_json_path).name}")
        else:
            print("  [real_ortho] ⚠ reference_json_path not provided or not found — "
                  "key completeness check skipped (syntax-only mode)")
    else:
        # Synthetic mode: prefer reference_json_path, fall back to per-result GT
        if reference_json_path and Path(reference_json_path).exists():
            schema, _ = build_structured_schema_from_json(Path(reference_json_path))
            print(f"  Schema built from reference: {Path(reference_json_path).name}")
        else:
            for result in results:
                if result.ground_truth:
                    params_path = (
                        result.image_path.parent
                        / f"{result.image_path.stem}_params.json"
                    )
                    if params_path.exists():
                        schema, _ = build_structured_schema_from_json(params_path)
                        print(f"  Schema built from GT params: {params_path.name}")
                    else:
                        schema = infer_json_schema_from_value(result.ground_truth)
                        print(f"  Schema inferred from GT dict: {result.image_path.name}")
                    break

    if schema is None:
        # Schema unavailable but we can still measure syntax errors
        required_top_level_keys = set()
    else:
        required_top_level_keys = set(schema.get('properties', {}).keys())

    # ── Per-result evaluation ─────────────────────────────────────────────────
    for result in results:
        try:
            method = result.method_name
            metrics_by_method[method]['total'] += 1
            metrics_by_method[method]['image_path'].append(result.image_path.name)

            # Syntax / parse check
            if not result.success or result.generated is None:
                metrics_by_method[method]['syntax_errors'].append(1)
                # No GT expected in real_ortho mode → no extra warning
                continue
            else:
                metrics_by_method[method]['syntax_errors'].append(0)

            # Skip key-completeness checks when no schema is available
            if schema is None:
                continue

            generated = result.generated

            # Top-level key completeness
            generated_keys = set(generated.keys())
            top_level_completeness = (
                len(required_top_level_keys & generated_keys) / len(required_top_level_keys)
                if required_top_level_keys else 1.0
            )
            metrics_by_method[method]['top_level_key_completeness'].append(top_level_completeness)

            # Recursive nested key check
            present_count, total_count, all_missing, all_type_errors = check_keys_recursive(
                generated, schema
            )

            if all_missing:
                metrics_by_method[method]['missing_keys'].append(all_missing)
            if all_type_errors:
                metrics_by_method[method]['type_errors'].extend(all_type_errors)

            nested_completeness = present_count / total_count if total_count > 0 else 0.0
            metrics_by_method[method]['nested_key_completeness'].append(nested_completeness)
            metrics_by_method[method]['nested_key_missing_rate'].append(1.0 - nested_completeness)

        except Exception as e:
            print(f"  ❌ Integrity error [{result.image_path.name} / {method}]: "
                  f"{type(e).__name__}: {e}")
            continue

    # ── Summary ───────────────────────────────────────────────────────────────
    summary = {}
    for method, metrics in metrics_by_method.items():
        total = metrics['total']
        if total == 0:
            continue
        all_missing_flat = [k for sublist in metrics['missing_keys'] for k in sublist]
        summary[method] = {
            'syntax_error_rate':           sum(metrics['syntax_errors']) / total,
            'avg_top_level_completeness':  (
                sum(metrics['top_level_key_completeness']) / len(metrics['top_level_key_completeness'])
                if metrics['top_level_key_completeness'] else float('nan')
            ),
            'avg_nested_key_completeness': (
                sum(metrics['nested_key_completeness']) / len(metrics['nested_key_completeness'])
                if metrics['nested_key_completeness'] else float('nan')
            ),
            'avg_missing_keys_per_sample': len(all_missing_flat) / total,
            'unique_missing_keys':         list(set(all_missing_flat))[:20],
            'type_error_count':            len(metrics['type_errors']),
            'type_errors_sample':          metrics['type_errors'][:10],
            'total_evaluated':             total,
        }

    return summary, metrics_by_method


print("✓ evaluate_json_integrity() ready")
print("  real_ortho=False (default) → schema from reference_json_path or per-result GT")
print("  real_ortho=True            → schema from reference_json_path only, GT errors suppressed")


# %%
import os
import json
import tempfile
import subprocess
from typing import List, Dict, Tuple, Optional
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from tqdm import tqdm

def _helios_worker(task: Tuple) -> Dict:
    """HELIOS 검증을 수행하는 개별 워커 프로세스"""
    method, generated_json, image_name, helios_executable, working_dir = task
    
    # 1. 파일 시스템 오버헤드를 줄이기 위해 tempfile 생성 시 컨텍스트 매니저 사용 최소화
    fd, tmp_path = tempfile.mkstemp(suffix='.json', prefix=f'helios_{method}_')
    try:
        with os.fdopen(fd, 'w') as tmp:
            json.dump(generated_json, tmp)
        
        # 2. HELIOS 실행
        proc = subprocess.run(
            [str(helios_executable), '-f', tmp_path, '--dry-run'],
            capture_output=True, text=True, cwd=str(working_dir), timeout=30
        )
        
        status = 1 if proc.returncode == 0 else 0
        missing_keys = []
        error_info = None
        
        if status == 0:
            error_info = {
                'image': image_name,
                'returncode': proc.returncode,
                'stderr': proc.stderr[:500] if proc.stderr else '',
                'stdout_tail': proc.stdout[-500:] if proc.stdout else ''
            }
            # 에러 메시지 파싱
            if '✗' in proc.stdout:
                for line in proc.stdout.split('\n'):
                    if 'missing' in line.lower() or '✗' in line:
                        missing_keys.append(line.strip())
        
        return {
            'image': image_name,
            'method': method,
            'status': status,
            'error_info': error_info,
            'missing_keys': missing_keys
        }
    except Exception as e:
        return {'image': image_name, 'method': method, 'status': 0, 'error_info': {'image': image_name, 'error': str(e)}, 'missing_keys': []}
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def check_helios_integrity_fast(
    results: List[EvaluationResult],
    helios_executable: Path,
    max_workers: Optional[int] = 8
) -> Tuple[Dict, Dict]:
    """멀티프로세싱을 사용하여 HELIOS 검증 속도를 개선한 버전"""
    
    if not helios_executable.exists():
        return {}, {}

    working_dir = helios_executable.parent
    
    # 워커에 전달할 태스크 리스트 준비 (메모리 오버헤드 방지를 위해 필요한 데이터만 추출)
    tasks = [
        (r.method_name, r.generated, r.image_path.stem, helios_executable, working_dir)
        for r in results if r.success and r.generated is not None
    ]
    
    metrics_by_method = defaultdict(lambda: {
        'total': 0, 'passed': 0, 'failed': 0, 'image_path': [],
        'status': [], 'errors': [], 'missing_keys_from_helios': []
    })

    # 병렬 실행
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for res in tqdm(executor.map(_helios_worker, tasks), total=len(tasks), desc="HELIOS Validation"):
            if res is None: continue
            
            method = res['method']
            metrics_by_method[method]['total'] += 1
            metrics_by_method[method]['status'].append(res['status'])
            metrics_by_method[method]['image_path'].append(res['image'])

            if res['status'] == 1:
                metrics_by_method[method]['passed'] += 1
            else:
                metrics_by_method[method]['failed'] += 1
                if res['error_info']:
                    metrics_by_method[method]['errors'].append(res['error_info'])
                if res['missing_keys']:
                    metrics_by_method[method]['missing_keys_from_helios'].extend(res['missing_keys'])

    # 요약 통계 계산
    summary = {}
    for method, metrics in metrics_by_method.items():
        total = metrics['total']
        if total > 0:
            summary[method] = {
                'helios_pass_rate': metrics['passed'] / total,
                'total_checked': total,
                'passed': metrics['passed'],
                'failed': metrics['failed'],
                'status': metrics['status'],
                'sample_errors': metrics['errors'][:5],
                'unique_missing_keys': list(set(metrics['missing_keys_from_helios']))[:10]
            }
            
    return summary, metrics_by_method


from tqdm.auto import tqdm

def check_helios_integrity(
    results: List[EvaluationResult],
    helios_executable: Optional[Path] = None,
    verbose: bool = False
) -> Dict[str, Dict]:
    """
    Run HELIOS simulator with --dry-run flag to check if generated JSON files
    can be used for simulation. This validates the JSON against the actual
    HELIOS C++ parser requirements.
    
    Args:
        results: List of evaluation results
        helios_executable: Path to HELIOS main executable. 
                          Defaults to HELIOS_EXECUTABLE.
        eval_folder: Folder containing the generated JSON files.
                    If None, will try to infer from results or use temp files.
        verbose: If True, print detailed output from HELIOS
        
    Returns:
        Dict of method_name -> HELIOS integrity metrics
    """
    if helios_executable is None:
        helios_executable = HELIOS_EXECUTABLE
    
    if not helios_executable.exists():
        print(f"⚠ HELIOS executable not found at: {helios_executable}")
        print("  Please set HELIOS_EXECUTABLE or pass helios_executable parameter")
        return {}
    
    metrics_by_method = defaultdict(lambda: {
        'total': 0,
        'image_path': [],
        'passed': 0,
        'failed': 0,
        'status': [],
        'errors': [],
        'missing_keys_from_helios': []
    })
    
    # Get the working directory (parent of executable)
    helios_working_dir = helios_executable.parent
    
    print(f"✓ Using HELIOS executable: {helios_executable}")
    print(f"  Working directory: {helios_working_dir}")
    
    # Process each result
    for i, result in enumerate(tqdm(results)):
        if not result.success or result.generated is None:
            continue
        
        method = result.method_name
        metrics_by_method[method]['total'] += 1
        metrics_by_method[method]['image_path'].append(result.image_path.name)
        # Create a temporary JSON file for the generated params
        with tempfile.NamedTemporaryFile(
            mode='w', 
            suffix='.json', 
            delete=False,
            prefix=f'helios_check_{method}_'
        ) as tmp_file:
            json.dump(result.generated, tmp_file, indent=2)
            tmp_json_path = tmp_file.name
        
        try:
            # Run HELIOS with --dry-run flag
            command = [
                str(helios_executable),
                '-f', tmp_json_path,
                '--dry-run'
            ]
            
            proc_result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                cwd=str(helios_working_dir),
                timeout=30  # 30 second timeout
            )
            
            # Check return code (0 = passed, 1 = failed validation)
            if proc_result.returncode == 0:
                metrics_by_method[method]['passed'] += 1
                metrics_by_method[method]['status'].append(1)
                if verbose:
                    print(f"  ✓ {result.image_path.stem} ({method}): PASSED")
            else:
                metrics_by_method[method]['failed'] += 1
                metrics_by_method[method]['status'].append(0)
                
                # Extract error information from output
                error_info = {
                    'image': result.image_path.stem,
                    'returncode': proc_result.returncode,
                    'stderr': proc_result.stderr[:500] if proc_result.stderr else '',
                    'stdout_tail': proc_result.stdout[-1000:] if proc_result.stdout else ''
                }
                metrics_by_method[method]['errors'].append(error_info)
                
                # Try to extract missing keys from HELIOS output
                if '✗ MISSING' in proc_result.stdout or '✗' in proc_result.stdout:
                    for line in proc_result.stdout.split('\n'):
                        if '✗ MISSING' in line or ('✗' in line and 'missing' in line.lower()):
                            metrics_by_method[method]['missing_keys_from_helios'].append(line.strip())
                
                if verbose:
                    print(f"  ✗ {result.image_path.stem} ({method}): FAILED")
                    if proc_result.stderr:
                        print(f"    Error: {proc_result.stderr[:200]}")
                        
        except subprocess.TimeoutExpired:
            metrics_by_method[method]['failed'] += 1
            metrics_by_method[method]['status'].append(0)
            metrics_by_method[method]['errors'].append({
                'image': result.image_path.stem,
                'error': 'Timeout (30s)'
            })
            if verbose:
                print(f"  ⚠ {result.image_path.stem} ({method}): TIMEOUT")
                
        except Exception as e:
            metrics_by_method[method]['failed'] += 1
            metrics_by_method[method]['status'].append(0)
            metrics_by_method[method]['errors'].append({
                'image': result.image_path.stem,
                'error': str(e)
            })
            if verbose:
                print(f"  ⚠ {result.image_path.stem} ({method}): ERROR - {e}")
                
        finally:
            # Clean up temporary file
            try:
                os.unlink(tmp_json_path)
            except:
                pass
        
    
    # Calculate summary statistics
    summary = {}
    for method, metrics in metrics_by_method.items():
        total = metrics['total']
        if total > 0:
            summary[method] = {
                'helios_pass_rate': metrics['passed'] / total,
                'helios_fail_rate': metrics['failed'] / total,
                'total_checked': total,
                'status': metrics['status'],
                'passed': metrics['passed'],
                'failed': metrics['failed'],
                'sample_errors': metrics['errors'][:5],  # First 5 errors for display
                'unique_missing_keys': list(set(metrics['missing_keys_from_helios']))[:10]
            }
    
    return summary, metrics_by_method


def evaluate_helios_integrity(
    results: List[EvaluationResult],
    helios_executable: Optional[Path] = None,
    verbose: bool = False,
    fast=True
) -> Dict[str, Dict]:
    """
    Wrapper function with consistent naming for the evaluation pipeline.
    Evaluates if generated JSON files pass HELIOS --dry-run validation.
    
    Args:
        results: List of evaluation results
        helios_executable: Path to HELIOS main executable
        verbose: If True, print detailed output
        
    Returns:
        Dict of method_name -> HELIOS integrity metrics
    """
    print("\n  Running HELIOS dry-run validation...")
    if fast:
        return check_helios_integrity_fast(
            results=results,
            helios_executable=helios_executable,
            # verbose=verbose
        )
    else:
        return check_helios_integrity(
            results=results,
            helios_executable=helios_executable,
            # verbose=verbose
        )
print("✓ HELIOS integrity check ready (using --dry-run flag)")

# %% [markdown]
# ## Evaluation Metrics: N-gram Similarity
# 
# BLEU and ROUGE scores comparing generated vs ground truth JSON.

# %%
from tqdm.auto import tqdm
def json_to_canonical_string(json_obj: Dict) -> str:
    """Convert JSON to canonical string representation for comparison."""
    # Remove reasoning field if present (not in ground truth)
    if 'reasoning' in json_obj:
        json_obj = {k: v for k, v in json_obj.items() if k != 'reasoning'}
    
    # Sort keys and format consistently
    return json.dumps(json_obj, sort_keys=True, indent=2)


def evaluate_ngram_similarity(results: List[EvaluationResult]) -> Dict[str, Dict]:
    """
    Evaluate n-gram similarity using BLEU and ROUGE.
    
    Args:
        results: List of evaluation results
        
    Returns:
        Dict of method_name -> n-gram metrics
    """
    metrics_by_method = defaultdict(lambda: {
        'image_path': [],
        'bleu_scores': [],
        'bleu_4_scores': [],
        'rouge_scores': []
    })
    
    for result in tqdm(results):
        if not result.success or not result.generated or not result.ground_truth:
            continue
        
        method = result.method_name
        
        # Clean both GT and generated JSON to ensure fair comparison
        cleaned_gt = clean_json_fields(result.ground_truth)
        cleaned_gen = clean_json_fields(result.generated)
        
        # Convert to canonical strings
        gt_str = json_to_canonical_string(cleaned_gt)
        gen_str = json_to_canonical_string(cleaned_gen)
        
        try:
            # Tokenize
            gt_tokens = word_tokenize(gt_str.lower())
            gen_tokens = word_tokenize(gen_str.lower())
            
            # BLEU score
            # For sentence-level BLEU, use weights for different n-grams
            bleu_1 = sentence_bleu([gt_tokens], gen_tokens, weights=(1, 0, 0, 0))
            bleu_2 = sentence_bleu([gt_tokens], gen_tokens, weights=(0.5, 0.5, 0, 0))
            bleu_4 = sentence_bleu([gt_tokens], gen_tokens, weights=(0.25, 0.25, 0.25, 0.25))
            metrics_by_method[method]['bleu_4_scores'].append(bleu_4)
            metrics_by_method[method]['bleu_scores'].append({
                'bleu-1': bleu_1,
                'bleu-2': bleu_2,
                'bleu-4': bleu_4
            })
            metrics_by_method[method]['image_path'].append(result.image_path.name)
            
        except Exception as e:
            print(f"Error calculating BLEU for {method}: {e}")
        
        # ROUGE score using rouge_score library
        if rouge_metric:
            try:
                # rouge_score uses score() method, not compute()
                rouge_results = rouge_metric.score(gt_str, gen_str)
                
                metrics_by_method[method]['rouge_scores'].append({
                    'rouge-1': rouge_results['rouge1'].fmeasure,
                    'rouge-2': rouge_results['rouge2'].fmeasure,
                    'rouge-L': rouge_results['rougeL'].fmeasure
                })
            except Exception as e:
                print(f"Error calculating ROUGE for {method}: {e}")
    
    # Calculate averages
    summary = {}
    for method, metrics in metrics_by_method.items():
        if metrics['bleu_scores']:
            avg_bleu = {
                'bleu-1': np.mean([s['bleu-1'] for s in metrics['bleu_scores']]),
                'bleu-2': np.mean([s['bleu-2'] for s in metrics['bleu_scores']]),
                'bleu-4': np.mean([s['bleu-4'] for s in metrics['bleu_scores']])
            }
        else:
            avg_bleu = {'bleu-1': 0, 'bleu-2': 0, 'bleu-4': 0}
        
        if metrics['rouge_scores']:
            avg_rouge = {
                'rouge-1': np.mean([s['rouge-1'] for s in metrics['rouge_scores']]),
                'rouge-2': np.mean([s['rouge-2'] for s in metrics['rouge_scores']]),
                'rouge-L': np.mean([s['rouge-L'] for s in metrics['rouge_scores']])
            }
        else:
            avg_rouge = {'rouge-1': 0, 'rouge-2': 0, 'rouge-L': 0}
        
        summary[method] = {
            **avg_bleu,
            **avg_rouge,
            'n_evaluated': len(metrics['bleu_scores'])
        }
    
    return summary, metrics_by_method

import numpy as np
from concurrent.futures import ProcessPoolExecutor
from typing import List, Dict, Tuple
from collections import defaultdict
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from tqdm import tqdm

def _worker_calculate_metrics(item: Tuple[str, str, str, str]) -> Dict:
    """Helper for parallel execution to calculate metrics for one result."""
    method, image_path, gt_str, gen_str = item
    smoothie = SmoothingFunction().method1
    
    try:
        # Lowercase once
        gt_lower = gt_str.lower()
        gen_lower = gen_str.lower()
        
        # Tokenize once
        gt_tokens = gt_lower.split()  # Faster than word_tokenize for JSON strings
        gen_tokens = gen_lower.split()
        
        # BLEU - Calculate all at once using specific weights
        # We reuse the tokens to avoid redundant work
        b1 = sentence_bleu([gt_tokens], gen_tokens, weights=(1, 0, 0, 0), smoothing_function=smoothie)
        b2 = sentence_bleu([gt_tokens], gen_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
        b4 = sentence_bleu([gt_tokens], gen_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
        
        # ROUGE
        r_scores = {}
        if rouge_metric:
            r = rouge_metric.score(gt_str, gen_str)
            r_scores = {
                'rouge-1': r['rouge1'].fmeasure,
                'rouge-2': r['rouge2'].fmeasure,
                'rouge-L': r['rougeL'].fmeasure
            }
            
        return {
            'method': method,
            'image_path': image_path, 
            'bleu-1': b1, 'bleu-2': b2, 'bleu-4': b4,
            **r_scores
        }
    except Exception as e:
        print(f"❌ N-gram calculation error for {image_path} ({method}): {type(e).__name__}: {str(e)}")
        return None

def evaluate_ngram_similarity_fast(results: List[EvaluationResult], max_workers=None) -> Tuple[Dict, Dict]:
    """Faster multi-core implementation of n-gram similarity evaluation."""
    
    # Pre-filter and prepare data for workers to minimize overhead
    tasks = [
        (r.method_name, r.image_path.name, json_to_canonical_string(r.ground_truth), json_to_canonical_string(r.generated))
        for r in results if r.success and r.generated and r.ground_truth
    ]
    
    metrics_by_method = defaultdict(lambda: {
        'bleu_scores': [], 'bleu_4_scores': [], 'rouge_scores': [], 'image_path': []
    })

    # Parallel Processing
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        computed_results = list(tqdm(executor.map(_worker_calculate_metrics, tasks), 
                                    total=len(tasks), desc="Calculating n-grams"))

    # Aggregation
    for res in computed_results:
        if res is None: continue
        
        m = res['method']
        metrics_by_method[m]['bleu_4_scores'].append(res['bleu-4'])
        metrics_by_method[m]['bleu_scores'].append({
            'bleu-1': res['bleu-1'], 'bleu-2': res['bleu-2'], 'bleu-4': res['bleu-4']
        })
        if 'rouge-1' in res:
            metrics_by_method[m]['rouge_scores'].append({
                'rouge-1': res['rouge-1'], 'rouge-2': res['rouge-2'], 'rouge-L': res['rouge-L']
            })

        metrics_by_method[m]['image_path'].append(res['image_path'])

    # Summary calculation (Vectorized with NumPy)
    summary = {}
    for method, metrics in metrics_by_method.items():
        b_vals = metrics['bleu_scores']
        r_vals = metrics['rouge_scores']
        
        summary[method] = {
            'bleu-1': np.mean([x['bleu-1'] for x in b_vals]) if b_vals else 0,
            'bleu-2': np.mean([x['bleu-2'] for x in b_vals]) if b_vals else 0,
            'bleu-4': np.mean([x['bleu-4'] for x in b_vals]) if b_vals else 0,
            'rouge-1': np.mean([x['rouge-1'] for x in r_vals]) if r_vals else 0,
            'rouge-2': np.mean([x['rouge-2'] for x in r_vals]) if r_vals else 0,
            'rouge-L': np.mean([x['rouge-L'] for x in r_vals]) if r_vals else 0,
            'n_evaluated': len(b_vals)
        }
        
    return summary, metrics_by_method

print("✓ N-gram similarity evaluation ready")

# %% [markdown]
# ## Evaluation Metrics: Biophysical Accuracy
# 
# Parameter-level accuracy: DAP error, plant count, location RMSE, parameter MAE/sMAPE.

# %%
# (safe_extract_nested is now imported from scripts/prompt_generation.py)


def extract_all_plants(data):
    """Extract all plants from field.plots structure (handles both old and new formats)"""
    # New format: field.plots[].plants
    plots = safe_extract_nested(data, ['field', 'plots'])
    if plots and isinstance(plots, list):
        all_plants = []
        for plot in plots:
            if isinstance(plot, dict):
                plants = plot.get('plants', [])
                if isinstance(plants, list):
                    all_plants.extend(plants)
        return all_plants
    # Old format fallback: field.plants
    plants = safe_extract_nested(data, ['field', 'plants'], [])
    if isinstance(plants, list):
        return plants
    return []



# (to_numeric is now imported from scripts/prompt_generation.py)


def chamfer_distance(gt_plants, gen_plants):
    """Compute the symmetric Chamfer Distance between two sets of plant locations.

    Chamfer Distance = mean(min_dist from each GT plant to nearest Gen plant)
                     + mean(min_dist from each Gen plant to nearest GT plant)
    This is symmetric and penalises both missing and spurious plants.

    Args:
        gt_plants:  list of dicts with 'x','y' keys (ground-truth plants)
        gen_plants: list of dicts with 'x','y' keys (generated plants)

    Returns:
        float or None: Chamfer Distance (same units as x/y coordinates), or None if inputs are invalid.
    """
    import numpy as np
    try:
        from scipy.spatial import cKDTree as KDTree
    except Exception:
        KDTree = None

    if not isinstance(gt_plants, list) or not isinstance(gen_plants, list):
        return None
    if len(gt_plants) == 0 or len(gen_plants) == 0:
        return None

    try:
        gt_coords  = np.array([[float(p.get('x', 0)), float(p.get('y', 0))] for p in gt_plants])
        gen_coords = np.array([[float(p.get('x', 0)), float(p.get('y', 0))] for p in gen_plants])
    except Exception:
        return None

    def _nn_mean(src, dst):
        """Mean distance from each point in src to its nearest neighbour in dst."""
        if KDTree is not None:
            dists, _ = KDTree(dst).query(src, k=1)
            return float(np.mean(dists))
        dists = []
        for pt in src:
            d = np.sqrt(np.sum((dst - pt) ** 2, axis=1))
            dists.append(float(np.min(d)) if len(d) else float('nan'))
        valid = [x for x in dists if x == x]
        return float(np.mean(valid)) if valid else None

    d_gt2gen = _nn_mean(gt_coords, gen_coords)
    d_gen2gt = _nn_mean(gen_coords, gt_coords)
    if d_gt2gen is None or d_gen2gt is None:
        return None
    return (d_gt2gen + d_gen2gt) / 2.0

def evaluate_biophysical_accuracy(results: List[EvaluationResult]) -> Dict[str, Dict]:
    # Initialize metrics_by_method with both standard error keys and _pe keys
    metrics_by_method = defaultdict(lambda: defaultdict(list))
    error_count = 0

    for result in results:
        if not result.success or not result.generated or not result.ground_truth:
            continue
        
        try:
            method = result.method_name
            gt = result.ground_truth
            gen = result.generated

            # Helper to process numeric errors and their percentage equivalents
            def add_error_and_pe(metric_key, gt_val, gen_val):
                gt_num = to_numeric(gt_val)
                gen_num = to_numeric(gen_val)
                if gt_num is not None and gen_num is not None:
                    # Handle circular azimuth logic specifically
                    if metric_key == 'sun_azimuth_errors':
                        diff = abs(gen_num - gt_num) % 360
                        if diff > 180: diff = 360 - diff
                    else:
                        diff = abs(gen_num - gt_num)
                    
                    # Store Absolute Error
                    metrics_by_method[method][metric_key].append(diff)
                    
                    # sMAPE is meaningless for angles: use absolute error only
                    if metric_key in ('sun_azimuth_errors', 'sun_elevation_errors', 'leaf_pitch_errors'):
                        return
                    
                    # Store Percentage Error (using ssMAPE to avoid exploding values near zero)
                    # ssMAPE = |predicted - actual| / ((|actual| + |predicted|) / 2)
                    denominator = (abs(gt_num) + abs(gen_num)) / 2.0
                    if denominator > 1e-7:  # Prevent division by zero
                        metrics_by_method[method][f"{metric_key}_pe"].append(diff / denominator)
                    else:
                        # If both GT and Prediction are practically 0, error percentage is 0
                        metrics_by_method[method][f"{metric_key}_pe"].append(0.0)

            # Helper to extract all plants from nested plots structure
            def extract_all_plants(data):
                """Extract all plants from field.plots structure (handles both old and new formats)"""
                # New format: field.plots[].plants
                plots = safe_extract_nested(data, ['field', 'plots'])
                if plots and isinstance(plots, list):
                    all_plants = []
                    for plot in plots:
                        if isinstance(plot, dict):
                            plants = plot.get('plants', [])
                            if isinstance(plants, list):
                                all_plants.extend(plants)
                    return all_plants
                # Old format fallback: field.plants
                plants = safe_extract_nested(data, ['field', 'plants'], [])
                return plants if isinstance(plants, list) else []

            # 1. Field & Geometric
            # DAP: Try new format first (metadata.dap), fallback to old format (field.plant_age)
            gt_dap = safe_extract_nested(gt, ['metadata', 'dap'])
            if gt_dap is None:
                gt_dap = safe_extract_nested(gt, ['field', 'plant_age'])
            gen_dap = safe_extract_nested(gen, ['metadata', 'dap'])
            if gen_dap is None:
                gen_dap = safe_extract_nested(gen, ['field', 'plant_age'])
            add_error_and_pe('dap_errors', gt_dap, gen_dap)
            
            # Plant Count (Handling list vs int, supports both old and new formats)
            gt_p = extract_all_plants(gt)
            gen_p = extract_all_plants(gen)
            gt_c = len(gt_p) if isinstance(gt_p, list) else gt_p
            gen_c = len(gen_p) if isinstance(gen_p, list) else gen_p
            add_error_and_pe('plant_count_errors', gt_c, gen_c)

            # 2. Sun Position (new: environment.sun, old: sun_position)
            gt_sun_az = safe_extract_nested(gt, ['environment', 'sun', 'azimuth_degrees'])
            if gt_sun_az is None:
                gt_sun_az = safe_extract_nested(gt, ['sun_position', 'azimuth_degrees'])
            gen_sun_az = safe_extract_nested(gen, ['environment', 'sun', 'azimuth_degrees'])
            if gen_sun_az is None:
                gen_sun_az = safe_extract_nested(gen, ['sun_position', 'azimuth_degrees'])
            add_error_and_pe('sun_azimuth_errors', gt_sun_az, gen_sun_az)
            
            gt_sun_el = safe_extract_nested(gt, ['environment', 'sun', 'elevation_degrees'])
            if gt_sun_el is None:
                gt_sun_el = safe_extract_nested(gt, ['sun_position', 'elevation_degrees'])
            gen_sun_el = safe_extract_nested(gen, ['environment', 'sun', 'elevation_degrees'])
            if gen_sun_el is None:
                gen_sun_el = safe_extract_nested(gen, ['sun_position', 'elevation_degrees'])
            add_error_and_pe('sun_elevation_errors', gt_sun_el, gen_sun_el)

            # 2b. Soil specular (new: environment.soil, old: soil)
            gt_soil_spec = safe_extract_nested(gt, ['environment', 'soil', 'specular_exponent'])
            if gt_soil_spec is None:
                gt_soil_spec = safe_extract_nested(gt, ['soil', 'specular_exponent'])
            gen_soil_spec = safe_extract_nested(gen, ['environment', 'soil', 'specular_exponent'])
            if gen_soil_spec is None:
                gen_soil_spec = safe_extract_nested(gen, ['soil', 'specular_exponent'])
            add_error_and_pe('soil_specular_errors', gt_soil_spec, gen_soil_spec)

            # 3. Architecture & Misc - new: plant_properties.architecture, old: plantarchitecture
            gt_pitch = safe_extract_nested(gt, ['plant_properties', 'architecture', 'phytomer_parameters', 'leaf_pitch'])
            if gt_pitch is None:
                gt_pitch = safe_extract_nested(gt, ['plantarchitecture', 'phytomer_parameters', 'leaf_pitch'])
            gen_pitch = safe_extract_nested(gen, ['plant_properties', 'architecture', 'phytomer_parameters', 'leaf_pitch'])
            if gen_pitch is None:
                gen_pitch = safe_extract_nested(gen, ['plantarchitecture', 'phytomer_parameters', 'leaf_pitch'])
            add_error_and_pe('leaf_pitch_errors', gt_pitch, gen_pitch)

            gt_chloro = safe_extract_nested(gt, ['plant_properties', 'leaf_optics', 'chlorophyll_content'])
            if gt_chloro is None:
                gt_chloro = safe_extract_nested(gt, ['leafoptics', 'chlorophyll_content'])
            gen_chloro = safe_extract_nested(gen, ['plant_properties', 'leaf_optics', 'chlorophyll_content'])
            if gen_chloro is None:
                gen_chloro = safe_extract_nested(gen, ['leafoptics', 'chlorophyll_content'])
            add_error_and_pe('chlorophyll_errors', gt_chloro, gen_chloro)
            
            # (Removed: Flower probability, Camera height, HFOV - no longer in inference scope)

            # 5. Spatial – Chamfer Distance (symmetric, two-way nearest-neighbour)
            if isinstance(gt_p, list) and isinstance(gen_p, list) and gt_p and gen_p:
                cd = chamfer_distance(gt_p, gen_p)
                if cd is not None:
                    metrics_by_method[method]['location_errors'].append(cd)
                
                # Chamfer Distance is already stored in location_errors
                pass
            
            # (Removed: Plot size metrics - no longer in inference scope)

            metrics_by_method[method]['image_path'].append(result.image_path.name)
        
        except KeyError as e:
            error_count += 1
            print(f"❌ KeyError in {result.image_path.name} ({method}): Missing key {e}")
            print(f"   Available GT keys: {list(gt.keys())[:5]}...")
            print(f"   Available Gen keys: {list(gen.keys())[:5]}...")
            continue
        except TypeError as e:
            error_count += 1
            print(f"❌ TypeError in {result.image_path.name} ({method}): {str(e)}")
            continue
        except Exception as e:
            error_count += 1
            print(f"❌ Error processing {result.image_path.name} ({method}):")
            print(f"   Type: {type(e).__name__}")
            print(f"   Message: {str(e)}")
            import traceback
            print(f"   Traceback: {traceback.format_exc()[-500:]}")  # Last 500 chars
            continue
    
    if error_count > 0:
        print(f"\n⚠️  Total errors in biophysical evaluation: {error_count}")

    # Calculate summary statistics
    summary = {}
    for method, metrics in metrics_by_method.items():
        summary[method] = {}
        for metric_name, values in metrics.items():
            if metric_name.endswith('_pe') or metric_name.endswith('path') or not values:
                continue

            # Filter out None values before computing statistics
            valid_values = [v for v in values if v is not None]
            if not valid_values:
                continue
                
            # Compute MAE, RMSE, STD
            summary[method][f'{metric_name}_mae'] = np.mean(valid_values)
            summary[method][f'{metric_name}_rmse'] = np.sqrt(np.mean(np.array(valid_values)**2))
            summary[method][f'{metric_name}_std'] = np.std(valid_values)
            
            # Compute sMAPE (Symmetric Mean Absolute Percentage Error)
            pe_key = f'{metric_name}_pe'
            if pe_key in metrics and metrics[pe_key]:
                valid_pe_values = [v for v in metrics[pe_key] if v is not None]
                if valid_pe_values:
                    summary[method][f'{metric_name}_smape'] = np.mean(valid_pe_values) * 100
                else:
                    summary[method][f'{metric_name}_smape'] = np.nan
            else:
                summary[method][f'{metric_name}_smape'] = np.nan

        summary[method]['n_evaluated'] = len(metrics.get('image_path', []))

    return summary, metrics_by_method

def calculate_random_guess_baseline(results: List[EvaluationResult], metric_type: str, as_percent: bool = False) -> float:
    """
    Random Guess baseline (leave-one-out):
    
    For each GT sample i, treat it as the 'random prediction' and compute
    the mean error against all other N-1 samples. Average over all i.
    This measures: 'what error do you get if you randomly pick a sample 
    from the dataset as your prediction?'
    """
    if not results:
        return None
    
    gt_vals = []
    for res in results:
        if not res.ground_truth: continue
        gt = res.ground_truth
        
        if metric_type == 'dap':
            val = safe_extract_nested(gt, ['metadata', 'dap']) or safe_extract_nested(gt, ['field', 'plant_age'])
        elif metric_type == 'plant_count':
            plants = extract_all_plants(gt)
            val = len(plants) if isinstance(plants, list) else plants
        elif metric_type == 'location':
            val = extract_all_plants(gt)
        elif metric_type == 'sun_elevation':
            val = safe_extract_nested(gt, ['environment', 'sun', 'elevation_degrees']) or safe_extract_nested(gt, ['sun_position', 'elevation_degrees'])
        elif metric_type == 'sun_azimuth':
            val = safe_extract_nested(gt, ['environment', 'sun', 'azimuth_degrees']) or safe_extract_nested(gt, ['sun_position', 'azimuth_degrees'])
        else:
            continue
            
        if val is not None:
            gt_vals.append(val)
            
    if len(gt_vals) < 2:
        return None
    
    n = len(gt_vals)
    
    if metric_type == 'location':
        # Leave-one-out: for each sample i, compute mean CD against K random others
        rng = np.random.RandomState(42)
        max_predictions = min(n, 100)  # sample up to 100 "predictions"
        pred_indices = rng.choice(n, max_predictions, replace=False)
        max_targets = min(n - 1, 50)   # evaluate each against up to 50 targets
        
        errors = []
        for i in pred_indices:
            others = [j for j in range(n) if j != i]
            targets = rng.choice(others, min(max_targets, len(others)), replace=False)
            cds = []
            for j in targets:
                cd = chamfer_distance(gt_vals[i], gt_vals[j])
                if cd is not None:
                    cds.append(cd)
            if cds:
                errors.append(np.mean(cds))
        return np.mean(errors) if errors else None
        
    # Scalar metrics: leave-one-out via vectorized all-pairs
    gt_array = np.array([to_numeric(v) for v in gt_vals if to_numeric(v) is not None])
    if len(gt_array) < 2: return None
    
    # For each i, mean error against all j != i
    # = (1/n) * sum_i [ (1/(n-1)) * sum_{j!=i} error(i,j) ]
    # Equivalent to mean of all pairwise errors (for symmetric metrics)
    ii, jj = np.triu_indices(len(gt_array), k=1)
    vals_i = gt_array[ii]
    vals_j = gt_array[jj]
    
    if as_percent:
        diffs = np.abs(vals_i - vals_j)
        denominators = (np.abs(vals_i) + np.abs(vals_j)) / 2.0
        mask = denominators > 1e-7
        return np.mean(diffs[mask] / denominators[mask]) * 100
    else:
        if metric_type == 'sun_azimuth':
            diffs = np.abs(vals_i - vals_j) % 360
            diffs[diffs > 180] = 360 - diffs[diffs > 180]
            return np.mean(diffs)
        return np.mean(np.abs(vals_i - vals_j))

def calculate_mean_guess_baseline(results: List[EvaluationResult], metric_type: str, as_percent: bool = False) -> float:
    """
    Mean Guess baseline (MAD): predict the dataset-wide mean as a fixed value.
    
    For scalar metrics: MAE = mean(|GT_i - mean(GT)|)
    For plant location: sample mean_count plants randomly within [0,1]x[0,1],
                        compute CD against all GT configurations.
    """
    if not results:
        return None
    
    gt_vals = []
    for res in results:
        if not res.ground_truth: continue
        gt = res.ground_truth
        
        if metric_type == 'dap':
            val = safe_extract_nested(gt, ['metadata', 'dap']) or safe_extract_nested(gt, ['field', 'plant_age'])
        elif metric_type == 'plant_count':
            plants = extract_all_plants(gt)
            val = len(plants) if isinstance(plants, list) else plants
        elif metric_type == 'location':
            val = extract_all_plants(gt)
        elif metric_type == 'sun_elevation':
            val = safe_extract_nested(gt, ['environment', 'sun', 'elevation_degrees']) or safe_extract_nested(gt, ['sun_position', 'elevation_degrees'])
        elif metric_type == 'sun_azimuth':
            val = safe_extract_nested(gt, ['environment', 'sun', 'azimuth_degrees']) or safe_extract_nested(gt, ['sun_position', 'azimuth_degrees'])
        elif metric_type == 'leaf_pitch':
            val = safe_extract_nested(gt, ['plant_properties', 'architecture', 'phytomer_parameters', 'leaf_pitch']) or safe_extract_nested(gt, ['plantarchitecture', 'phytomer_parameters', 'leaf_pitch'])
        elif metric_type == 'chlorophyll':
            val = safe_extract_nested(gt, ['plant_properties', 'leaf_optics', 'chlorophyll_content']) or safe_extract_nested(gt, ['leafoptics', 'chlorophyll_content'])
        elif metric_type == 'carotenoid':
            val = safe_extract_nested(gt, ['plant_properties', 'leaf_optics', 'carotenoid_content']) or safe_extract_nested(gt, ['leafoptics', 'carotenoid_content'])
        elif metric_type == 'anthocyanin':
            val = safe_extract_nested(gt, ['plant_properties', 'leaf_optics', 'anthocyan_content']) or safe_extract_nested(gt, ['leafoptics', 'anthocyan_content'])
        elif metric_type == 'water_mass':
            val = safe_extract_nested(gt, ['plant_properties', 'leaf_optics', 'water_mass']) or safe_extract_nested(gt, ['leafoptics', 'water_mass'])
            if val is not None: val = float(val) * 1e3
        elif metric_type == 'dry_mass':
            val = safe_extract_nested(gt, ['plant_properties', 'leaf_optics', 'dry_mass']) or safe_extract_nested(gt, ['leafoptics', 'dry_mass'])
            if val is not None: val = float(val) * 1e3
        elif metric_type == 'number_layers':
            val = safe_extract_nested(gt, ['plant_properties', 'leaf_optics', 'number_layers']) or safe_extract_nested(gt, ['leafoptics', 'number_layers'])
        else:
            continue
        if val is not None:
            gt_vals.append(val)
    
    if len(gt_vals) < 2:
        return None
    
    if metric_type == 'location':
        # Mean guess for location: sample mean_count plants randomly
        rng = np.random.RandomState(42)
        counts = [len(p) for p in gt_vals if isinstance(p, list)]
        avg_count = int(np.round(np.mean(counts))) if counts else 0
        if avg_count == 0:
            return None
        # Find bounding box of all GT plant positions
        all_x, all_y = [], []
        for plist in gt_vals:
            if isinstance(plist, list):
                for p in plist:
                    if isinstance(p, dict):
                        all_x.append(float(p.get('x', 0)))
                        all_y.append(float(p.get('y', 0)))
        x_min, x_max = (min(all_x), max(all_x)) if all_x else (0, 1)
        y_min, y_max = (min(all_y), max(all_y)) if all_y else (0, 1)
        # Generate random plant positions within the observed bounding box
        random_plants = [{"x": float(x), "y": float(y)} 
                         for x, y in zip(rng.uniform(x_min, x_max, avg_count), rng.uniform(y_min, y_max, avg_count))]
        cds = []
        for gt_p in gt_vals:
            if gt_p:
                cd = chamfer_distance(gt_p, random_plants)
                if cd is not None:
                    cds.append(cd)
        return np.mean(cds) if cds else None
    
    # Scalar metrics: MAD = mean(|GT_i - mean(GT)|)
    gt_array = np.array([to_numeric(v) for v in gt_vals if to_numeric(v) is not None])
    if len(gt_array) < 2: return None
    
    mean_val = np.mean(gt_array)
    
    if as_percent:
        diffs = np.abs(gt_array - mean_val)
        denominators = (np.abs(gt_array) + np.abs(mean_val)) / 2.0
        mask = denominators > 1e-7
        return np.mean(diffs[mask] / denominators[mask]) * 100
    else:
        if metric_type == 'sun_azimuth':
            diffs = np.abs(gt_array - mean_val) % 360
            diffs[diffs > 180] = 360 - diffs[diffs > 180]
            return np.mean(diffs)
        return np.mean(np.abs(gt_array - mean_val))

# %%
# =============================================================================
# CONFIGURATION
# =============================================================================
def _parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--dataset", default="HELIOS_20260327")
    parser.add_argument("--force", action="store_true", help="Recompute metrics from scratch and ignore any cache.")
    parser.add_argument("--no-helios", dest="no_helios", action="store_true")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--debug", action="store_true", help="Load only the first N examples for faster debugging.")
    parser.add_argument("--debug-limit", type=int, default=100)
    parser.add_argument(
        "--cache-mode",
        choices=["auto", "load", "refresh", "off"],
        default=None,
        help="auto: use cache when available; load: prefer cache; refresh: recompute from scratch; off: never read or write cache.",
    )
    parser.add_argument("--no-cache", action="store_true", help="Alias for --cache-mode off.")

    parsed_args, _ = parser.parse_known_args()
    if parsed_args.cache_mode is None:
        parsed_args.cache_mode = "refresh" if parsed_args.force else "auto"
    if parsed_args.no_cache:
        parsed_args.cache_mode = "off"
    parsed_args.max_examples = parsed_args.debug_limit if parsed_args.debug else None
    return parsed_args


args = _parse_args()

# =============================================================================
# DATASET CONFIGURATION
# =============================================================================
# Choose which dataset to evaluate
DATASET_NAME = args.dataset  # Change this to switch datasets
# =============================================================================
# PATH CONFIGURATION
# =============================================================================
import os
import sys

# Dynamically set PROJECT_ROOT relative to this script's location
if '__file__' in globals():
    SCRIPT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    _cwd = Path.cwd()
    PROJECT_ROOT = _cwd.parent if _cwd.name == "notebooks" else _cwd
EVAL_ROOT = PROJECT_ROOT / "notebooks/evaluation_results"
DATA_ROOT = PROJECT_ROOT / "data/raw/2025_Davis"
DATA_FOLDER = DATA_ROOT / DATASET_NAME

EVAL_OUTPUT = EVAL_ROOT / DATASET_NAME
FIGURES_OUTPUT = EVAL_OUTPUT / "paper_figures"
FIGURES_OUTPUT.mkdir(parents=True, exist_ok=True)
print(f"\n{'='*80}")
print(f"DATASET CONFIGURATION")
print(f"{'='*80}")
print(f"Dataset: {DATASET_NAME}")
print(f"Data folder: {DATA_FOLDER}")
print(f"Evaluation output: {EVAL_OUTPUT}")
if args.debug:
    print(f"Debug mode: first {args.max_examples} examples per image set")
print(f"Cache mode: {args.cache_mode}")
print(f"{'='*80}\n")

# Calculate all metrics
# Option to load results from folder instead of using in-memory eval_results
LOAD_FROM_FOLDER = True  # Set to True to recalculate metrics from saved JSON files
# Default path to HELIOS simulator executable.
# Prefer the vendored `simulator/` build, fall back to the internal
# `Digital-Crops/projects/syntheticdata_generation` checkout.
_HELIOS_EXECUTABLE_CANDIDATES = [
    PROJECT_ROOT / "simulator/build_ellie/main",
    PROJECT_ROOT / "simulator/build_release/main",
    PROJECT_ROOT / "Digital-Crops/projects/syntheticdata_generation/build_ellie/main",
    PROJECT_ROOT / "Digital-Crops/projects/syntheticdata_generation/build_release/main",
]
HELIOS_EXECUTABLE = next(
    (p for p in _HELIOS_EXECUTABLE_CANDIDATES if p.exists()),
    _HELIOS_EXECUTABLE_CANDIDATES[0],
)


def _cache_file(base_dir: Path, base_name: str) -> Path:
    if args.max_examples is not None:
        return base_dir / f"{base_name}_debug_{args.max_examples}.pkl"
    return base_dir / f"{base_name}.pkl"


metrics_by_model = defaultdict(lambda: {
    'eval_results': None,
    'integrity_metrics': {},
    'integrity_summary': {},
    'ngram_metrics': {},
    'ngram_summary': {},
    'biophysical_metrics': {},
    'biophysical_summary': {},
    'helios_metrics': {},
    'helios_summary': {}
})

fast = True

def _collect_model_names_from_eval_dirs(eval_dirs: List[Path]) -> List[str]:
    """Collect model names from evaluation result directories in stable order."""
    model_names = []
    seen = set()
    excluded_dir_names = {
        "paper_figures",
        "embeddings",
        "images",
        "__pycache__",
    }

    for eval_dir in eval_dirs:
        if not eval_dir.exists():
            continue
        for child in sorted(eval_dir.iterdir()):
            if not child.is_dir():
                continue
            if child.name.startswith('.'):
                continue
            if child.name in excluded_dir_names:
                continue
            if child.name in seen:
                continue
            
            # Verification: Only include models that have at least one valid JSON result
            # (Matches DAP_XX_plot_X_X_MethodX.json pattern)
            json_results = list(child.glob("*.json"))
            if not json_results:
                continue
                
            seen.add(child.name)
            model_names.append(child.name)

    return model_names


EVAL_RESULT_DIRS = [
    EVAL_ROOT / "HELIOS_20260327",
    EVAL_ROOT / "real_ortho_20260327",
    EVAL_ROOT / "real_ortho_20260327_ablation",
]
MODEL_NAMES = _collect_model_names_from_eval_dirs(EVAL_RESULT_DIRS)
if args.models:
    MODEL_NAMES = args.models
elif not MODEL_NAMES:
    MODEL_NAMES = [
        "gemma3_4b", "gemma3_12b", "gemma3_27b",
        "qwen3-vl_4b", "qwen3-vl_8b", "qwen3-vl_32b",
        "qwen3-vl_4b_finetuned_all", "qwen3-vl_8b_finetuned_all", "qwen3-vl_32b_finetuned_all",
        #"qwen3-vl_4b_finetuned_vision", "qwen3-vl_8b_finetuned_vision", "qwen3-vl_32b_finetuned_vision",
    ]

import pickle
CACHE_FILE = _cache_file(FIGURES_OUTPUT, "metrics_cache")

def _make_picklable(d):
    """Recursively remove non-picklable objects (lambdas, functions) from a dict."""
    import types
    cleaned = {}
    for k, v in d.items():
        if k == 'eval_results':
            continue  # skip raw results — they're large and reloaded from files
        if isinstance(v, dict):
            cleaned[k] = _make_picklable(v)
        elif isinstance(v, (types.FunctionType, types.LambdaType)):
            continue  # skip lambdas
        else:
            cleaned[k] = v
    return cleaned

if args.cache_mode in {"auto", "load"} and CACHE_FILE.exists():
    print(f"\n✅ Loading cached metrics from {CACHE_FILE}")
    with open(CACHE_FILE, 'rb') as f:
        cached = pickle.load(f)
    for k, v in cached.items():
        metrics_by_model[k] = v
    print(f"   Loaded {len(cached)} models from cache")
    # Re-load eval_results from files (not cached due to lambdas/size)
    for MODEL_NAME in MODEL_NAMES:
        try:
            EVAL_OUTPUT_DIR = EVAL_OUTPUT / MODEL_NAME
            eval_results = load_results_from_folder(
                DATA_FOLDER,
                EVAL_OUTPUT_DIR,
                max_examples=args.max_examples,
            )
            metrics_by_model[MODEL_NAME]['eval_results'] = eval_results
        except Exception:
            pass
else:
    for MODEL_NAME in MODEL_NAMES:
        print("\n" + "="*80)
        print(f"PROCESSING MODEL: {MODEL_NAME}")
        print("="*80)
        
        try:
            EVAL_OUTPUT_DIR = EVAL_OUTPUT / MODEL_NAME
            eval_results = load_results_from_folder(
                DATA_FOLDER,
                EVAL_OUTPUT_DIR,
                max_examples=args.max_examples,
            )
            metrics_by_model[MODEL_NAME]['eval_results'] = eval_results

            print("\n" + "="*80)
            print("CALCULATING METRICS")
            print("="*80)

            # JSON Integrity (Python-based schema validation)
            try:
                print("\n1. Evaluating JSON integrity (schema-based)...")
                integrity_summary, integrity_metrics = evaluate_json_integrity(eval_results)
            except Exception as e:
                print(f"❌ Error in JSON integrity evaluation: {type(e).__name__}: {str(e)}")
                integrity_summary, integrity_metrics = {}, {}

            # N-gram Similarity
            try:
                print("2. Evaluating n-gram similarity...")
                if fast:
                    ngram_summary, ngram_metrics = evaluate_ngram_similarity_fast(eval_results)
                else:
                    ngram_summary, ngram_metrics = evaluate_ngram_similarity(eval_results)
            except Exception as e:
                print(f"❌ Error in n-gram evaluation: {type(e).__name__}: {str(e)}")
                ngram_summary, ngram_metrics = {}, {}

            # Biophysical Accuracy
            try:
                print("3. Evaluating biophysical accuracy...")
                biophysical_summary, biophysical_metrics = evaluate_biophysical_accuracy(eval_results)
            except Exception as e:
                print(f"❌ Error in biophysical evaluation: {type(e).__name__}: {str(e)}")
                import traceback
                traceback.print_exc()
                biophysical_summary, biophysical_metrics = {}, {}

            # HELIOS Integrity (optional - runs actual simulator validation)
            helios_metrics = {}
            helios_summary = {}
            if not args.no_helios:
                try:
                    print("4. Evaluating HELIOS integrity (dry-run validation)...")
                    helios_summary, helios_metrics = evaluate_helios_integrity(eval_results, HELIOS_EXECUTABLE, verbose=False, fast=fast)
                except Exception as e:
                    print(f"❌ Error in HELIOS integrity check: {type(e).__name__}: {str(e)}")
            else:
                print("4. Skipping HELIOS integrity check (--no-helios)")

            # Store results
            metrics_by_model[MODEL_NAME]['integrity_summary'] = integrity_summary
            metrics_by_model[MODEL_NAME]['integrity_metrics'] = integrity_metrics
            metrics_by_model[MODEL_NAME]['ngram_summary'] = ngram_summary
            metrics_by_model[MODEL_NAME]['ngram_metrics'] = ngram_metrics
            metrics_by_model[MODEL_NAME]['biophysical_summary'] = biophysical_summary
            metrics_by_model[MODEL_NAME]['biophysical_metrics'] = biophysical_metrics
            metrics_by_model[MODEL_NAME]['helios_metrics'] = helios_metrics
            metrics_by_model[MODEL_NAME]['helios_summary'] = helios_summary
        
        except Exception as e:
            print(f"\n❌ CRITICAL ERROR processing {MODEL_NAME}:")
            print(f"   Type: {type(e).__name__}")
            print(f"   Message: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    # Save cache (exclude eval_results and lambdas)
    if args.cache_mode != "off":
        print(f"\n💾 Saving metrics cache to {CACHE_FILE}")
        cache_data = {k: _make_picklable(v) for k, v in metrics_by_model.items()}
        with open(CACHE_FILE, 'wb') as f:
            pickle.dump(cache_data, f)

print("\n✓ All metrics calculated")

# %% [markdown]
# ## 🔍 Enhanced Error Handling
# 
# The evaluation pipeline now provides **detailed error messages** for debugging:
# 
# ### Error Information Includes:
# 1. **File name**: Which JSON file caused the error
# 2. **Method name**: Which evaluation method was being tested
# 3. **Error type**: `JSONDecodeError`, `KeyError`, `TypeError`, etc.
# 4. **Error location**: Line and column number for JSON parse errors
# 5. **Available keys**: Shows what keys exist in the problematic JSON
# 6. **Full traceback**: For unexpected errors
# 
# ### Example Error Output:
# ```
# ❌ JSON Parse Error in dap_10_plot_1_14_0000_Method3_+FewshotJSON.json:
#    Location: Line 45, Column 12
#    Error: Expecting ',' delimiter
# 
# ❌ KeyError in dap_50_plot_2_3_0000_Method4_+FewshotImages.json: 'metadata'
#    Available GT keys: ['field', 'sun_position', 'leafoptics', ...]
#    Available Gen keys: ['reasoning', 'field', 'environment', ...]
# ```
# 
# ### Error Recovery:
# - Individual file errors are **caught and logged** without stopping the entire evaluation
# - Summary statistics show total error counts per evaluation stage
# - Failed evaluations are skipped, successful ones continue

# %%
def diagnose_json_file(json_file_path: Path):
    """
    Detailed diagnosis tool for problematic JSON files.
    Shows exactly what's wrong and where.
    """
    print(f"\n{'='*80}")
    print(f"🔍 DIAGNOSING: {json_file_path.name}")
    print(f"{'='*80}\n")
    
    # Check if file exists
    if not json_file_path.exists():
        print(f"❌ File does not exist: {json_file_path}")
        return
    
    # Try to read raw content
    try:
        with open(json_file_path, 'r') as f:
            raw_content = f.read()
        print(f"✓ File size: {len(raw_content)} bytes")
        print(f"✓ First 200 chars: {raw_content[:200]}...")
    except Exception as e:
        print(f"❌ Cannot read file: {type(e).__name__}: {str(e)}")
        return
    
    # Try to parse JSON
    try:
        with open(json_file_path, 'r') as f:
            data = json.load(f)
        print(f"✓ JSON is valid!")
        print(f"✓ Top-level keys: {list(data.keys())}")
        
        # Check structure
        for key in data.keys():
            val = data[key]
            if isinstance(val, dict):
                print(f"  - {key}: dict with {len(val)} keys")
            elif isinstance(val, list):
                print(f"  - {key}: list with {len(val)} items")
            else:
                print(f"  - {key}: {type(val).__name__}")
        
    except json.JSONDecodeError as e:
        print(f"\n❌ JSON PARSE ERROR:")
        print(f"   Line: {e.lineno}")
        print(f"   Column: {e.colno}")
        print(f"   Error: {e.msg}")
        
        # Show context around error
        lines = raw_content.split('\n')
        if e.lineno <= len(lines):
            start = max(0, e.lineno - 3)
            end = min(len(lines), e.lineno + 2)
            print(f"\n   Context:")
            for i in range(start, end):
                marker = " >>> " if i == e.lineno - 1 else "     "
                print(f"{marker}Line {i+1}: {lines[i][:100]}")
    
    except Exception as e:
        print(f"\n❌ Unexpected error: {type(e).__name__}: {str(e)}")
    
    print(f"\n{'='*80}\n")

# Example usage:
# diagnose_json_file(Path("path/to/problematic/file.json"))

# %% [markdown]
# ## Generate Comparison Table and Visualizations
# 
# Aggregate all metrics into comparison table with plots.

# %%
def generate_comparison_table(integrity_metrics: dict, ngram_metrics: dict, biophysical_metrics: dict, results: list, helios_metrics: dict = None) -> pd.DataFrame:
    """Build a comparison DataFrame from precomputed metric dictionaries and eval results.

    Returns a pandas DataFrame with one row per method and commonly-used columns consumed
    by the plotting functions in this notebook.
    """
    import numpy as np
    methods = sorted(set(r.method_name for r in results))
    data = []
    for method in methods:
        row = {"Method": method}
        method_results = [r for r in results if r.method_name == method]
        total = len(method_results)
        api_errors = sum(1 for r in method_results if getattr(r, 'error_type', None) == 'api_error')
        json_parsing_errors = sum(1 for r in method_results if getattr(r, 'error_type', None) == 'json_parsing_error')
        successful = sum(1 for r in method_results if getattr(r, 'success', False))
        row['API_Error_Rate'] = f"{(api_errors / total):.2%}" if total > 0 else 'N/A'
        row['JSON_Parsing_Error_Rate'] = f"{(json_parsing_errors / total):.2%}" if total > 0 else 'N/A'
        row['Success_Rate'] = f"{(successful / total):.2%}" if total > 0 else 'N/A'

        if method in integrity_metrics:
            im = integrity_metrics[method]
            row['Syntax_Error_Rate'] = f"{im.get('syntax_error_rate', 0):.2%}"
            row['Key_Completeness'] = f"{im.get('avg_nested_key_completeness', im.get('top_level_key_completeness', 0)):.2%}"
        else:
            row['Syntax_Error_Rate'] = 'N/A'
            row['Key_Completeness'] = 'N/A'

        if helios_metrics is not None:
            if method in helios_metrics:
                hm = helios_metrics[method]
                row['HELIOS_Pass_Rate'] = f"{hm.get('helios_pass_rate', 0):.2%}"
            else:
                row['HELIOS_Pass_Rate'] = 'N/A'

        if method in ngram_metrics:
            nm = ngram_metrics[method]
            bleu_value = None
            for k in ['bleu-4', 'bleu_4', 'bleu', 'BLEU-4']:
                if k in nm:
                    try:
                        bleu_value = float(nm[k]) if not isinstance(nm[k], dict) else float(nm[k].get('value', nm[k].get('score', float('nan'))))
                        break
                    except Exception:
                        pass
            row['BLEU-4'] = f"{bleu_value:.3f}" if bleu_value is not None else 'N/A'
            # ROUGE-L
            rv = nm.get('rouge-L', nm.get('rouge_l', nm.get('ROUGE-L', None)))
            try:
                if isinstance(rv, dict):
                    rvv = rv.get('value', rv.get('score', None))
                    row['ROUGE-L'] = f"{float(rvv):.3f}"
                else:
                    row['ROUGE-L'] = f"{float(rv):.3f}"
            except Exception:
                row['ROUGE-L'] = 'N/A'
        else:
            row['BLEU-4'] = 'N/A'
            row['ROUGE-L'] = 'N/A'

        if method in biophysical_metrics:
            bm = biophysical_metrics[method]
            row['DAP_MAE'] = f"{bm.get('dap_errors_mae', float('nan')):.2f}"
            row['PlantCount_MAE'] = f"{bm.get('plant_count_errors_mae', float('nan')):.2f}"
            row['Location_CD'] = f"{bm.get('location_errors_mae', float('nan')):.3f}"
            row['SunEl_MAE'] = f"{bm.get('sun_elevation_errors_mae', float('nan')):.1f}"
            row['SunAz_MAE'] = f"{bm.get('sun_azimuth_errors_mae', float('nan')):.1f}"
            row['LeafPitch_MAE'] = f"{bm.get('leaf_pitch_errors_mae', float('nan')):.1f}"
            row['Chloro_MAE'] = f"{bm.get('chlorophyll_errors_mae', float('nan')):.2f}"
        else:
            for k in ['DAP_MAE','PlantCount_MAE','Location_CD','SunEl_MAE','SunAz_MAE','LeafPitch_MAE','Chloro_MAE']:
                row[k] = 'N/A'

        data.append(row)
    df = pd.DataFrame(data)
    return df


# Generate comparison table
print("\n" + "="*80)
print("GENERATING COMPARISON TABLE")
print("="*80)

for MODEL_NAME in MODEL_NAMES:
    EVAL_OUTPUT_DIR = EVAL_OUTPUT / MODEL_NAME
    # Check exists
    if not os.path.exists(EVAL_OUTPUT_DIR):
        continue

    comparison_df = generate_comparison_table(
        integrity_metrics=metrics_by_model[MODEL_NAME]['integrity_summary'],
        ngram_metrics=metrics_by_model[MODEL_NAME]['ngram_summary'],
        biophysical_metrics=metrics_by_model[MODEL_NAME]['biophysical_summary'],
        results=metrics_by_model[MODEL_NAME]['eval_results'],
        helios_metrics=metrics_by_model[MODEL_NAME]["helios_summary"]
    )

    # Display table
    print("\n" + "="*80)
    print("PROMPTING METHOD COMPARISON RESULTS")
    print("="*80)
    print(comparison_df.to_string(index=False))

    # Save as CSV
    csv_path = EVAL_OUTPUT_DIR / "comparison_table.csv"
    comparison_df.to_csv(csv_path, index=False)
    print(f"\n✓ Saved CSV: {csv_path}")

    # Save as markdown
    md_path = EVAL_OUTPUT_DIR / "comparison_table.md"
    with open(md_path, 'w') as f:
        f.write("# Prompting Method Comparison: HELIOS Params.json Generation\n\n")
        f.write(comparison_df.to_markdown(index=False))
        f.write("\n\n## Metrics Explanation\n\n")
        f.write("- **Syntax_Error_Rate**: Percentage of responses with invalid JSON\n")
        f.write("- **Key_Completeness**: Percentage of required keys present\n")
        if any(metrics_by_model[m].get('helios_metrics') for m in MODEL_NAMES if m in metrics_by_model):
            f.write("- **HELIOS_Pass_Rate**: Percentage of JSON files that pass HELIOS simulator validation\n")
        f.write("- **BLEU-4**: N-gram similarity score (0-1, higher is better)\n")
        f.write("- **ROUGE-L**: Longest common subsequence similarity (0-1, higher is better)\n")
        f.write("- **DAP_MAE**: Mean absolute error for days after planting\n")
        f.write("- **PlantCount_MAE**: Mean absolute error for plant count\n")
        f.write("- **Location_RMSE**: Root mean square error for plant positions (meters)\n")
        f.write("- **SunEl_MAE**: Mean absolute error for sun elevation (degrees)\n")
        f.write("- **LeafPitch_MAE**: Mean absolute error for leaf pitch angle (degrees)\n")
        f.write("- **Avg_Time_s**: Average inference time per image (seconds)\n")
    print(f"✓ Saved Markdown: {md_path}")

# %%
import re
import numpy as np
import pandas as pd

METHOD_ORDER = [
    "Method1_Baseline",
    "Method2_+Schema",
    "Method3_+FewshotJSON",
    "Method4_+FewshotImages",
    "Method5_+Grounding",
]

def _parse_model_meta(model_name: str):
    name = model_name.lower()
    if "gemma" in name:
        family = "Gemma3"
    elif "qwen3-vl" in name:
        family = "Qwen3-VL"
    elif "qwen3.5" in name:
        family = "Qwen3.5"
    else:
        family = "Other"
    m = re.search(r"(\d+)b", name)
    param_num = int(m.group(1)) if m else 999
    param_label = f"{param_num}B" if m else model_name
    return family, param_num, param_label

def _safe_get(d: dict, keys, default=np.nan):
    for k in keys:
        if k in d:
            return d[k]
    return default

def build_paper_table(metrics_by_model: dict, model_names: list) -> pd.DataFrame:
    rows = []

    for model in model_names:
        family, param_num, param_label = _parse_model_meta(model)

        integrity = metrics_by_model[model].get("integrity_summary", {})
        ngram = metrics_by_model[model].get("ngram_summary", {})
        bio = metrics_by_model[model].get("biophysical_summary", {})

        # methods: 고정 순서 우선, 없으면 동적으로 추가
        methods = list(dict.fromkeys(METHOD_ORDER + list(integrity.keys()) + list(ngram.keys()) + list(bio.keys())))

        for method in methods:
            im = integrity.get(method, {})
            nm = ngram.get(method, {})
            bm = bio.get(method, {})

            key_comp = _safe_get(im, ["avg_nested_key_completeness", "avg_top_level_completeness"], np.nan)
            key_missing_rate = (1 - key_comp) if pd.notna(key_comp) else np.nan

            row = {
                "ModelFamily": family,
                "ParamNum": param_num,
                "Params": param_label,
                "Method": method,

                ("NLP Performance", "JSON Error Rate"): im.get("syntax_error_rate", np.nan),
                ("NLP Performance", "Key Missing Rate"): key_missing_rate,
                ("NLP Performance", "BLEU-4"): _safe_get(nm, ["bleu-4", "bleu_4", "BLEU-4"], np.nan),

                # Geometric (sMAPE)
                ("Geometric", "DAP sMAPE"): _safe_get(bm, ["dap_errors_smape", "dap_errors_mae"], np.nan),
                ("Geometric", "Plant Count sMAPE"): _safe_get(bm, ["plant_count_errors_smape", "plant_count_errors_mae"], np.nan),
                ("Geometric", "Plant Location CD"): _safe_get(bm, ["location_errors_mae", "location_errors"], np.nan),
                ("Geometric", "Sun Elevation sMAPE"): _safe_get(bm, ["sun_elevation_errors_smape", "sun_elevation_errors_mae"], np.nan),
                ("Geometric", "Sun Azimuth sMAPE"): _safe_get(bm, ["sun_azimuth_errors_smape", "sun_azimuth_errors_mae"], np.nan),

                # Biophysical parameters: leaf pitch and chlorophyll only
                ("Biophysical (Leaf Pitch + Chlorophyll)", "Leaf Pitch sMAPE"): _safe_get(bm, ["leaf_pitch_errors_smape", "leaf_pitch_errors_mae"], np.nan),
                ("Biophysical (Leaf Pitch + Chlorophyll)", "Chlorophyll sMAPE"): _safe_get(bm, ["chlorophyll_errors_smape", "chlorophyll_errors_mae"], np.nan),
            }
            rows.append(row)

    df = pd.DataFrame(rows)

    # 정렬: Family -> Params -> Method
    family_order = {"Gemma": 0, "Qwen": 1, "Other": 2}
    method_order = {m: i for i, m in enumerate(METHOD_ORDER)}
    df["FamilyOrder"] = df["ModelFamily"].map(family_order).fillna(99).astype(int)
    df["MethodOrder"] = df["Method"].map(method_order).fillna(99).astype(int)

    metric_cols = [c for c in df.columns if isinstance(c, tuple)]
    df = df.sort_values(["FamilyOrder", "ParamNum", "MethodOrder"]).drop(columns=["FamilyOrder", "ParamNum", "MethodOrder"])
    df = df.set_index(["ModelFamily", "Params", "Method"])

    # 컬럼 MultiIndex 강제
    df.columns = pd.MultiIndex.from_tuples(metric_cols)

    return df

def format_paper_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # 비율 컬럼 %
    for col in [("NLP Performance", "JSON Error Rate"), ("NLP Performance", "Key Missing Rate")]:
        out[col] = out[col].apply(lambda x: f"{x*100:.1f}%" if pd.notna(x) else "N/A")

    # BLEU
    out[("NLP Performance", "BLEU-4")] = out[("NLP Performance", "BLEU-4")].apply(
        lambda x: f"{x:.3f}" if pd.notna(x) else "N/A"
    )

    # 나머지 수치 포맷
    for c in out.columns:
        if c in [("NLP Performance", "JSON Error Rate"), ("NLP Performance", "Key Missing Rate"), ("NLP Performance", "BLEU-4")]:
            continue
        out[c] = out[c].apply(lambda x: f"{x:.3f}" if pd.notna(x) else "N/A")

    return out

# 실행
paper_df_raw = build_paper_table(metrics_by_model, MODEL_NAMES)
paper_df = format_paper_table(paper_df_raw)

print(paper_df)

# 저장
csv_path = FIGURES_OUTPUT / "paper_comparison_table_multiindex.csv"
tex_path = FIGURES_OUTPUT / "paper_comparison_table_multiindex.tex"

paper_df.to_csv(csv_path)
with open(tex_path, "w") as f:
    f.write(paper_df.to_latex(multicolumn=True, multirow=True, escape=False))

print(f"✓ Saved CSV: {csv_path}")
print(f"✓ Saved LaTeX: {tex_path}")

# %%
import matplotlib.pyplot as plt
import numpy as np

def plot_metric_with_ci(metrics_by_method, metric_name, ax, binary=True, title=None, color='coral', ylabel=None, units=None):
    methods = list(metrics_by_method.keys())
    methods.sort()
    means = []
    errors = []

    for method in methods:
        list_data = metrics_by_method.get(method, {}).get(metric_name, [])
        data = np.array([x for x in list_data if x is not None], dtype=float)
        # Remove NaNs or Inf if any exist in sMAPE calculations
        data = data[np.isfinite(data)]
        n = len(data)
        if n == 0:
            means.append(0); errors.append(0)
            continue
            
        mean_val = np.mean(data)
        if binary:
            se = np.sqrt(mean_val * (1 - mean_val) / n)
        else:
            std_val = np.std(data, ddof=1) if n > 1 else 0
            se = std_val / np.sqrt(n)
        moe = 1.96 * se
        
        if units == '%':
            means.append(mean_val * 100); errors.append(moe * 100)
        else:
            means.append(mean_val); errors.append(moe)

    bars = ax.bar(methods, means, yerr=errors, color=color, alpha=0.8,
                  capsize=5, error_kw={'elinewidth': 1.2, 'ecolor': 'black'})

    ax.set_title(title if title else f'{metric_name}', fontsize=11, fontweight='semibold')
    if ylabel: ax.set_ylabel(ylabel, fontsize=9)
    
    if means:
        max_val = max([m + e for m, e in zip(means, errors)])
        ax.set_ylim(0, max(100, max_val * 1.2) if max_val > 80 else max_val * 1.4)

    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=0, ha='center', fontsize=8)
    ax.grid(axis='y', linestyle='--', alpha=0.3)

    for i, bar in enumerate(bars):
        mean_height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() * 0.45, mean_height,
              f'{mean_height:.1f}{units}' if units else f'{mean_height:.1f}', 
              ha='right', va='bottom', fontsize=8, fontweight='bold', color='black', rotation=45)

def plot_comparison_charts_from_rawdata(integrity_metrics: dict, ngram_metrics: dict, biophysical_metrics: dict, model_name: str = ""):
    # Set rows: 1(Integrity) + 2(Geometric MAE) + 2(Biophysical MAE) + 4(sMAPE Sections) = approx 11-12 rows
    # Here, we'll create a comprehensive visualization
    n_cols = 3
    n_rows = 8 
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(21, 4 * n_rows))
    
    fig.suptitle(f'Prompting Method Comparison: MAE vs sMAPE Analysis ({model_name} model)', 
                 fontsize=22, fontweight='bold', y=0.99)

    def add_section_header(y_pos, text, draw_line=True):
        if draw_line:
            line = plt.Line2D([0.05, 0.95], [y_pos+0.01, y_pos+0.01], transform=fig.transFigure, color="black", lw=1.5, ls='--')
            fig.add_artist(line)
        fig.text(0.5, y_pos, text, ha='center', fontsize=18, fontweight='bold', 
                 bbox=dict(facecolor='white', alpha=0.9, edgecolor='none'))

    # --- SECTION 1: JSON & NLP ---
    add_section_header(0.95, "1. JSON & NLP Evaluation Metrics", draw_line=False)
    plot_metric_with_ci(integrity_metrics, 'syntax_errors', axes[0, 0], binary=True, title='Syntax Error Rate', color='coral', units="%", ylabel='Error Rate (%)')
    plot_metric_with_ci(integrity_metrics, 'nested_key_missing_rate', axes[0, 1], binary=False, title='Key Missing Rate', color='lightblue', units="%", ylabel='Missing Rate (%)')
    plot_metric_with_ci(ngram_metrics, 'bleu_4_scores', axes[0, 2], binary=False, title='NLP BLEU-4 Score', color='skyblue', ylabel='Score')

    # --- SECTION 2: Geometric MAE ---
    add_section_header(0.84, "2. Geometric Parameters (MAE)")
    plot_metric_with_ci(biophysical_metrics, 'dap_errors', axes[1, 0], binary=False, title='DAP MAE', color='orange', ylabel='Days')
    plot_metric_with_ci(biophysical_metrics, 'location_errors', axes[1, 1], binary=False, title='Plant Location CD', color='mediumpurple', ylabel='CD [m]')
    plot_metric_with_ci(biophysical_metrics, 'plant_count_errors', axes[1, 2], binary=False, title='Plant Count MAE', color='gold', ylabel='Count')
    
    plot_metric_with_ci(biophysical_metrics, 'sun_elevation_errors', axes[2, 0], binary=False, title='Sun Elevation MAE', color='mediumseagreen', ylabel='Degrees')
    plot_metric_with_ci(biophysical_metrics, 'sun_azimuth_errors', axes[2, 1], binary=False, title='Sun Azimuth MAE', color='steelblue', ylabel='Degrees')
    plot_metric_with_ci(biophysical_metrics, 'leaf_pitch_errors', axes[2, 2], binary=False, title='Leaf Pitch MAE', color='indianred', ylabel='Degrees')

    # --- SECTION 3: Biophysical MAE ---
    add_section_header(0.72, "3. Biophysical Parameters (MAE)")
    plot_metric_with_ci(biophysical_metrics, 'chlorophyll_errors', axes[3, 0], binary=False, title='Chlorophyll MAE', color='forestgreen', ylabel='MAE (μg/cm²)', units=' μg/cm²')

    # --- SECTION 4: sMAPE Analysis (Relative Errors) ---
    add_section_header(0.37, "4. Relative Error Analysis (sMAPE %)")
    # Assuming your metrics dict has keys with '_smape' suffix
    plot_metric_with_ci(biophysical_metrics, 'dap_errors_pe', axes[5, 0], binary=False, title='DAP sMAPE', color='orange', ylabel='sMAPE (%)', units='%')
    plot_metric_with_ci(biophysical_metrics, 'plant_count_errors_pe', axes[5, 1], binary=False, title='Plant Count sMAPE', color='gold', ylabel='sMAPE (%)', units='%')
    plot_metric_with_ci(biophysical_metrics, 'leaf_pitch_errors_pe', axes[5, 2], binary=False, title='Leaf Pitch sMAPE', color='indianred', ylabel='sMAPE (%)', units='%')

    plot_metric_with_ci(biophysical_metrics, 'chlorophyll_errors_pe', axes[6, 0], binary=False, title='Chlorophyll sMAPE', color='forestgreen', ylabel='sMAPE (%)', units='%')

    # Cleanup unused axes
    for ax in [axes[3, 1], axes[3, 2], axes[4, 0], axes[4, 1], axes[4, 2], axes[6, 1], axes[6, 2], axes[7, 0], axes[7, 1], axes[7, 2]]:
        ax.axis('off')

    # Footnotes
    fig.text(0.05, 0.01, "* Grounding Parameters: DAP, Plant Count, and Plant Locations", ha='left', fontsize=12, fontweight='bold', color='darkblue')
    fig.text(0.95, 0.01, "* Error bars indicate 95% Confidence Intervals", ha='right', fontsize=12, style='italic')

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    fig.subplots_adjust(hspace=1.5) 

# %%
if 0:
    print("✓ Comparison table and visualization functions ready")
    # Generate visualizations
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)
    for MODEL_NAME in MODEL_NAMES:
        EVAL_OUTPUT_DIR = EVAL_OUTPUT / MODEL_NAME
        plot_comparison_charts_from_rawdata(    
            integrity_metrics=metrics_by_model[MODEL_NAME]["integrity_metrics"],
            ngram_metrics=metrics_by_model[MODEL_NAME]["ngram_metrics"],
            biophysical_metrics=metrics_by_model[MODEL_NAME]["biophysical_metrics"],
            model_name=MODEL_NAME)

# %%
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
import matplotlib.ticker as ticker
import scipy.stats as stats
import itertools

def _compute_cld_for_groups(groups_dict, alpha=0.05, lower_is_better=True):
    """
    Computes Compact Letter Display (CLD) for a dictionary of {group_name: data_array}.
    Returns a dict {group_name: letter_string}.
    """
    cleaned = {}
    for k, v in groups_dict.items():
        arr = np.array(v, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) > 0:
            cleaned[k] = arr

    keys = list(cleaned.keys())
    if len(keys) < 2:
        return {k: 'a' for k in groups_dict.keys()}

    try:
        stat, p_kw = stats.kruskal(*[cleaned[k] for k in keys])
        if p_kw >= alpha:
            return {k: 'a' for k in groups_dict.keys()}
    except Exception:
        return {k: 'a' for k in groups_dict.keys()}

    n_comp = len(keys) * (len(keys) - 1) / 2
    bonferroni_alpha = alpha / n_comp if n_comp > 0 else alpha

    def is_diff(k1, k2):
        if len(cleaned[k1]) == 0 or len(cleaned[k2]) == 0: return False
        try:
            _, p_mw = stats.mannwhitneyu(cleaned[k1], cleaned[k2], alternative='two-sided')
            return p_mw < bonferroni_alpha
        except Exception:
            return False

    # Sort keys: For error metrics (MAE), lower means are better -> should be 'a'
    sorted_keys = sorted(keys, key=lambda k: np.mean(cleaned[k]), reverse=not lower_is_better)
    letters = {k: set() for k in keys}
    current_char = ord('a')

    for k in sorted_keys:
        if not letters[k]:
            letter = chr(current_char)
            # handle 'z' overflow if many letters needed
            if current_char > ord('z'):
                letter = f"z{current_char-ord('z')}"
            current_char += 1
            clique = {k}
            for candidate in sorted_keys:
                if candidate == k: continue
                if not any(is_diff(candidate, member) for member in clique):
                    clique.add(candidate)
            for member in clique:
                letters[member].add(letter)

    result = {}
    for k in groups_dict.keys():
        if k in letters and letters[k]:
            result[k] = "".join(sorted(letters[k]))
        else:
            result[k] = '-'
    return result

def _get_model_display_name(model_path):
    """Utility to turn long paths or raw names into clean paper-ready labels."""
    import re as _re
    model_str = str(model_path).split('/')[-1]
    size_match = _re.search(r'(\d+b)', model_str, _re.IGNORECASE)
    size_str = size_match.group(1).upper() if size_match else ''
    
    if 'finetuned' in model_str.lower():
        # Distinguish between 'all' and 'vision' if needed, but 'LoRA FT' is generally fine
        return f'Qwen3-VL {size_str} LoRA FT'
    elif 'qwen' in model_str.lower():
        return f'Qwen3-VL {size_str}'
    elif 'gemma' in model_str.lower():
        return f'Gemma3 {size_str}'
    return model_str

def plot_metric_with_ci_multi_grouped(models, metrics_by_model, category, metric_name, ax, 
                                     binary=True, title=None, ylabel=None, units=None, model_colors=None, 
                                     compact=False, cld_mode='method'):
    """
    X-axis: Methods (5 groups)
    Bars: Grouped by Model inside each Method
    CI: 95% Confidence Interval
    cld_mode: 'global' (compares all bars), 'method' (within each prompt), 'model' (within each model)
    """
    # models = MODEL_NAMES
    # Fixed method ordering
    methods = ["Method1_Baseline", "Method2_+Schema", "Method3_+FewshotJSON", "Method4_+FewshotImages", "Method5_+Grounding"]
    
    n_models = len(models)
    n_methods = len(methods)
    
    total_group_width = 0.8
    bar_width = total_group_width / n_models
    x_base = np.arange(n_methods)

    # To store labels for statistical testing
    cld_mapping = {}

    if cld_mode == 'global':
        # Compare all bars in the entire subplot (N_methods * N_models comparisons)
        all_bar_data = {}
        for method, model in itertools.product(methods, models):
            list_data = metrics_by_model[model].get(category, {}).get(method, {}).get(metric_name, [])
            data = np.array([x for x in list_data if x is not None], dtype=float)
            all_bar_data[f"{method}_{model}"] = data[np.isfinite(data)]
        cld_mapping = _compute_cld_for_groups(all_bar_data, lower_is_better=True)

    elif cld_mode == 'method':
        # Compare models WITHIN each method group separately
        for method in methods:
            method_level_data = {}
            for model in models:
                model_metrics = metrics_by_model.get(model)
                if model_metrics is None:
                    continue
                list_data = model_metrics.get(category, {}).get(method, {}).get(metric_name, [])
                data = np.array([x for x in list_data if x is not None], dtype=float)
                method_level_data[model] = data[np.isfinite(data)]
            method_cld = _compute_cld_for_groups(method_level_data, lower_is_better=True)
            for model, letter in method_cld.items():
                cld_mapping[f"{method}_{model}"] = letter

    elif cld_mode == 'model':
        # Compare methods WITHIN each model separately
        for model in models:
            model_level_data = {}
            for method in methods:
                list_data = metrics_by_model[model].get(category, {}).get(method, {}).get(metric_name, [])
                data = np.array([x for x in list_data if x is not None], dtype=float)
                model_level_data[method] = data[np.isfinite(data)]
            model_cld = _compute_cld_for_groups(model_level_data, lower_is_better=True)
            for method, letter in model_cld.items():
                cld_mapping[f"{method}_{model}"] = letter

    for i, model in enumerate(models):
        means = []
        errors = []
        cld_letters = []
        
        for method in methods:
            # Safe data extraction even if model metrics are missing (None)
            model_metrics = metrics_by_model.get(model)
            if model_metrics is None:
                means.append(0); errors.append(0); cld_letters.append('')
                continue

            list_data = model_metrics.get(category, {}).get(method, {}).get(metric_name, [])
            data = np.array([x for x in list_data if x is not None], dtype=float)
            data = data[np.isfinite(data)]
            n = len(data)
            cld_letters.append(cld_mapping.get(f"{method}_{model}", ''))
            
            if n == 0:
                means.append(0); errors.append(0)
                continue
                
            mean_val = np.mean(data)
            # 95% CI Calculation
            if binary:
                # Bernoulli trial: 1.96 * sqrt(p(1-p)/n)
                se = np.sqrt(mean_val * (1 - mean_val) / n)
            else:
                # Continuous mean: 1.96 * (std / sqrt(n))
                std_val = np.std(data, ddof=1) if n > 1 else 0
                se = std_val / np.sqrt(n)
            moe = 1.96 * se
            
            if units == '%':
                means.append(mean_val * 100); errors.append(moe * 100)
            else:
                means.append(mean_val); errors.append(moe)

        # Positioning bars side-by-side
        offset = (i - (n_models - 1) / 2) * bar_width
        x_pos = x_base + offset
        default_color = (0.55, 0.55, 0.55)
        bar_color = model_colors.get(model, default_color) if model_colors else default_color
        
        bars = ax.bar(x_pos, means, yerr=errors, width=bar_width * 0.9, color=bar_color,
                      alpha=0.8, capsize=3, label=model)

        # Add data labels (90 degree vertical) with CLD suffix
        for j, (bar, cld) in enumerate(zip(bars, cld_letters)):
            h = bar.get_height()
            if h > 0:
                # Append the statistical letter (cld) to the value, e.g. '15.4 a'
                label_text = f'{h:.1f} {cld}' if cld and cld != '-' else f'{h:.1f}'
                ax.text(bar.get_x() + bar.get_width() / 2, h + (max(means) * 0.05 if max(means) > 0 else 0),
                        label_text, 
                        ha='center',  
                        va='bottom', 
                        fontsize=7 if compact else 9, 
                        fontweight='bold', 
                        color='black',
                        rotation=90)

    # Formatting each subplot
    ax.set_title(title if title else f'{metric_name}', fontsize=12, fontweight='bold')
    if ylabel: ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xticks(x_base)
    
    # Method display names with line breaks
    method_display = {
        "Method1_Baseline": "Baseline",
        "Method2_+Schema": "+Schema",
        "Method3_+FewshotJSON": "+Fewshot\nJSON",
        "Method4_+FewshotImages": "+Fewshot\nImages",
        "Method5_+Grounding": "+Grounding"
    }
    ax.set_xticklabels([method_display.get(m, m.split('_')[-1]) for m in methods], rotation=0, ha='center', fontsize=9)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    # y축 최솟값을 0으로 고정, 최댓값은 1.3배 여유
    ax.set_ylim(bottom=0)
    current_ymin, current_ymax = ax.get_ylim()
    ax.set_ylim(current_ymin, current_ymax * 1.3)

def _add_baselines(ax, mean_guess_val=None, units="", label_in_legend=False):
    """Adds horizontal lines for Mean Guess baseline."""
    if mean_guess_val is not None and np.isfinite(mean_guess_val):
        label = 'Mean guess' if label_in_legend else None
        ax.axhline(mean_guess_val, color='blue', ls='-.', lw=2, zorder=5, label=label, alpha=0.5)
    
        current_ymin, current_ymax = ax.get_ylim()
        target_max = mean_guess_val * 1.25
        if target_max > current_ymax:
            ax.set_ylim(0, target_max)

def plot_comparison_charts_multi_final(metrics_by_model, save_dir=None, file_stem="multi_model_mae_comparison", compact=False, show_mean_guess=False):
    """
    Main orchestration function for multi-model comparison categorized by families.
    Restructured to 5x2 layout with Gemma3/4 and Qwen3-VL/3.5 splitting and aesthetic refinements v3.
    """
    # 1. Filter models to exclude 'finetuned' from this chart
    models = [m for m in MODEL_NAMES if 'finetuned' not in m.lower()]
    
    # Helper to sort by parameter size (e.g., 4b, 12b, 27b)
    def sort_models_by_size(m_list):
        import re as _re
        def extract_size(name):
            match = _re.search(r'(\d+)b', name, _re.IGNORECASE)
            return int(match.group(1)) if match else 0
        return sorted(m_list, key=extract_size)

    # 2. Detailed Family Splitting & Sorting by size (Aesthetics v4)
    gemma3_models = sort_models_by_size([m for m in models if 'gemma3' in m.lower()])
    gemma4_models = sort_models_by_size([m for m in models if ('gemma4' in m.lower() or 'gemma-4' in m.lower())])
    qwen3_vl_models = sort_models_by_size([m for m in models if ('qwen3-vl' in m.lower() or 'qwen3_vl' in m.lower())])
    qwen3_5_models = sort_models_by_size([m for m in models if ('qwen3.5' in m.lower() or 'qwen3_5' in m.lower() or 'qwen3-5' in m.lower())])
    
    # 3. Continuous Color Space Definition (Aesthetics v3 - Gradient Logic)
    import matplotlib.cm as cm
    model_colors = {}
    
    # Gemma: Blues
    if gemma3_models:
        g3_colors = cm.Blues(np.linspace(0.45, 0.85, len(gemma3_models)))
        for i, m in enumerate(gemma3_models): model_colors[m] = g3_colors[i][:3]
        
    if gemma4_models:
        g4_colors = cm.Blues(np.linspace(0.45, 0.85, len(gemma4_models)))  # Use Blues for all Gemma
        for i, m in enumerate(gemma4_models): model_colors[m] = g4_colors[i][:3]
        
    # Qwen: Oranges
    if qwen3_vl_models:
        qvl_colors = cm.Oranges(np.linspace(0.45, 0.85, len(qwen3_vl_models)))
        for i, m in enumerate(qwen3_vl_models): model_colors[m] = qvl_colors[i][:3]
        
    if qwen3_5_models:
        q35_colors = cm.Oranges(np.linspace(0.45, 0.85, len(qwen3_5_models))) # Use Oranges for all Qwen
        for i, m in enumerate(qwen3_5_models): model_colors[m] = q35_colors[i][:3]

    # Add Blind Baseline (No-Image)
    blind_baseline_name = 'Blind Baseline (No-Image)'
    
    # 3. Reconstruct models list to ensure correct X-axis order (Family -> Size)
    reconstructed_models = []
    if any('Blind Baseline' in m for m in MODEL_NAMES):
        reconstructed_models.append(blind_baseline_name)
    
    reconstructed_models.extend(gemma3_models)
    reconstructed_models.extend(gemma4_models)
    reconstructed_models.extend(qwen3_vl_models)
    reconstructed_models.extend(qwen3_5_models)
    
    models = reconstructed_models

    if 'no_image_metrics_dict' in globals() and no_image_metrics_dict:
        if blind_baseline_name not in metrics_by_model:
            metrics_by_model[blind_baseline_name] = no_image_metrics_dict

    # Layout: 5x2 (Vertical focus)
    n_rows = 5
    n_cols = 2
    fig_w, fig_h = (16, 25) if compact else (20, 32)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h))
    
    # Title placed at high y to avoid colorbar overlap
    fig.suptitle('Multi-Model Performance Comparison - Absolute Errors (MAE) with 95% CI', 
                 fontsize=22, fontweight='bold', y=0.985)

    # Metric placement mapping
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'integrity_metrics', 'syntax_errors', axes[0, 0], binary=True, title='(a) Syntax Error Rate', units="%", model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'integrity_metrics', 'nested_key_missing_rate', axes[0, 1], binary=False, title='(b) Key Missing Rate', units="%", model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'ngram_metrics', 'bleu_4_scores', axes[1, 0], binary=False, title='(c) NLP BLEU-4 Score', model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'biophysical_metrics', 'dap_errors', axes[1, 1], binary=False, title='(d) DAP* MAE', ylabel='Days', model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'biophysical_metrics', 'plant_count_errors', axes[2, 0], binary=False, title='(e) Plant Count* MAE', ylabel='Count', model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'biophysical_metrics', 'location_errors', axes[2, 1], binary=False, title='(f) Location* CD', ylabel='CD [m]', model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'biophysical_metrics', 'sun_elevation_errors', axes[3, 0], binary=False, title='(g) Sun Elevation* MAE', ylabel='Deg', model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'biophysical_metrics', 'sun_azimuth_errors', axes[3, 1], binary=False, title='(h) Sun Azimuth* MAE', ylabel='Deg', model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'biophysical_metrics', 'leaf_pitch_errors', axes[4, 0], binary=False, title='(i) Leaf Pitch MAE', ylabel='Deg', model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'biophysical_metrics', 'chlorophyll_errors', axes[4, 1], binary=False, title='(j) Chlorophyll MAE', ylabel='μg/cm²', units=' μg/cm²', model_colors=model_colors)

    if show_mean_guess:
        all_res = []
        for m in metrics_by_model.values():
            if m and m.get('eval_results'):
                all_res = m['eval_results']
                break
        if all_res:
            mg_dap = calculate_mean_guess_baseline(all_res, 'dap')
            mg_count = calculate_mean_guess_baseline(all_res, 'plant_count')
            mg_loc = calculate_mean_guess_baseline(all_res, 'location')
            mg_elev = calculate_mean_guess_baseline(all_res, 'sun_elevation')
            mg_azi = calculate_mean_guess_baseline(all_res, 'sun_azimuth')
            mg_pitch = calculate_mean_guess_baseline(all_res, 'leaf_pitch')
            mg_chloro = calculate_mean_guess_baseline(all_res, 'chlorophyll')
            
            _add_baselines(axes[1, 1], mg_dap, units="d")
            _add_baselines(axes[2, 0], mg_count)
            _add_baselines(axes[2, 1], mg_loc, units="m")
            _add_baselines(axes[3, 0], mg_elev, units="°")
            _add_baselines(axes[3, 1], mg_azi, units="°")
            _add_baselines(axes[4, 0], mg_pitch, units="°")
            _add_baselines(axes[4, 1], mg_chloro, units=" μg/cm²")

    # Legend Construction (Aesthetics v3: Slimmer and Better Spaced)
    import matplotlib as mpl
    cb_width = 0.16 
    cb_height = 0.007 # Very slim profile
    gap = 0.02
    
    families = []
    if blind_baseline_name in models:
        families.append(("Baseline", [blind_baseline_name], [model_colors[blind_baseline_name]]))
    
    families.extend([
        ("Gemma3", gemma3_models, [model_colors[m] for m in gemma3_models]),
        ("Gemma4", gemma4_models, [model_colors[m] for m in gemma4_models]),
        ("Qwen3-VL", qwen3_vl_models, [model_colors[m] for m in qwen3_vl_models]),
        ("Qwen3.5", qwen3_5_models, [model_colors[m] for m in qwen3_5_models])
    ])
    families = [f for f in families if f[1]]
    
    n_fams = len(families)
    total_w = n_fams * cb_width + (n_fams - 1) * gap
    start_x = 0.5 - total_w / 2
    
    # Sufficient y gap from suptitle
    cb_y_pos = 0.925
    
    for i, (fam_name, fam_models, fam_colors) in enumerate(families):
        cax = fig.add_axes([start_x + i * (cb_width + gap), cb_y_pos, cb_width, cb_height])
        fam_colors_alpha = [list(c) + [0.85] for c in fam_colors]
        cmap = mpl.colors.ListedColormap(fam_colors_alpha)
        bounds = list(range(len(fam_models) + 1))
        norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
        
        cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, orientation='horizontal')
        cb.set_ticks([j + 0.5 for j in range(len(fam_models))])
        
        # Format Size Labels (Thinner ticks)
        import re as _re
        tick_labels = []
        for m in fam_models:
            size_match = _re.search(r'(\d+b)', m, _re.IGNORECASE)
            if size_match:
                tick_labels.append(size_match.group(1).upper())
            else:
                tick_labels.append(m if len(m) < 8 else f"{m[:5]}..")
        cb.set_ticklabels(tick_labels)
        cb.set_label(fam_name, fontsize=10, labelpad=4, fontweight='bold')
        cb.ax.tick_params(labelsize=7, pad=2)

    # Combined Footnotes
    err_msg = "Error bars indicate 95% CI"
    if show_mean_guess:
        err_msg += " | Blue dash-dotted line: Mean guess baseline"
    
    fig.text(0.05, 0.005, "*In the +Grounding method, ground-truth DAP, plant count, locations, and sun position are provided as input.", 
             ha='left', fontsize=10 if compact else 11, fontweight='bold', color='darkblue')
    fig.text(0.95, 0.005, err_msg, ha='right', fontsize=10 if compact else 11, style='italic')

    # Tight layout adjusted to leave room for the top legend
    layout_rect = [0.0, 0.02, 1.0, 0.90] if compact else [0.0, 0.02, 0.98, 0.90]
    plt.tight_layout(rect=layout_rect)
    fig.subplots_adjust(hspace=0.6, wspace=0.15) if compact else fig.subplots_adjust(hspace=0.45)

    # Save outputs
    if save_dir is not None:
        from pathlib import Path
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        
        png_path = out_dir / f"{file_stem}.png"
        pdf_path = out_dir / f"{file_stem}.pdf"
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        print(f"✓ Saved: {png_path}")
        print(f"✓ Saved: {pdf_path}")
    fig.subplots_adjust(hspace=0.6, wspace=0.15) if compact else fig.subplots_adjust(hspace=0.4)

    # Save outputs
    if save_dir is not None:
        from pathlib import Path
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        
        png_path = out_dir / f"{file_stem}.png"
        pdf_path = out_dir / f"{file_stem}.pdf"
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        print(f"✓ Saved: {png_path}")
        print(f"✓ Saved: {pdf_path}")


# ── Full-size MAE comparison (disabled) ──
# plot_comparison_charts_multi_final(
#     metrics_by_model,
#     save_dir=FIGURES_OUTPUT,
#     file_stem=f"{DATASET_NAME}_multi_model_mae_comparison",
#     show_mean_guess=True
# )
# Create a half-size compact version for legal paper 2-up layout
plot_comparison_charts_multi_final(
    metrics_by_model,
    save_dir=FIGURES_OUTPUT,
    file_stem=f"{DATASET_NAME}_multi_model_mae_comparison_half_size",
    compact=True,
    show_mean_guess=True
)

# %% [markdown]
# ## Separate sMAPE Visualization
# 
# Now we'll create a separate figure specifically for sMAPE (Symmetric Mean Absolute Percentage Error) metrics to better visualize relative errors.

# %%
def plot_comparison_charts_multi_smape_final(metrics_by_model, save_dir=None, file_stem="multi_model_smape_comparison", compact=False):
    """
    Main orchestration function for multi-model comparison across all categories (using sMAPE).
    Restructured to 5x2 layout with aesthetics v4 (sorted sizes, gradients, no finetuned).
    """
    # 1. Filter models
    models_raw = [m for m in MODEL_NAMES if 'finetuned' not in m.lower()]
    
    # Helper to sort by parameter size
    def sort_models_by_size(m_list):
        import re as _re
        def extract_size(name):
            match = _re.search(r'(\d+)b', name, _re.IGNORECASE)
            return int(match.group(1)) if match else 0
        return sorted(m_list, key=extract_size)

    # 2. Detailed Family Splitting & Sorting (Robust to underscores/hyphens)
    gemma3_models = sort_models_by_size([m for m in models_raw if 'gemma3' in m.lower() or 'gemma_3' in m.lower()])
    gemma4_models = sort_models_by_size([m for m in models_raw if ('gemma4' in m.lower() or 'gemma-4' in m.lower() or 'gemma_4' in m.lower())])
    qwen3_vl_models = sort_models_by_size([m for m in models_raw if ('qwen3-vl' in m.lower() or 'qwen3_vl' in m.lower())])
    qwen3_5_models = sort_models_by_size([m for m in models_raw if ('qwen3.5' in m.lower() or 'qwen3_5' in m.lower() or 'qwen3-5' in m.lower())])
    
    # 3. Continuous Color Space Definition
    import matplotlib.cm as cm
    model_colors = {}
    
    if gemma3_models:
        g3_colors = cm.Blues(np.linspace(0.45, 0.85, len(gemma3_models)))
        for i, m in enumerate(gemma3_models): model_colors[m] = g3_colors[i][:3]
        
    if gemma4_models:
        g4_colors = cm.Blues(np.linspace(0.45, 0.85, len(gemma4_models)))  # Use Blues for all Gemma
        for i, m in enumerate(gemma4_models): model_colors[m] = g4_colors[i][:3]
        
    if qwen3_vl_models:
        qvl_colors = cm.Oranges(np.linspace(0.45, 0.85, len(qwen3_vl_models)))
        for i, m in enumerate(qwen3_vl_models): model_colors[m] = qvl_colors[i][:3]
        
    if qwen3_5_models:
        q35_colors = cm.Oranges(np.linspace(0.45, 0.85, len(qwen3_5_models))) # Use Oranges for all Qwen
        for i, m in enumerate(qwen3_5_models): model_colors[m] = q35_colors[i][:3]

    # Reconstruct models list to ensure correct X-axis order
    blind_baseline_name = 'Blind Baseline (No-Image)'
    reconstructed_models = []
    if any('Blind Baseline' in m for m in MODEL_NAMES):
        reconstructed_models.append(blind_baseline_name)
    
    reconstructed_models.extend(gemma3_models)
    reconstructed_models.extend(gemma4_models)
    reconstructed_models.extend(qwen3_vl_models)
    reconstructed_models.extend(qwen3_5_models)
    
    models = reconstructed_models

    if 'no_image_metrics_dict' in globals() and no_image_metrics_dict:
        if blind_baseline_name not in models:
            models = [blind_baseline_name] + models
        model_colors[blind_baseline_name] = (0.55, 0.55, 0.55) # Neutral Grey
        if blind_baseline_name not in metrics_by_model:
            metrics_by_model[blind_baseline_name] = no_image_metrics_dict

    # Layout: 5x2
    n_rows = 5
    n_cols = 2
    fig_w, fig_h = (16, 25) if compact else (20, 32)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h))
    
    fig.suptitle('Multi-Model Performance Comparison - Percentage Errors (sMAPE) with 95% CI', 
                 fontsize=22, fontweight='bold', y=0.985)

    # Subplot placement modified to fit 5x2 exactly like MAE, but with sMAPE equivalents
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'integrity_metrics', 'syntax_errors', axes[0, 0], binary=True, title='(a) Syntax Error Rate', units="%", model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'integrity_metrics', 'nested_key_missing_rate', axes[0, 1], binary=False, title='(b) Key Missing Rate', units="%", model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'ngram_metrics', 'bleu_4_scores', axes[1, 0], binary=False, title='(c) NLP BLEU-4 Score', model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'biophysical_metrics', 'dap_errors_pe', axes[1, 1], binary=False, title='(d) DAP* sMAPE', ylabel='sMAPE (%)', units="%", model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'biophysical_metrics', 'plant_count_errors_pe', axes[2, 0], binary=False, title='(e) Plant Count* sMAPE', ylabel='sMAPE (%)', units="%", model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'biophysical_metrics', 'location_errors', axes[2, 1], binary=False, title='(f) Location* CD', ylabel='CD [m]', units="m", model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'biophysical_metrics', 'sun_elevation_errors', axes[3, 0], binary=False, title='(g) Sun Elevation* MAE', ylabel='Deg', units="°", model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'biophysical_metrics', 'sun_azimuth_errors', axes[3, 1], binary=False, title='(h) Sun Azimuth* MAE', ylabel='Deg', units="°", model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'biophysical_metrics', 'leaf_pitch_errors', axes[4, 0], binary=False, title='(i) Leaf Pitch MAE', ylabel='Deg', units="°", model_colors=model_colors)
    plot_metric_with_ci_multi_grouped(models, metrics_by_model, 'biophysical_metrics', 'chlorophyll_errors_pe', axes[4, 1], binary=False, title='(j) Chlorophyll sMAPE', ylabel='sMAPE (%)', units="%", model_colors=model_colors)

    # Legend Construction
    import matplotlib as mpl
    cb_width = 0.16 
    cb_height = 0.007 
    gap = 0.02
    
    families = []
    if blind_baseline_name in models:
        families.append(("Baseline", [blind_baseline_name], [model_colors[blind_baseline_name]]))
    
    families.extend([
        ("Gemma3", gemma3_models, [model_colors[m] for m in gemma3_models]),
        ("Gemma4", gemma4_models, [model_colors[m] for m in gemma4_models]),
        ("Qwen3-VL", qwen3_vl_models, [model_colors[m] for m in qwen3_vl_models]),
        ("Qwen3.5", qwen3_5_models, [model_colors[m] for m in qwen3_5_models])
    ])
    families = [f for f in families if f[1]]
    
    n_fams = len(families)
    total_w = n_fams * cb_width + (n_fams - 1) * gap
    start_x = 0.5 - total_w / 2
    
    cb_y_pos = 0.925
    
    for i, (fam_name, fam_models, fam_colors) in enumerate(families):
        cax = fig.add_axes([start_x + i * (cb_width + gap), cb_y_pos, cb_width, cb_height])
        fam_colors_alpha = [list(c) + [0.85] for c in fam_colors]
        cmap = mpl.colors.ListedColormap(fam_colors_alpha)
        bounds = list(range(len(fam_models) + 1))
        norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
        
        cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, orientation='horizontal')
        cb.set_ticks([j + 0.5 for j in range(len(fam_models))])
        
        # Format Size Labels
        import re as _re
        tick_labels = []
        for m in fam_models:
            size_match = _re.search(r'(\d+b)', m, _re.IGNORECASE)
            if size_match:
                tick_labels.append(size_match.group(1).upper())
            else:
                tick_labels.append(m if len(m) < 8 else f"{m[:5]}..")
        cb.set_ticklabels(tick_labels)
        cb.set_label(fam_name, fontsize=10, labelpad=4, fontweight='bold')
        cb.ax.tick_params(labelsize=7, pad=2)

    # Footnotes
    fig.text(0.05, 0.010, "*In the +Grounding method, ground-truth DAP, plant count, locations, and sun position are provided as input.", ha='left', fontsize=10 if compact else 11, fontweight='bold', color='darkblue')
    fig.text(0.05, 0.005, "*sMAPE = Symmetric Mean Absolute Percentage Error", ha='left', fontsize=10 if compact else 11, fontweight='bold', color='darkblue')
    fig.text(0.95, 0.005, "Error bars indicate 95% Confidence Intervals", ha='right', fontsize=10 if compact else 11, style='italic')

    # Tight layout adjusted to leave room for the top legend
    layout_rect = [0.0, 0.025, 1.0, 0.90] if compact else [0.0, 0.025, 0.98, 0.90]
    plt.tight_layout(rect=layout_rect)
    fig.subplots_adjust(hspace=0.6, wspace=0.15) if compact else fig.subplots_adjust(hspace=0.45)

    # Save outputs
    if save_dir is not None:
        from pathlib import Path
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        png_path = out_dir / f"{file_stem}.png"
        pdf_path = out_dir / f"{file_stem}.pdf"

        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        print(f"✓ Saved: {png_path}")
        print(f"✓ Saved: {pdf_path}")        

# 실행 방법
# ── Full-size sMAPE comparison (disabled) ──
# plot_comparison_charts_multi_smape_final(metrics_by_model, save_dir=FIGURES_OUTPUT, file_stem="multi_model_smape_comparison_updated")

# Half-size compact sMAPE version (kept)
plot_comparison_charts_multi_smape_final(metrics_by_model, save_dir=FIGURES_OUTPUT, file_stem=f"{DATASET_NAME}_multi_model_smape_comparison_half_size")

# %% [markdown]
# ## Summary Table: MAE vs sMAPE
# 
# Create a comparison table showing both absolute (MAE) and relative (sMAPE) errors for all metrics.

# %%
import pandas as pd

def create_mae_smape_summary_table(metrics_by_model, model_names=None, save_dir=None, file_stem_prefix="mae_smape"):
    """
    Create a comprehensive summary table comparing MAE and sMAPE across all models and methods.
    """
    results = []
    model_names = model_names or MODEL_NAMES
    
    metrics_info = [
        ('dap_errors', 'DAP (Days)', 'days'),
        ('plant_count_errors', 'Plant Count', 'plants'),
        ('sun_elevation_errors', 'Sun Elevation', '°'),
        ('sun_azimuth_errors', 'Sun Azimuth', '°'),
        ('leaf_pitch_errors', 'Leaf Pitch', '°'),
        ('chlorophyll_errors', 'Chlorophyll', 'μg/cm²'),
    ]
    
    method_names = ["Method1_Baseline", "Method2_+Schema", "Method3_+FewshotJSON", 
                    "Method4_+FewshotImages", "Method5_+Grounding"]

    for model in model_names:
        for method in method_names:
            
            biophys_summary = metrics_by_model[model].get('biophysical_summary', {}).get(method, {})
            
            for metric_key, metric_name, unit in metrics_info:
                mae = biophys_summary.get(f'{metric_key}_mae', np.nan)
                smape = biophys_summary.get(f'{metric_key}_smape', np.nan)
                
                results.append({
                    'Model': model,
                    'Method': method.split('_')[-1],
                    'Metric': metric_name,
                    'Unit': unit,
                    'MAE': mae,
                    'sMAPE (%)': smape
                })
    
    df = pd.DataFrame(results)
    
    # Create pivot tables for better visualization
    print("\n" + "="*100)
    print("MAE vs sMAPE SUMMARY - Average across all methods by model")
    print("="*100)
    
    # Average by model
    model_summary = df.groupby(['Model', 'Metric']).agg({
        'MAE': 'mean',
        'sMAPE (%)': 'mean'
    }).reset_index()
    
    # Create a more readable pivot
    for metric_name in df['Metric'].unique():
        metric_data = model_summary[model_summary['Metric'] == metric_name]
        if len(metric_data) > 0:
            print(f"\n{metric_name}:")
            print(metric_data[['Model', 'MAE', 'sMAPE (%)']].to_string(index=False))
    
    # Method comparison
    print("\n" + "="*100)
    print("MAE vs sMAPE SUMMARY - Average across all models by method")
    print("="*100)
    
    method_summary = df.groupby(['Method', 'Metric']).agg({
        'MAE': 'mean',
        'sMAPE (%)': 'mean'
    }).reset_index()
    
    for metric_name in df['Metric'].unique():
        metric_data = method_summary[method_summary['Metric'] == metric_name]
        if len(metric_data) > 0:
            print(f"\n{metric_name}:")
            print(metric_data[['Method', 'MAE', 'sMAPE (%)']].to_string(index=False))
    
    # Save to CSV using FIGURES_OUTPUT (already configured based on dataset)
    output_dir = (Path(save_dir) / "paper_figures") if save_dir is not None else FIGURES_OUTPUT
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / f"{file_stem_prefix}_comparison_summary.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✓ Saved detailed comparison to: {csv_path}")
    
    # Create a concise summary by method (averaged across models)
    method_avg = df.groupby(['Method', 'Metric']).agg({
        'MAE': ['mean', 'std'],
        'sMAPE (%)': ['mean', 'std']
    }).round(2)
    
    summary_path = output_dir / f"{file_stem_prefix}_by_method_summary.csv"
    method_avg.to_csv(summary_path)
    print(f"✓ Saved method summary to: {summary_path}")
    
    return df

# Generate summary table
summary_df = create_mae_smape_summary_table(metrics_by_model)
print("\n✓ Summary table generation complete")


def _resolve_package_models(desired_models, metrics_source):
    available_models = []
    missing_models = []
    for model_name in desired_models:
        if model_name in metrics_source:
            available_models.append(model_name)
        else:
            missing_models.append(model_name)
    return available_models, missing_models


def export_figure_package(package_name, desired_models, metrics_source, output_root=FIGURES_OUTPUT):
    """Export a hierarchical package of comparison figures (Level 1, 2, and 3)."""
    available_models, missing_models = _resolve_package_models(desired_models, metrics_source)
    if not available_models:
        print(f"⚠ Skipping {package_name}: none of the requested models are available.")
        return None

    package_dir = Path(output_root) / package_name
    package_dir.mkdir(parents=True, exist_ok=True)

    if missing_models:
        print(f"⚠ {package_name}: missing models will be skipped: {', '.join(missing_models)}")

    package_metrics = {m: metrics_source[m] for m in available_models}

    global MODEL_NAMES
    _orig_model_names = MODEL_NAMES
    
    try:
        # LEVEL 1: Synthetic dataset family comparison
        # Refinement: Remove blind baseline and finetuned for L1/L2
        l1_l2_models = [m for m in available_models if 'finetuned' not in m.lower() and 'blind' not in m.lower()]
        MODEL_NAMES = l1_l2_models
        l1_l2_metrics = {m: metrics_source[m] for m in l1_l2_models}
        
        print(f"\n--- {package_name} Level 1: Synthetic family comparison ---")
        plot_comparison_charts_multi_final(
            l1_l2_metrics,
            save_dir=package_dir,
            file_stem=f"L1_synthetic_mae_comparison",
            show_mean_guess=True,
        )
        plot_comparison_charts_multi_smape_final(
            l1_l2_metrics,
            save_dir=package_dir,
            file_stem=f"L1_synthetic_smape_comparison",
        )

        # LEVEL 2: Synthetic dataset per DAP comparison
        print(f"--- {package_name} Level 2: Synthetic per DAP comparison ---")
        pkg_daps = [10, 30, 50, 70, 90]
        pkg_largest = [m for m in l1_l2_models if '27b' in m.lower() or '32b' in m.lower() or '31b' in m.lower()]
        if not pkg_largest: pkg_largest = l1_l2_models[:3]
        
        metrics_by_dap_pkg = organize_metrics_by_dap(l1_l2_metrics, pkg_largest, pkg_daps)
        plot_comparison_charts_dap_mae(
            metrics_by_dap_pkg, 
            models=pkg_largest, daps=pkg_daps, 
            save_dir=package_dir, 
            file_stem=f"L2_synthetic_per_dap_mae"
        )
        plot_comparison_charts_dap_smape(
            metrics_by_dap_pkg, 
            models=pkg_largest, daps=pkg_daps, 
            save_dir=package_dir, 
            file_stem=f"L2_synthetic_per_dap_smape"
        )

        # LEVEL 3: Synthetic vs Real vs No-Image (Combined plot)
        print(f"--- {package_name} Level 3: Synthetic vs Real vs No-Image (Combined) ---")
        gemma_largest = next((m for m in pkg_largest if 'gemma' in m.lower()), None)
        qwen_largest = next((m for m in pkg_largest if 'qwen' in m.lower()), None)
        
        # Look for a finetuned model specifically among available models for this package
        finetuned_largest = next((m for m in available_models if 'finetuned' in m.lower()), None)
        # If not in package, fallback to any available finetuned model
        if not finetuned_largest:
            finetuned_largest = next((m for m in metrics_source.keys() if 'finetuned' in m.lower()), None)
        
        # Final safety filter: ensure everything in target_model_set actually has non-None metrics
        target_model_set = [
            m for m in [gemma_largest, qwen_largest, finetuned_largest] 
            if m and metrics_source.get(m) is not None
        ]
        
        if target_model_set:
            plot_synthetic_vs_real_combined(
                target_model_set, 
                save_dir=package_dir, 
                file_stem=f"L3_dataset_modality_comparison"
            )

    finally:
        MODEL_NAMES = _orig_model_names

    print(f"✓ Exported hierarchical figure package '{package_name}' to {package_dir}")
    return package_dir


def plot_synthetic_vs_real_combined(model_list, save_dir=None, file_stem="L3_dataset_modality_comparison"):
    """
    Combined visualization for Level 3: compares Synthetic, Real, and No-Image datasets
    for a set of models (e.g., Gemma, Qwen, Finetuned).
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    
    # Define dataset labels (cleaned up for chart, explain in footnote)
    ds_syn = "Synthetic (3-shot)"
    ds_real = "Real (3-shot)"
    ds_blind = "Blind (No Image)"
    
    datasets = [ds_syn, ds_real, ds_blind]
    
    # Colors matching the package style
    colors = {
        ds_syn: (0.2, 0.4, 0.8),   # Blue
        ds_real: (1.0, 0.5, 0.0),  # Orange
        ds_blind: (0.5, 0.5, 0.5)  # Gray
    }
    
    # Metrics to plot (5 core biophysical sMAPE/CD metrics)
    plot_info = [
        ('dap_errors_pe', 'sMAPE (%)', '(a) DAP sMAPE'),
        ('plant_count_errors_pe', 'sMAPE (%)', '(b) Plant Count sMAPE'),
        ('location_errors', 'm', '(c) Location CD'),
        ('sun_elevation_errors', 'Deg', '(d) Sun Elev MAE'),
        ('sun_azimuth_errors', 'Deg', '(e) Sun Azi MAE'),
    ]
    
    n_models = len(model_list)
    fig, axes = plt.subplots(n_models, 5, figsize=(30, 6 * n_models))
    
    if n_models == 1: axes = axes.reshape(1, -1)
    
    for row_idx, model_name in enumerate(model_list):
        # Prepare metrics for this model
        syn_met = metrics_by_model.get(model_name, {})
        real_met = metrics_by_model_real_ortho.get(model_name, {})
        
        # Load specific ablation for THIS model
        blind_met = load_ablation_metrics(model_name)
        
        row_metrics = {
            ds_syn: syn_met,
            ds_real: real_met,
            ds_blind: blind_met
        }
        
        # Label the row with model name
        fig.text(0.01, 1.0 - (row_idx + 0.5) / n_models, model_name, 
                 rotation=90, va='center', ha='center', fontsize=20, fontweight='bold')
        
        for col_idx, (m_key, unit, title) in enumerate(plot_info):
            ax = axes[row_idx, col_idx]
            plot_metric_with_ci_multi_grouped(
                models=datasets, metrics_by_model=row_metrics, 
                category='biophysical_metrics', metric_name=m_key, 
                ax=ax, binary=False, title=f"{title}" if row_idx == 0 else None, 
                ylabel=unit if col_idx == 0 else None, model_colors=colors
            )
            
            # Remove individual legends
            leg = ax.get_legend()
            if leg: leg.remove()

    # Apply tight_layout but leave significant space at the top for title & legend
    plt.tight_layout(rect=[0.05, 0.05, 1, 0.9])
    
    # Also adjust subplots specifically
    fig.subplots_adjust(top=0.90, hspace=0.3)
    
    fig.suptitle('Dataset Modality Comparison: Synthetic vs Real vs Blind (No Image)', 
                 fontsize=28, fontweight='bold', y=0.98)
    
    # Legend and Footnotes
    custom_lines = [Line2D([0], [0], color=colors[d], lw=8) for d in datasets]
    fig.legend(custom_lines, datasets, loc='upper center', bbox_to_anchor=(0.5, 0.95), 
               ncol=3, fontsize=20, frameon=True, edgecolor='black')
    
    footnote = 'Note: "3-shot" denotes prompting with 3 synthetic examples. "Blind" models use real ground-truth but no input image.'
    fig.text(0.5, 0.02, footnote, ha='center', fontsize=16, style='italic', fontweight='bold')

    if save_dir:
        out = Path(save_dir)
        fig.savefig(out / f"{file_stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(out / f"{file_stem}.pdf", bbox_inches="tight")
        print(f"✓ Saved L3 (multi-row): {out / file_stem}.png")

    return save_dir


def organize_metrics_by_dap(metrics_by_model, largest_models, dap_values):
    """
    Organize metrics by DAP for specified models.

    Structure: metrics_by_dap[model][dap][method][metric_name] = [values]
    """
    import re
    import numpy as np
    from collections import defaultdict

    metrics_by_dap = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))

    def extract_dap_from_image_path(image_path):
        """Extract DAP value from image filename."""
        match = re.search(r'dap_(\d+)', str(image_path))
        return int(match.group(1)) if match else None

    for model in largest_models:
        model_data = metrics_by_model.get(model, {})

        integrity_metrics = model_data.get('integrity_metrics', {})
        biophysical_metrics = model_data.get('biophysical_metrics', {})
        ngram_metrics = model_data.get('ngram_metrics', {})

        for method, method_integrity in integrity_metrics.items():
            if 'image_path' in method_integrity and 'syntax_errors' in method_integrity:
                image_paths = method_integrity['image_path']
                syntax_errors = method_integrity['syntax_errors']
                nested_key_missing = method_integrity.get('nested_key_missing_rate', [])

                for idx, img_path in enumerate(image_paths):
                    dap = extract_dap_from_image_path(img_path)
                    if dap in dap_values:
                        if idx < len(syntax_errors):
                            metrics_by_dap[model][dap][method]['syntax_errors'].append(syntax_errors[idx])
                        if idx < len(nested_key_missing):
                            metrics_by_dap[model][dap][method]['nested_key_missing_rate'].append(nested_key_missing[idx])

        for method, method_ngram in ngram_metrics.items():
            if 'image_path' in method_ngram and 'bleu_4_scores' in method_ngram:
                image_paths = method_ngram['image_path']
                bleu_4_scores = method_ngram['bleu_4_scores']

                for idx, img_path in enumerate(image_paths):
                    dap = extract_dap_from_image_path(img_path)
                    if dap in dap_values and idx < len(bleu_4_scores):
                        metrics_by_dap[model][dap][method]['bleu_4_scores'].append(bleu_4_scores[idx])

        for method, method_bio in biophysical_metrics.items():
            if 'image_path' not in method_bio:
                continue

            image_paths = method_bio['image_path']
            metric_names = [
                'dap_errors', 'dap_errors_pe',
                'location_errors',
                'plant_count_errors', 'plant_count_errors_pe',
                'sun_elevation_errors',
                'sun_azimuth_errors',
                'leaf_pitch_errors',
                'chlorophyll_errors', 'chlorophyll_errors_pe',
            ]

            for metric_name in metric_names:
                if metric_name in method_bio:
                    metric_values = method_bio[metric_name]

                    for idx, img_path in enumerate(image_paths):
                        dap = extract_dap_from_image_path(img_path)
                        if dap in dap_values and idx < len(metric_values):
                            value = metric_values[idx]
                            if value is not None and not np.isnan(value):
                                metrics_by_dap[model][dap][method][metric_name].append(value)

    return metrics_by_dap


OLD_PACKAGE_MODELS = [
    "gemma3_4b",
    "gemma3_12b",
    "gemma3_27b",
    "qwen3-vl_4b",
    "qwen3-vl_8b",
    "qwen3-vl_32b",
    "qwen3-vl_32b_finetuned_all",
]

NEW_PACKAGE_MODELS = [
    "gemma-4-e2b-it",
    "gemma-4-e4b-it",
    "gemma4_31b",
    "qwen3.5_4b",
    "qwen3.5_9b",
    "qwen3.5_27b",
    "qwen3.5_27b_finetuned",
]

FIGURE_PACKAGES = [
    ("1_old_models", OLD_PACKAGE_MODELS),
    ("2_new_models", NEW_PACKAGE_MODELS),
]

# %%
# Display top 10 metrics with highest sMAPE (averaged across all models and methods)
print("\n" + "="*80)
print("TOP 10 METRICS WITH HIGHEST sMAPE")
print("="*80)

avg_smape = summary_df.groupby('Metric')['sMAPE (%)'].mean().sort_values(ascending=False)
print(avg_smape.head(10).to_string())

print("\n" + "="*80)
print("TOP 10 METRICS WITH LOWEST sMAPE")
print("="*80)
print(avg_smape.tail(10).to_string())

# Show metrics where grounding helps most (Method5 vs Method1)
print("\n" + "="*80)
print("IMPROVEMENT FROM GROUNDING (Method5 vs Method1) - sMAPE Reduction")
print("="*80)

baseline_smape = summary_df[summary_df['Method'] == 'Baseline'].groupby('Metric')['sMAPE (%)'].mean()
grounding_smape = summary_df[summary_df['Method'] == 'Grounding'].groupby('Metric')['sMAPE (%)'].mean()

# Align indices and compute improvement
improvement_df = pd.DataFrame({
    'Baseline sMAPE': baseline_smape,
    'Grounding sMAPE': grounding_smape
}).fillna(0)

improvement_df['Improvement (%)'] = ((improvement_df['Baseline sMAPE'] - improvement_df['Grounding sMAPE']) / 
                                      improvement_df['Baseline sMAPE'] * 100)
improvement_df = improvement_df.sort_values('Improvement (%)', ascending=False)
improvement_df = improvement_df.reset_index()

print(improvement_df.to_string(index=False))

# %% [markdown]
# ## Summary of Changes
# 
# ### What was implemented:
# 
# 1. **Separated sMAPE Visualization**
#    - Created a dedicated figure for sMAPE (Symmetric Mean Absolute Percentage Error) metrics
#    - Shows relative errors as percentages for better interpretability
#    - Includes reference lines at 10% and 20% for quick assessment
#    - Retained metrics now have sMAPE calculated and visualized
# 
# 2. **Updated Main MAE Figure**
#    - Removed sMAPE metrics from the main comparison figure
#    - Now focuses exclusively on absolute errors (MAE)
#    - More compact with 5 rows instead of 8
#    - Cleaner separation of concerns
# 
# 3. **sMAPE Calculation**
#    - sMAPE is automatically calculated for all MAE-based metrics in `evaluate_biophysical_accuracy()`
#    - Formula: sMAPE = Mean(|predicted - actual| / |actual|) × 100%
#    - Metrics with sMAPE:
#      * DAP (Days After Planting)
#      * Plant Count
#      * Sun Elevation & Azimuth
#      * Leaf Pitch
#      * Biophysical parameters: Leaf Pitch + Chlorophyll only
# 
# 4. **Summary Tables**
#    - Created comprehensive MAE vs sMAPE comparison tables
#    - Exported to CSV files for further analysis
#    - Top/bottom sMAPE metrics analysis
#    - Improvement analysis comparing Baseline vs Grounding methods
# 
# ### Key Findings:
# 
# - **Highest sMAPE metrics**: Sun Elevation (~388%), Sun Azimuth (~182%), DAP (~56%)
# - **Lowest sMAPE metrics**: Leaf Pitch (~19%), Chlorophyll (~41%)
# - **Grounding method** shows significant improvements in reducing sMAPE for most metrics
# 
# ### Output Files:
# 
# - `mae_smape_comparison_summary.csv` - Detailed comparison for all models and methods
# - `mae_smape_by_method_summary.csv` - Aggregated summary by method

# %% [markdown]
# ## DAP Effect Analysis: MAE & sMAPE
# 
# Compare how Days After Planting (DAP) affects model performance for the largest models.  
# Separate visualizations for MAE (absolute errors) and sMAPE (relative errors).

# %%
import matplotlib.pyplot as plt
import numpy as np
import re
from collections import defaultdict
from matplotlib.colors import to_rgb

# Extract DAP from image path
def extract_dap_from_image_path(image_path):
    """Extract DAP value from image filename."""
    match = re.search(r'dap_(\d+)', str(image_path))
    return int(match.group(1)) if match else None

# Organize metrics by DAP
def organize_metrics_by_dap(metrics_by_model, largest_models, dap_values):
    """
    Organize metrics by DAP for specified models.
    
    Structure: metrics_by_dap[model][dap][method][metric_name] = [values]
    """
    metrics_by_dap = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    
    for model in largest_models:
        model_data = metrics_by_model.get(model, {})
        
        # Get pre-computed metrics dictionaries
        integrity_metrics = model_data.get('integrity_metrics', {})
        biophysical_metrics = model_data.get('biophysical_metrics', {})
        ngram_metrics = model_data.get('ngram_metrics', {})
        
        # Process integrity metrics
        for method, method_integrity in integrity_metrics.items():
            if 'image_path' in method_integrity and 'syntax_errors' in method_integrity:
                image_paths = method_integrity['image_path']
                syntax_errors = method_integrity['syntax_errors']
                nested_key_missing = method_integrity.get('nested_key_missing_rate', [])
                
                for idx, img_path in enumerate(image_paths):
                    dap = extract_dap_from_image_path(img_path)
                    if dap in dap_values:
                        if idx < len(syntax_errors):
                            metrics_by_dap[model][dap][method]['syntax_errors'].append(syntax_errors[idx])
                        if idx < len(nested_key_missing):
                            metrics_by_dap[model][dap][method]['nested_key_missing_rate'].append(nested_key_missing[idx])
        
        # Process ngram metrics
        for method, method_ngram in ngram_metrics.items():
            if 'image_path' in method_ngram and 'bleu_4_scores' in method_ngram:
                image_paths = method_ngram['image_path']
                bleu_4_scores = method_ngram['bleu_4_scores']
                
                for idx, img_path in enumerate(image_paths):
                    dap = extract_dap_from_image_path(img_path)
                    if dap in dap_values and idx <len(bleu_4_scores):
                        metrics_by_dap[model][dap][method]['bleu_4_scores'].append(bleu_4_scores[idx])
        
        # Process biophysical metrics
        for method, method_bio in biophysical_metrics.items():
            if 'image_path' not in method_bio:
                continue
                
            image_paths = method_bio['image_path']
            
            # List of all biophysical metric names
            metric_names = [
                'dap_errors', 'dap_errors_pe',
                'location_errors',
                'plant_count_errors', 'plant_count_errors_pe',
                'sun_elevation_errors',
                'sun_azimuth_errors',
                'leaf_pitch_errors',
                'chlorophyll_errors', 'chlorophyll_errors_pe',
            ]
            
            for metric_name in metric_names:
                if metric_name in method_bio:
                    metric_values = method_bio[metric_name]
                    
                    for idx, img_path in enumerate(image_paths):
                        dap = extract_dap_from_image_path(img_path)
                        if dap in dap_values and idx < len(metric_values):
                            value = metric_values[idx]
                            if value is not None and not np.isnan(value):
                                metrics_by_dap[model][dap][method][metric_name].append(value)
    
    return metrics_by_dap

# Organize data by DAP
largest_models = ['gemma3_27b', 'qwen3-vl_32b', 'qwen3-vl_32b_finetuned_all']
dap_values = [10, 30, 50, 70, 90]

metrics_by_dap = organize_metrics_by_dap(metrics_by_model, largest_models, dap_values)

# Print diagnostic info
print("✓ Organized data by DAP")
print(f"  Models: {largest_models}")
print(f"  DAP values: {dap_values}")
for model in largest_models:
    for dap in dap_values:
        n_methods = len(metrics_by_dap[model][dap])
        if n_methods > 0:
            print(f"  {model} DAP {dap}: {n_methods} methods")

def plot_metric_with_ci_dap_grouped(metrics_by_dap, metric_name, ax, 
                                     binary=True, title=None, ylabel=None, units=None, model_dap_colors=None):
    """
    X-axis: Methods (5 groups)
    Bars: Grouped by Model+DAP inside each Method
    CI: 95% Confidence Interval
    """
    # Create model+DAP combinations in specific order (model by model, DAP ascending)
    model_dap_combos = []
    for model in largest_models:
        for dap in sorted(dap_values):
            model_dap_combos.append((model, dap))
    
    # Fixed method ordering
    methods = ["Method1_Baseline", "Method2_+Schema", "Method3_+FewshotJSON", "Method4_+FewshotImages", "Method5_+Grounding"]
    
    n_combos = len(model_dap_combos)
    n_methods = len(methods)
    
    total_group_width = 0.8
    bar_width = total_group_width / n_combos
    x_base = np.arange(n_methods)

    for i, (model, dap) in enumerate(model_dap_combos):
        means = []
        errors = []
        
        for method in methods:
            # Data extraction path
            if model not in metrics_by_dap or dap not in metrics_by_dap[model] or method not in metrics_by_dap[model][dap]:
                means.append(0)
                errors.append(0)
                continue
                
            list_data = metrics_by_dap[model][dap][method].get(metric_name, [])
            data = np.array([x for x in list_data if x is not None], dtype=float)
            data = data[np.isfinite(data)]
            n = len(data)
            
            if n == 0:
                means.append(0); errors.append(0)
                continue
                
            mean_val = np.mean(data)
            # 95% CI Calculation
            if binary:
                # Bernoulli trial: 1.96 * sqrt(p(1-p)/n)
                se = np.sqrt(mean_val * (1 - mean_val) / n)
            else:
                # Continuous mean: 1.96 * (std / sqrt(n))
                std_val = np.std(data, ddof=1) if n > 1 else 0
                se = std_val / np.sqrt(n)
            moe = 1.96 * se
            
            if units == '%':
                means.append(mean_val * 100); errors.append(moe * 100)
            else:
                means.append(mean_val); errors.append(moe)

        # Positioning bars side-by-side
        offset = (i - (n_combos - 1) / 2) * bar_width
        x_pos = x_base + offset
        
        label = f"{model} (DAP {dap})"
        bars = ax.bar(x_pos, means, yerr=errors, width=bar_width, color=model_dap_colors[(model, dap)], 
                      alpha=0.8, capsize=3, label=label)

        # Add data labels (Bold, slightly offset from CI center)
        for j, bar in enumerate(bars):
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() * 0.45, h,
                        f'{h:.1f}{units}' if units else f'{h:.1f}', 
                        ha='right', va='bottom', fontsize=7, fontweight='bold', color='black', rotation=45)

    # Formatting each subplot
    ax.set_title(title if title else f'{metric_name}', fontsize=12, fontweight='bold')
    if ylabel: ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xticks(x_base)
    ax.set_xticklabels([m.split('_')[-1] for m in methods], rotation=0, ha='center', fontsize=9)
    ax.grid(axis='y', linestyle='--', alpha=0.3)

# %%

# ─────────────────────────────────────────────────────────────────────────────
# DAP-effect charts  (reuse plot_metric_with_ci_multi_grouped)
# ─────────────────────────────────────────────────────────────────────────────

def build_metrics_by_model_dap(metrics_by_dap, models, daps,
                                category: str = 'biophysical_metrics'):
    """
    Reshape metrics_by_dap[model][dap][method][metric]
    → metrics_by_model_dap[f"{model} (DAP {dap})"][category][method][metric]

    The returned dict is compatible with plot_metric_with_ci_multi_grouped.
    """
    from collections import defaultdict
    result = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for model in models:
        for dap in sorted(daps):
            key = f"{model}\n(DAP {dap})"
            if model not in metrics_by_dap or dap not in metrics_by_dap[model]:
                continue
            for method, metrics in metrics_by_dap[model][dap].items():
                for metric_name, values in metrics.items():
                    result[key][category][method][metric_name].extend(values)
    return result


def _make_dap_colors(models, daps):
    """Build model_colors for (model, dap) combo keys."""
    model_colors = {}
    gemma_models     = [m for m in models if 'gemma' in m.lower()]
    qwen_models      = [m for m in models if 'qwen'  in m.lower() and 'finetuned' not in m.lower()]
    finetuned_models = [m for m in models if 'finetuned' in m.lower()]

    gemma_base     = np.array([0.2, 0.4, 0.8])
    qwen_base      = np.array([1.0, 0.5, 0.0])
    finetuned_base = np.array([0.1, 0.7, 0.3])  # Green — matches MAE chart

    for gm in gemma_models:
        for idx, dap in enumerate(sorted(daps)):
            brightness = 1.0 - 0.55 * (idx / max(len(daps) - 1, 1))
            model_colors[f"{gm}\n(DAP {dap})"] = gemma_base * brightness

    for qm in qwen_models:
        for idx, dap in enumerate(sorted(daps)):
            brightness = 1.0 - 0.55 * (idx / max(len(daps) - 1, 1))
            model_colors[f"{qm}\n(DAP {dap})"] = qwen_base * brightness

    for fm in finetuned_models:
        for idx, dap in enumerate(sorted(daps)):
            brightness = 1.0 - 0.4 * (idx / max(len(daps) - 1, 1))
            model_colors[f"{fm}\n(DAP {dap})"] = finetuned_base * brightness

    return model_colors


def plot_comparison_charts_dap_mae(metrics_by_dap, models=None, daps=None,
                                    save_dir=None, file_stem="dap_mae_comparison", compact=False,
                                    show_mean_guess=False, results_for_naive=None, mode='full'):
    """
    DAP-effect MAE charts using plot_metric_with_ci_multi_grouped.
    X-axis: 5 Methods.  Bars: grouped by (model, DAP) inside each method.
    mode: 'full' (5 rows, includes Biophysical) or 'partial' (3 rows, excludes Biophysical)
    """
    global MODEL_NAMES

    if models is None:
        # Filter: Exclude Gemma models to keep chart clean
        models = [m for m in largest_models if 'gemma' not in m.lower()]
    if daps is None:
        daps = sorted(dap_values)

    mbd = build_metrics_by_model_dap(metrics_by_dap, models, daps)
    model_dap_keys = [f"{m}\n(DAP {d})" for m in models for d in sorted(daps)]
    model_colors   = _make_dap_colors(models, daps)

    # Inject Blind Baseline (No-Image)
    display_models = []
    if 'no_image_metrics_dict' in globals() and no_image_metrics_dict:
        display_models.append('Blind Baseline (No-Image)')
        mbd['Blind Baseline (No-Image)'] = no_image_metrics_dict
        model_colors['Blind Baseline (No-Image)'] = (0.5, 0.5, 0.5)
    display_models.extend(model_dap_keys)

    # Temporarily override MODEL_NAMES so plot_metric_with_ci_multi_grouped uses dap keys
    _orig_names = MODEL_NAMES
    MODEL_NAMES  = display_models

    try:
        n_cols = 3
        if mode == 'full':
            n_rows = 5
        else:
            n_rows = 3 # 1 row for JSON, 2 rows for Geometric (d-f, g-i)

        if compact:
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(22, 3 * n_rows))
            fig.suptitle(f'{DATASET_NAME}: DAP Effect ({mode.capitalize()}) — Absolute Error (MAE) with 95% CI',
                         fontsize=18, fontweight='bold', y=1.02)
        else:
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(22, 5 * n_rows))
            fig.suptitle(f'{DATASET_NAME}: DAP Effect ({mode.capitalize()}) — Absolute Error (MAE) with 95% CI',
                         fontsize=22, fontweight='bold', y=1.01)

        def add_hdr(y, text, line=True):
            if line and not compact:
                fig.add_artist(plt.Line2D([0.05, 0.95], [y+0.01]*2,
                                          transform=fig.transFigure, color='black', lw=1.5, ls='--'))
            if not compact:
                fig.text(0.5, y, text, ha='center', fontsize=17, fontweight='bold',
                         bbox=dict(facecolor='white', alpha=0.9, edgecolor='none'))

        # 1. JSON Evaluation Metrics
        add_hdr(0.94 if mode=='full' else 0.92, "1. JSON Evaluation Metrics", line=False)
        plot_metric_with_ci_multi_grouped(MODEL_NAMES, mbd, 'biophysical_metrics', 'syntax_errors',           axes[0,0], binary=True,  title='(a) Syntax Error Rate',            units='%',       model_colors=model_colors, compact=compact)
        plot_metric_with_ci_multi_grouped(MODEL_NAMES, mbd, 'biophysical_metrics', 'nested_key_missing_rate', axes[0,1], binary=False, title='(b) Key Missing Rate',              units='%',       model_colors=model_colors, compact=compact)
        plot_metric_with_ci_multi_grouped(MODEL_NAMES, mbd, 'biophysical_metrics', 'bleu_4_scores',           axes[0,2], binary=False, title='(c) NLP BLEU-4 (higher = better)',              model_colors=model_colors, compact=compact)

        # 2. Geometric Parameters
        add_hdr(0.75 if mode=='full' else 0.65, "2. Geometric Parameters (MAE)")
        plot_metric_with_ci_multi_grouped(MODEL_NAMES, mbd, 'biophysical_metrics', 'dap_errors',           axes[1,0], binary=False, title='(d) DAP* MAE',        ylabel='Days',  model_colors=model_colors, compact=compact)
        plot_metric_with_ci_multi_grouped(MODEL_NAMES, mbd, 'biophysical_metrics', 'plant_count_errors',   axes[1,1], binary=False, title='(e) Plant Count* MAE', ylabel='Count', model_colors=model_colors, compact=compact)
        plot_metric_with_ci_multi_grouped(MODEL_NAMES, mbd, 'biophysical_metrics', 'location_errors',  axes[1,2], binary=False, title='(f) Plant Location* Chamfer Distance',    ylabel='CD [m]', model_colors=model_colors, compact=compact)

        plot_metric_with_ci_multi_grouped(MODEL_NAMES, mbd, 'biophysical_metrics', 'sun_elevation_errors', axes[2,0], binary=False, title='(g) Sun Elevation* MAE', ylabel='Deg', model_colors=model_colors, compact=compact)
        plot_metric_with_ci_multi_grouped(MODEL_NAMES, mbd, 'biophysical_metrics', 'sun_azimuth_errors',   axes[2,1], binary=False, title='(h) Sun Azimuth* MAE',   ylabel='Deg', model_colors=model_colors, compact=compact)
        plot_metric_with_ci_multi_grouped(MODEL_NAMES, mbd, 'biophysical_metrics', 'leaf_pitch_errors',    axes[2,2], binary=False, title='(i) Leaf Pitch MAE',    ylabel='Deg', model_colors=model_colors, compact=compact)

        # 3. Biophysical Parameters (only for full mode)
        if mode == 'full':
            add_hdr(0.38, "3. Biophysical Parameters (Leaf Pitch + Chlorophyll, MAE)")
            plot_metric_with_ci_multi_grouped(MODEL_NAMES, mbd, 'biophysical_metrics', 'chlorophyll_errors',   axes[3,0], binary=False, title='(j) Chlorophyll MAE',     ylabel='μg/cm²', units=' μg/cm²', model_colors=model_colors, compact=compact)
            for ax in [axes[3,1], axes[3,2], axes[4,0], axes[4,1], axes[4,2]]:
                ax.axis('off')

        if show_mean_guess and results_for_naive:
            mg_dap = calculate_mean_guess_baseline(results_for_naive, 'dap')
            mg_count = calculate_mean_guess_baseline(results_for_naive, 'plant_count')
            mg_loc = calculate_mean_guess_baseline(results_for_naive, 'location')
            mg_elev = calculate_mean_guess_baseline(results_for_naive, 'sun_elevation')
            mg_azi = calculate_mean_guess_baseline(results_for_naive, 'sun_azimuth')
            mg_pitch = calculate_mean_guess_baseline(results_for_naive, 'leaf_pitch')
            
            _add_baselines(axes[1,0], mg_dap, units="d", label_in_legend=True)
            _add_baselines(axes[1,1], mg_count)
            _add_baselines(axes[1,2], mg_loc, units="m")
            _add_baselines(axes[2,0], mg_elev, units="°")
            _add_baselines(axes[2,1], mg_azi, units="°")
            _add_baselines(axes[2,2], mg_pitch, units="°")
            
            if mode == 'full':
                mg_chloro = calculate_mean_guess_baseline(results_for_naive, 'chlorophyll')
                
                _add_baselines(axes[3,0], mg_chloro, units=" μg/cm²")
                for ax in [axes[3,1], axes[3,2], axes[4,0], axes[4,1], axes[4,2]]:
                    ax.axis('off')

        # Legend — Colorbars for DAP per model
        import matplotlib as mpl
        cb_height = 0.015 if compact else 0.01 # position colorbars
        
        families = []
        if 'Blind Baseline (No-Image)' in display_models:
            families.append(("Blind Baseline", ['Blind Baseline (No-Image)'], [(0.5, 0.5, 0.5)]))
        
        for m in models:
            fam_colors = [model_colors[f"{m}\n(DAP {d})"] for d in daps]
            families.append((m, [f"{m}\n({d})" for d in daps], fam_colors))
        
        n_fams = len(families)
        cb_w = 0.20
        start_x = 0.5 - (n_fams * cb_w + (n_fams - 1) * 0.05) / 2
        
        for i, (model, labels, colors) in enumerate(families):
            cax = fig.add_axes([start_x + i * (cb_w + 0.05), 0.98 if mode=='full' else 0.97, cb_w, cb_height])
            if model == "Blind Baseline":
                # Simple gray patch
                cax.barh([0], [1], color=colors[0], alpha=0.8)
                cax.set_yticks([]); cax.set_xticks([0.5]); cax.set_xticklabels(['']) # tick label blank
                cax.set_title(model, fontsize=10, pad=3)
                continue
                
            cmap = mpl.colors.ListedColormap([list(c) + [0.8] for c in colors])
            bounds = list(range(len(labels) + 1))
            norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
            cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, orientation='horizontal')
            cb.set_ticks([j + 0.5 for j in range(len(labels))])
            cb.set_ticklabels([l.split('(')[-1].replace(')', '') for l in labels])
            
            clean_name = _get_model_display_name(model)
            cb.set_label(f'{clean_name} (DAP)', fontsize=12, labelpad=5)
            cb.ax.tick_params(labelsize=10)

        # Combined Footnotes
        err_msg = "Error bars = 95% CI | same hue = same model, darker = later DAP"
        if show_mean_guess:
            err_msg += " | Blue dash-dotted line: Mean guess baseline"

        fig.text(0.05, 0.01, "*In the +Grounding method, DAP, plant count, plant locations, sun elevation, and sun azimuth are provided",
                 ha='left', fontsize=11, fontweight='bold', color='darkblue')
        fig.text(0.95, 0.01, err_msg, ha='right', fontsize=11, style='italic')

        plt.tight_layout(rect=[0.0, 0.03, 1.0, 0.94])
        fig.subplots_adjust(hspace=0.5)

        if save_dir:
            from pathlib import Path
            out = Path(save_dir); out.mkdir(parents=True, exist_ok=True)
            fig.savefig(out / f"{file_stem}.png", dpi=300, bbox_inches='tight')
            fig.savefig(out / f"{file_stem}.pdf",           bbox_inches='tight')
            print(f"✓ Saved: {out / file_stem}.png / .pdf")

    finally:
        MODEL_NAMES = _orig_names   # always restore


# DAP MAE half-size (Full version)
plot_comparison_charts_dap_mae(
    metrics_by_dap,
    save_dir=FIGURES_OUTPUT,
    file_stem=f"{DATASET_NAME}_dap_mae_comparison_half_size_full",
    compact=True,
    show_mean_guess=True,
    results_for_naive=metrics_by_model[MODEL_NAMES[-1]].get('eval_results', []) if MODEL_NAMES and metrics_by_model[MODEL_NAMES[-1]].get('eval_results', []) else None,
    mode='full'
)

# DAP MAE half-size (Partial version)
plot_comparison_charts_dap_mae(
    metrics_by_dap,
    save_dir=FIGURES_OUTPUT,
    file_stem=f"{DATASET_NAME}_dap_mae_comparison_half_size_partial",
    compact=True,
    show_mean_guess=True,
    results_for_naive=metrics_by_model[MODEL_NAMES[-1]].get('eval_results', []) if MODEL_NAMES and metrics_by_model[MODEL_NAMES[-1]].get('eval_results', []) else None,
    mode='partial'
)



def plot_comparison_charts_dap_mae_subset(metrics_by_dap, models=None, daps=None,
                                          save_dir=None, file_stem="dap_mae_subset_comparison",
                                          results_for_naive=None):
    """
    Focused DAP-effect MAE charts with baselines.
    """
    global MODEL_NAMES

    if models is None:
        models = largest_models
    if daps is None:
        daps = sorted(dap_values)

    mbd = build_metrics_by_model_dap(metrics_by_dap, models, daps)
    model_dap_keys = [f"{m}\n(DAP {d})" for m in models for d in sorted(daps)]
    model_colors   = _make_dap_colors(models, daps)

    # Inject Blind Baseline (No-Image)
    display_models = []
    if 'no_image_metrics_dict' in globals() and no_image_metrics_dict:
        display_models.append('Blind Baseline (No-Image)')
        mbd['Blind Baseline (No-Image)'] = no_image_metrics_dict
        model_colors['Blind Baseline (No-Image)'] = (0.5, 0.5, 0.5)
    display_models.extend(model_dap_keys)

    _orig_names = MODEL_NAMES
    MODEL_NAMES  = display_models

    try:
        n_cols, n_rows = 3, 1
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(22, 7))
        fig.suptitle(f'Key Biophysical Metrics by DAP — Absolute Error (MAE) with 95% CI', 
                     fontsize=24, fontweight='bold', y=1.12)

        # (a) DAP MAE
        plot_metric_with_ci_multi_grouped(MODEL_NAMES, mbd, 'biophysical_metrics', 'dap_errors',           axes[0], binary=False, title='(a) DAP MAE',        ylabel='Days',  model_colors=model_colors)
        
        # (b) Plant Count MAE
        plot_metric_with_ci_multi_grouped(MODEL_NAMES, mbd, 'biophysical_metrics', 'plant_count_errors',   axes[1], binary=False, title='(b) Plant Count MAE', ylabel='Count', model_colors=model_colors)
        
        # (c) Plant Location Chamfer Distance
        plot_metric_with_ci_multi_grouped(MODEL_NAMES, mbd, 'biophysical_metrics', 'location_errors',     axes[2], binary=False, title='(c) Plant Location Chamfer Distance',     ylabel='CD [m]', model_colors=model_colors)

        # (a) DAP
        mg = calculate_mean_guess_baseline(results_for_naive, 'dap') if results_for_naive else None
        _add_baselines(axes[0], mg, units="d")

        # (b) Count
        mg = calculate_mean_guess_baseline(results_for_naive, 'plant_count') if results_for_naive else None
        _add_baselines(axes[1], mg)

        # (c) Location
        mg = calculate_mean_guess_baseline(results_for_naive, 'location') if results_for_naive else None
        _add_baselines(axes[2], mg, units="m")

        # Legend 
        handles, labels = axes[0].get_legend_handles_labels()
        
        # Add baseline handles to legend
        from matplotlib.lines import Line2D
        handles.append(Line2D([0], [0], color='blue', lw=2, ls='-.'))
        labels.append('Mean Guess Baseline')

        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.05),
                   ncol=5, fontsize=10, frameon=True, edgecolor='black')

        plt.tight_layout()
        if save_dir:
            from pathlib import Path
            out = Path(save_dir); out.mkdir(parents=True, exist_ok=True)
            fig.savefig(out / f"{file_stem}.png", dpi=300, bbox_inches='tight')
            fig.savefig(out / f"{file_stem}.pdf",           bbox_inches='tight')
            print(f"✓ Saved: {out / file_stem}.png / .pdf")

    finally:
        MODEL_NAMES = _orig_names

# plot_comparison_charts_dap_mae_subset(
#     metrics_by_dap,
#     save_dir=FIGURES_OUTPUT,
#     file_stem=f"{DATASET_NAME}_dap_mae_subset_comparison"
# )


# %%

def plot_comparison_charts_dap_smape(metrics_by_dap, models=None, daps=None,
                                     save_dir=None, file_stem="dap_smape_comparison"):
    """
    DAP-effect sMAPE charts using plot_metric_with_ci_multi_grouped.
    Uses _pe suffixed keys; units='%' scales fractional PE → %.
    X-axis: 5 Methods.  Bars: grouped by (model, DAP) inside each method.
    """
    global MODEL_NAMES

    if models is None:
        models = largest_models
    if daps is None:
        daps = sorted(dap_values)

    mbd = build_metrics_by_model_dap(metrics_by_dap, models, daps)
    model_dap_keys = [f"{m}\n(DAP {d})" for m in models for d in sorted(daps)]
    model_colors   = _make_dap_colors(models, daps)

    # Inject Blind Baseline (No-Image)
    display_models = []
    if 'no_image_metrics_dict' in globals() and no_image_metrics_dict:
        display_models.append('Blind Baseline (No-Image)')
        mbd['Blind Baseline (No-Image)'] = no_image_metrics_dict
        model_colors['Blind Baseline (No-Image)'] = (0.5, 0.5, 0.5)
    display_models.extend(model_dap_keys)

    _orig_names = MODEL_NAMES
    MODEL_NAMES  = display_models

    # sMAPE metrics: (pe_key, panel_letter, display_title, ylabel)
    smape_specs = [
        ('dap_errors_pe',            'a', 'DAP* sMAPE',             'Days'),
        ('plant_count_errors_pe',    'b', 'Plant Count* sMAPE',     'Count'),
        ('location_errors',           'c', 'Location CD',            'm'),
        ('sun_elevation_errors',     'd', 'Sun Elevation MAE',      'Deg'),
        ('sun_azimuth_errors',       'e', 'Sun Azimuth MAE',        'Deg'),
        ('leaf_pitch_errors',        'f', 'Leaf Pitch MAE',         'Deg'),
        ('chlorophyll_errors_pe',    'g', 'Chlorophyll sMAPE',      'μg/cm²'),
    ]

    try:
        n_cols = 3
        n_rows = int(np.ceil(len(smape_specs) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(22, 5 * n_rows))
        axes_flat = axes.flatten()

        fig.suptitle(f'{DATASET_NAME}: DAP Effect — Relative Error (sMAPE) with 95% CI',
                     fontsize=22, fontweight='bold', y=1.01)

        for idx, (pe_key, letter, title, ylabel) in enumerate(smape_specs):
            ax = axes_flat[idx]
            plot_metric_with_ci_multi_grouped(
                MODEL_NAMES, mbd, 'biophysical_metrics', pe_key, ax,
                binary=False,
                title=f'({letter}) {title}',
                ylabel=f'sMAPE (%) — {ylabel}' if ylabel else 'sMAPE (%)',
                units='%',
                model_colors=model_colors,
            )
            # Reference lines: 10% (good), 20% (acceptable)
            ax.axhline(10, color='green',  ls=':', lw=1, alpha=0.5, label='_nolegend_')
            ax.axhline(20, color='orange', ls=':', lw=1, alpha=0.5, label='_nolegend_')

        # Hide unused axes
        for idx in range(len(smape_specs), len(axes_flat)):
            axes_flat[idx].axis('off')

        # Legend — using colorbars for consistency with MAE version
        import matplotlib as mpl
        cb_width = 0.20
        cb_height = 0.015
        
        families = []
        if 'Blind Baseline (No-Image)' in display_models:
            families.append(("Blind Baseline", ['Blind Baseline (No-Image)'], [(0.5, 0.5, 0.5)]))
        
        for m in models:
            fam_colors = [model_colors[f"{m}\n(DAP {d})"] for d in daps]
            families.append((m, [f"{m}\n({d})" for d in daps], fam_colors))
        
        n_fams = len(families)
        start_x = 0.5 - (n_fams * cb_width + (n_fams - 1) * 0.05) / 2
        
        for i, (model, labels, colors) in enumerate(families):
            cax = fig.add_axes([start_x + i * (cb_width + 0.05), 0.98, cb_width, cb_height])
            if model == "Blind Baseline":
                cax.barh([0], [1], color=colors[0], alpha=0.8)
                cax.set_yticks([]); cax.set_xticks([0.5]); cax.set_xticklabels(['Text'])
                cax.set_title(model, fontsize=10, pad=3)
                continue
                
            cmap = mpl.colors.ListedColormap([list(c) + [0.8] for c in colors])
            bounds = list(range(len(labels) + 1))
            norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
            cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, orientation='horizontal')
            cb.set_ticks([j + 0.5 for j in range(len(labels))])
            cb.set_ticklabels([l.split('(')[-1].replace(')', '') for l in labels])
            clean_name = model.split('/')[-1]
            cb.set_label(f'{clean_name} (DAP)', fontsize=12, labelpad=5)
            cb.ax.tick_params(labelsize=10)

        fig.text(0.05, 0.01,
                 "*In +Grounding: DAP, plant count, and first 5 plant locations are given  |  "
                 "sMAPE = Mean(|pred − actual| / |actual|) × 100%",
                 ha='left', fontsize=10, fontweight='bold', color='darkblue')
        fig.text(0.95, 0.01,
                 "Error bars = 95% CI  |  green dash = 10%, orange dash = 20%",
                 ha='right', fontsize=10, style='italic')

        plt.tight_layout(rect=[0.0, 0.03, 1.0, 0.95])
        fig.subplots_adjust(hspace=0.5)

        if save_dir:
            from pathlib import Path
            out = Path(save_dir); out.mkdir(parents=True, exist_ok=True)
            fig.savefig(out / f"{file_stem}.png", dpi=300, bbox_inches='tight')
            fig.savefig(out / f"{file_stem}.pdf",           bbox_inches='tight')
            print(f"✓ Saved: {out / file_stem}.png / .pdf")

    finally:
        MODEL_NAMES = _orig_names


# ── DAP sMAPE comparison (disabled) ──
# plot_comparison_charts_dap_smape(
#     metrics_by_dap,
#     save_dir=FIGURES_OUTPUT,
#     file_stem=f"{DATASET_NAME}_dap_smape_comparison"
# )


# %% [markdown]
# ## Solar Position Calculator
# 
# Function to calculate sun elevation and azimuth angles based on date, time, latitude, and longitude.

# %%
from datetime import datetime, timezone
import math

# (calculate_sun_position and calculate_sun_position_bulk are now imported from scripts/prompt_generation.py)


# %% [markdown]
# Drone image capture times or in the orthophoto name
# Evaluation result: notebooks/evaluation_results/real_ortho
# Orthophotos: data/raw/2025_Davis/real_data/daps
# 

# %%

import re
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache

# ─────────────────────────────────────────────────────────────────────────────
# Constants for real_ortho evaluation
# ─────────────────────────────────────────────────────────────────────────────
PLANTING_DATE        = date(2025, 5, 27)
DAVIS_TIMEZONE_STR   = "America/Los_Angeles"
COCO_DAP_REFERENCE   = 10
REAL_ORTHO_GEOJSON   = PROJECT_ROOT / "data/raw/2025_Davis/Plot-Boundary-WGS84.geojson"
REAL_ORTHO_DAPS      = PROJECT_ROOT / "data/raw/2025_Davis/real_data/daps"
COCO_ANNOTATIONS_DIR = PROJECT_ROOT / "data/raw/2025_Davis/real_data/2025-06-06/patches"


# ─────────────────────────────────────────────────────────────────────────────
# 1. GeoJSON helpers
# ─────────────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def _load_geojson(geojson_path: str) -> list:
    with open(geojson_path, "r") as f:
        gj = json.load(f)
    return gj["features"]


# (_haversine_m is now imported from scripts/prompt_generation.py)



# (get_plot_centroid is now imported from scripts/prompt_generation.py)



# (get_plot_dimensions_meters is now imported from scripts/prompt_generation.py)



# ─────────────────────────────────────────────────────────────────────────────
# 2. Pixel → meter coordinate conversion
# ─────────────────────────────────────────────────────────────────────────────
def pixels_to_meters(px: float, py: float,
                     img_w_px: int, img_h_px: int,
                     plot_w_m: float, plot_h_m: float) -> tuple:
    """
    Convert pixel (px, py) to physical metres within the plot.
    
    Must match the coordinate conversion used in the generative prompt:
        x_m = (rx - 0.5) * plot_w_m
        y_m = -(ry - 0.5) * plot_h_m
    where rx = px / img_w_px, ry = py / img_h_px.

    Returns:
        (x_m, y_m) in metres relative to the center of the plot image.
    """
    rx = px / img_w_px
    ry = py / img_h_px
    x_m = (rx - 0.5) * plot_w_m
    y_m = -(ry - 0.5) * plot_h_m
    return (x_m, y_m)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Flight datetime from TIF filename
# ─────────────────────────────────────────────────────────────────────────────
_TIF_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})-(\d{2}):(\d{2}):(\d{2})-RGB\.tif$")


# (get_flight_datetime_for_dap is now imported from scripts/prompt_generation.py)



# ─────────────────────────────────────────────────────────────────────────────
# 4. GT sun position from image filename
# ─────────────────────────────────────────────────────────────────────────────
_STEM_PATTERN = re.compile(r"^dap_(\d+)_plot_(\d+)_(\d+)_\d+$")


# (get_gt_sun_position_from_filename is now imported from scripts/prompt_generation.py)



# ─────────────────────────────────────────────────────────────────────────────
# 5. GT plant info from LabelMe JSON  (pixel coords + image size)
# ─────────────────────────────────────────────────────────────────────────────
def _load_labelme_json(json_path: Path) -> tuple:
    """
    Parse LabelMe 5.x JSON.

    Returns:
        (plants, img_w_px, img_h_px)
        plants: list of {'x_px', 'y_px', 'bbox_px'}
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    img_w_px = data.get("imageWidth",  0)
    img_h_px = data.get("imageHeight", 0)

    plants = []
    for shape in data.get("shapes", []):
        if shape.get("shape_type") != "rectangle":
            continue
        pts = shape.get("points", [])
        if len(pts) < 2:
            continue
        x1, y1 = pts[0]
        x2, y2 = pts[1]
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        plants.append({
            "x_px": cx, "y_px": cy,
            "bbox_px": [min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1)]
        })
    return plants, img_w_px, img_h_px


@lru_cache(maxsize=None)
def _get_cached_plant_info(annotations_dir: str, row: int, col: int,
                            reference_dap: int) -> tuple:
    """Load and cache LabelMe JSON; returns (plants, img_w_px, img_h_px)."""
    json_path = Path(annotations_dir) / f"dap_{reference_dap}_plot_{row}_{col}_orig.json"
    if not json_path.exists():
        return ([], 0, 0)
    return _load_labelme_json(json_path)


def get_gt_plant_info_from_coco(row: int, col: int,
                                 annotations_dir: Path = COCO_ANNOTATIONS_DIR,
                                 geojson_path: Path = REAL_ORTHO_GEOJSON,
                                 reference_dap: int = COCO_DAP_REFERENCE) -> tuple:
    """
    Return GT plant locations converted from pixels to **meters**.

    Steps:
        1. Load LabelMe JSON → pixel centers + image dimensions
        2. Get plot physical size from GeoJSON (haversine)
        3. Scale: x_m = x_px / img_w * plot_w_m, y_m = y_px / img_h * plot_h_m

    Returns:
        (count, plants_m, plot_w_m, plot_h_m)
        plants_m : list of {'x': x_m, 'y': y_m}  — metre coords
        (None, [], None, None) if annotation not found.
    """
    plants_px, img_w_px, img_h_px = _get_cached_plant_info(
        str(annotations_dir), row, col, reference_dap
    )
    if not plants_px or img_w_px == 0 or img_h_px == 0:
        return (None, [], None, None)

    try:
        plot_w_m, plot_h_m = get_plot_dimensions_meters(str(geojson_path), row, col)
    except ValueError as e:
        print(f"⚠ Plot dimensions lookup failed (row={row}, col={col}): {e}")
        return (None, [], None, None)

    plants_m = [
        {
            "x": pixels_to_meters(p["x_px"], p["y_px"], img_w_px, img_h_px, plot_w_m, plot_h_m)[0],
            "y": pixels_to_meters(p["x_px"], p["y_px"], img_w_px, img_h_px, plot_w_m, plot_h_m)[1],
        }
        for p in plants_px
    ]
    return (len(plants_m), plants_m, plot_w_m, plot_h_m)


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostic
# ─────────────────────────────────────────────────────────────────────────────
def _diagnose_coco_annotations(annotations_dir: Path = COCO_ANNOTATIONS_DIR):
    json_files = sorted(annotations_dir.glob(f"dap_{COCO_DAP_REFERENCE}_plot_*_orig.json"))
    print(f"Annotation dir  : {annotations_dir}")
    print(f"DAP-{COCO_DAP_REFERENCE} JSON files found: {len(json_files)}")
    for jf in json_files[:6]:
        plants, iw, ih = _load_labelme_json(jf)
        print(f"  {jf.name:45s}  → {len(plants)} plants  img={iw}×{ih}px")
    if len(json_files) > 6:
        print(f"  ... ({len(json_files) - 6} more)")


print("✓ Real-ortho GT helper functions defined")
print("  · get_plot_centroid         — GeoJSON → (lat, lon)")
print("  · get_plot_dimensions_meters— GeoJSON → (width_m, height_m)  [haversine]")
print("  · pixels_to_meters          — pixel → physical metres")
print("  · get_flight_datetime_for_dap — TIF filename → UTC datetime")
print("  · get_gt_sun_position_from_filename — pvlib + GeoJSON")
print("  · get_gt_plant_info_from_coco       — LabelMe JSON → metre coords")
print()
print("Running annotation diagnostic...")
_diagnose_coco_annotations()

# Sanity check
_test_stem = "dap_49_plot_3_4_0000"
_el, _az = get_gt_sun_position_from_filename(_test_stem)
if _el is not None:
    print(f"\nSanity check [{_test_stem}]:")
    print(f"  Sun Elevation : {_el:.2f}°")
    print(f"  Sun Azimuth   : {_az:.2f}°")

_cnt, _plants_m, _pw, _ph = get_gt_plant_info_from_coco(row=3, col=4)
if _cnt:
    print(f"\nPlot (row=3, col=4): {_pw:.3f} m × {_ph:.3f} m")
    print(f"  Plant count: {_cnt}")
    print(f"  First plant (metres): x={_plants_m[0]['x']:.3f} m, y={_plants_m[0]['y']:.3f} m")


# %%

def evaluate_biophysical_accuracy_real_ortho(
    results: list,
    geojson_path: Path = REAL_ORTHO_GEOJSON,
    daps_dir: Path = REAL_ORTHO_DAPS,
    annotations_dir: Path = COCO_ANNOTATIONS_DIR,
    planting_date: date = PLANTING_DATE,
) -> tuple:
    """
    Biophysical accuracy evaluation for real_ortho dataset.

    Available GT (derived automatically):
        • DAP              — parsed from image filename
        • Plant count      — from LabelMe JSON (DAP-10 annotations propagated)
        • Plant locations  — LabelMe JSON pixel coords → metres via GeoJSON plot dims
        • Sun elevation / azimuth — pvlib + GeoJSON centroid + TIF flight time

    Not available (no GT → np.nan):
        Chlorophyll, leaf pitch, flower probability, camera, soil, plot dims, BLEU

    Location sMAPE reference scale: (plot_w_m + plot_h_m) / 2
    """
    metrics_by_method = defaultdict(lambda: defaultdict(list))
    error_count = 0
    _sun_cache: dict = {}

    for result in results:
        if not result.success or not result.generated:
            continue

        try:
            method = result.method_name
            gen    = result.generated
            stem   = result.image_path.stem   # e.g. "dap_49_plot_3_4_0000"

            m = _STEM_PATTERN.match(stem)
            if m is None:
                continue
            dap_val = int(m.group(1))
            row_val = int(m.group(2))
            col_val = int(m.group(3))

            # ── GT values ────────────────────────────────────────────────────
            gt_dap = dap_val

            # Sun position (cached per dap/row/col)
            cache_key = (dap_val, row_val, col_val)
            if cache_key not in _sun_cache:
                _sun_cache[cache_key] = get_gt_sun_position_from_filename(
                    stem, geojson_path, daps_dir, planting_date
                )
            gt_sun_el, gt_sun_az = _sun_cache[cache_key]

            # Plant count / locations in metres (from LabelMe JSON + GeoJSON plot dims)
            gt_plant_count, gt_plants, plot_w_m, plot_h_m = get_gt_plant_info_from_coco(
                row_val, col_val, annotations_dir, geojson_path
            )

            # ── Generated values ──────────────────────────────────────────────
            gen_dap = safe_extract_nested(gen, ['metadata', 'dap'])
            if gen_dap is None:
                gen_dap = safe_extract_nested(gen, ['field', 'plant_age'])
            gen_sun_el = safe_extract_nested(gen, ['environment', 'sun', 'elevation_degrees'])
            if gen_sun_el is None:
                gen_sun_el = safe_extract_nested(gen, ['sun_position', 'elevation_degrees'])
            gen_sun_az = safe_extract_nested(gen, ['environment', 'sun', 'azimuth_degrees'])
            if gen_sun_az is None:
                gen_sun_az = safe_extract_nested(gen, ['sun_position', 'azimuth_degrees'])

            def extract_all_plants_gen(data):
                """Extract plants from field.plots[].plants[] or field.plants[]"""
                plots = safe_extract_nested(data, ['field', 'plots'])
                if plots and isinstance(plots, list):
                    all_p = []
                    for plot in plots:
                        if isinstance(plot, dict):
                            p = plot.get('plants', [])
                            if isinstance(p, list):
                                all_p.extend(p)
                    return all_p
                # fallback: field.plants
                plants = safe_extract_nested(data, ['field', 'plants'], [])
                return plants if isinstance(plants, list) else []

            gen_plants = extract_all_plants_gen(gen)
            gen_plant_count = len(gen_plants) if gen_plants else to_numeric(
                safe_extract_nested(gen, ['field', 'plant_count']), None
            )

            # ── Error computation ─────────────────────────────────────────────
            def add_err(metric_key, gt_val, gen_val, circular=False):
                gt_n = to_numeric(gt_val)
                gn_n = to_numeric(gen_val)
                if gt_n is not None and gn_n is not None:
                    diff = abs(gn_n - gt_n)
                    if circular:
                        diff %= 360
                        if diff > 180: diff = 360 - diff
                    metrics_by_method[method][metric_key].append(diff)
                    
                    # Angles don't use PE
                    if metric_key in ('sun_azimuth_errors', 'sun_elevation_errors', 'leaf_pitch_errors'):
                        return
                    
                    if gt_n != 0:
                        metrics_by_method[method][f"{metric_key}_pe"].append(diff / abs(gt_n))

            add_err('dap_errors',           gt_dap,         gen_dap)
            add_err('plant_count_errors',   gt_plant_count, gen_plant_count)
            add_err('sun_elevation_errors', gt_sun_el,      gen_sun_el)
            add_err('sun_azimuth_errors',   gt_sun_az,      gen_sun_az, circular=True)

            # ── Location error – symmetric Chamfer Distance (metres) ──────────
            if gt_plants and gen_plants:
                cd_m = chamfer_distance(gt_plants, gen_plants)
                if cd_m is not None:
                    metrics_by_method[method]['location_errors'].append(cd_m)

            metrics_by_method[method]['image_path'].append(stem)

        except Exception as e:
            error_count += 1
            print(f"❌ [{result.image_path.stem}] {type(e).__name__}: {e}")
            continue

    if error_count:
        print(f"\n⚠️  Total errors: {error_count}")

    # ── Summary statistics ────────────────────────────────────────────────────
    nan_keys = [
        'chlorophyll_errors',
        'leaf_pitch_errors',
    ]

    summary = {}
    for method, metrics in metrics_by_method.items():
        summary[method] = {}

        for metric_name, values in metrics.items():
            if metric_name.endswith('_pe') or metric_name == 'image_path' or not values:
                continue
            valid = [v for v in values if v is not None]
            if not valid:
                continue
            summary[method][f'{metric_name}_mae']  = float(np.mean(valid))
            summary[method][f'{metric_name}_rmse'] = float(np.sqrt(np.mean(np.array(valid) ** 2)))
            summary[method][f'{metric_name}_std']  = float(np.std(valid))
            pe_key = f'{metric_name}_pe'
            if pe_key in metrics and metrics[pe_key]:
                valid_pe = [v for v in metrics[pe_key] if v is not None]
                summary[method][f'{metric_name}_smape'] = float(np.mean(valid_pe) * 100) if valid_pe else np.nan
            else:
                summary[method][f'{metric_name}_smape'] = np.nan

        for k in nan_keys:
            for suffix in ('_mae', '_rmse', '_std', '_smape'):
                summary[method].setdefault(f'{k}{suffix}', np.nan)

        summary[method]['n_evaluated'] = len(metrics.get('image_path', []))

    return summary, metrics_by_method


print("✓ evaluate_biophysical_accuracy_real_ortho() ready")
print("  GT sources: DAP (filename) | Plant count+locations in metres (LabelMe+GeoJSON) | Sun pos (pvlib)")
print("  Location error: nearest-neighbour distance in metres")
print("  Location sMAPE:  dist_m / ((plot_w_m + plot_h_m) / 2) × 100%")
print("  NaN metrics: leaf pitch, chlorophyll")


# %%
# ─────────────────────────────────────────────────────────────────────────────
# real_ortho evaluation runner
# ─────────────────────────────────────────────────────────────────────────────

# Fallback: define METHOD_ORDER if not already available from earlier cells
if "METHOD_ORDER" not in dir():
    METHOD_ORDER = [
        "Method1_Baseline",
        "Method2_+Schema",
        "Method3_+FewshotJSON",
        "Method4_+FewshotImages",
        "Method5_+Grounding",
    ]

REAL_ORTHO_EVAL_OUTPUT = EVAL_ROOT / "real_ortho_20260327"

# ── Find a reference params.json from the synthetic dataset ──────────────────
# Used as the key-schema template for JSON integrity checks (real_ortho has no GT).
_ref_params = next(DATA_FOLDER.glob("*_params.json"), None)
if _ref_params is None:
    _ref_params = next(DATA_FOLDER.glob("**/*_params.json"), None)
if _ref_params is None and 'DATA_ROOT' in dir():
    _ref_params = next(DATA_ROOT.glob("**/*_params.json"), None)

if _ref_params:
    print(f"✓ Schema template (from synthetic dataset): {_ref_params.name}")
else:
    print("⚠ No *_params.json found — JSON integrity will be syntax-only")

CACHE_FILE_RO = _cache_file(REAL_ORTHO_EVAL_OUTPUT, "metrics_cache_real_ortho")

metrics_by_model_real_ortho = defaultdict(lambda: {
    'eval_results': None,
    'integrity_metrics': {},
    'integrity_summary': {},
    'ngram_summary': {},
    'biophysical_metrics': {},
    'biophysical_summary': {},
})

if args.cache_mode in {"auto", "load"} and CACHE_FILE_RO.exists():
    print(f"\n✅ Loading cached real_ortho metrics from {CACHE_FILE_RO}")
    with open(CACHE_FILE_RO, 'rb') as f:
        cached_ro = pickle.load(f)
    for k, v in cached_ro.items():
        metrics_by_model_real_ortho[k] = v
    print(f"   Loaded {len(cached_ro)} models from cache")
    # Re-load eval_results from files
    for MODEL_NAME in MODEL_NAMES:
        try:
            eval_dir = REAL_ORTHO_EVAL_OUTPUT / MODEL_NAME
            if eval_dir.exists():
                real_results = load_results_from_folder(
                    data_folder=eval_dir,
                    eval_folder=eval_dir,
                    real_ortho=True,
                    max_examples=args.max_examples,
                )
                metrics_by_model_real_ortho[MODEL_NAME]['eval_results'] = real_results
        except Exception:
            pass
else:
    for MODEL_NAME in MODEL_NAMES:
        print("\n" + "=" * 80)
        print(f"PROCESSING (real_ortho): {MODEL_NAME}")
        print("=" * 80)

        try:
            eval_dir = REAL_ORTHO_EVAL_OUTPUT / MODEL_NAME
            if not eval_dir.exists():
                print(f"  ⚠ Folder not found, skipping: {eval_dir}")
                continue

            # real_ortho=True → GT not expected, "no GT" warnings suppressed
            real_results = load_results_from_folder(
                data_folder=eval_dir,
                eval_folder=eval_dir,
                real_ortho=True,
                max_examples=args.max_examples,
            )
            metrics_by_model_real_ortho[MODEL_NAME]['eval_results'] = real_results
            print(f"  Loaded {len(real_results)} results")

            # ── 1. JSON Integrity ─────────────────────────────────────────────────
            # real_ortho=True → GT not expected, schema comes from synthetic template
            try:
                print("\n1. Evaluating JSON integrity...")
                integrity_summary_ro, integrity_metrics_ro = evaluate_json_integrity(
                    real_results,
                    reference_json_path=_ref_params,
                    real_ortho=True,
                )
            except Exception as e:
                print(f"❌ JSON integrity error: {e}")
                integrity_summary_ro, integrity_metrics_ro = {}, {}

            # ── 2. N-gram: no GT → NaN ────────────────────────────────────────────
            print("2. Skipping BLEU/ROUGE (no GT JSON for real_ortho)")
            ngram_summary_ro = {
                method: {
                    'bleu-1': np.nan, 'bleu-2': np.nan, 'bleu-4': np.nan,
                    'rouge-1': np.nan, 'rouge-2': np.nan, 'rouge-L': np.nan,
                    'n_evaluated': 0,
                }
                for method in METHOD_ORDER
            }

            # ── 3. Biophysical ────────────────────────────────────────────────────
            try:
                print("3. Evaluating biophysical accuracy (real_ortho)...")
                biophysical_summary_ro, biophysical_metrics_ro = \
                    evaluate_biophysical_accuracy_real_ortho(real_results)
            except Exception as e:
                import traceback
                print(f"❌ Biophysical error: {e}")
                traceback.print_exc()
                biophysical_summary_ro, biophysical_metrics_ro = {}, {}

            # ── Store ─────────────────────────────────────────────────────────────
            metrics_by_model_real_ortho[MODEL_NAME]['integrity_summary']   = integrity_summary_ro
            metrics_by_model_real_ortho[MODEL_NAME]['integrity_metrics']   = integrity_metrics_ro
            metrics_by_model_real_ortho[MODEL_NAME]['ngram_summary']       = ngram_summary_ro
            metrics_by_model_real_ortho[MODEL_NAME]['biophysical_summary'] = biophysical_summary_ro
            metrics_by_model_real_ortho[MODEL_NAME]['biophysical_metrics'] = biophysical_metrics_ro

            # Quick summary
            print()
            for method, stats in sorted(biophysical_summary_ro.items()):
                dap_e = stats.get('dap_errors_mae', float('nan'))
                cnt_e = stats.get('plant_count_errors_mae', float('nan'))
                el_e  = stats.get('sun_elevation_errors_mae', float('nan'))
                az_e  = stats.get('sun_azimuth_errors_mae', float('nan'))
                n     = stats.get('n_evaluated', 0)
                print(f"  [{method:30s}] n={n:3d}  DAP MAE={dap_e:5.1f}  "
                      f"Count MAE={cnt_e:5.1f}  Elev MAE={el_e:5.2f}°  Azim MAE={az_e:5.2f}°")

        except Exception as e:
            import traceback
            print(f"\n❌ CRITICAL ERROR [{MODEL_NAME}]: {type(e).__name__}: {e}")
            traceback.print_exc()
            continue

    # Save cache (exclude eval_results and lambdas)
    if args.cache_mode != "off":
        print(f"\n💾 Saving real_ortho metrics cache to {CACHE_FILE_RO}")
        cache_data_ro = {k: _make_picklable(v) for k, v in metrics_by_model_real_ortho.items()}
        with open(CACHE_FILE_RO, 'wb') as f:
            pickle.dump(cache_data_ro, f)

# ── 5-shot results removed ──────────────────────────────────────────────────


# %% [markdown]
# 
# ## Real Ortho — Bar Charts (MAE & sMAPE)
# 
# Real drone orthophoto 데이터셋 결과 시각화.  
# **Available GT**: DAP, Plant Count, Plant Location (metres), Sun Elevation/Azimuth, JSON integrity.  
# **NaN metrics**: Leaf Pitch, Chlorophyll, BLEU.
# 

# %%
# ─────────────────────────────────────────────────────────────────────────────
# Synthetic vs Real Ortho Comparison for qwen3-vl_32b
# ─────────────────────────────────────────────────────────────────────────────

import copy
import matplotlib.pyplot as plt
import numpy as np
import json
from pathlib import Path

def generate_pseudo_gt_for_real_ortho(results, template_path):
    """Generates a pseudo Ground Truth JSON for real_ortho results."""
    with open(template_path, 'r') as f:
        template = json.load(f)

    if not results:
        return
        
    for res in results:
        if not getattr(res, 'success', False) or not getattr(res, 'generated', None):
            continue
            
        image_stem = res.image_path.stem
        m = _STEM_PATTERN.match(image_stem)
        if m is None:
            continue
        dap, row, col = int(m.group(1)), int(m.group(2)), int(m.group(3))
        
        gt = copy.deepcopy(template)
        
        if 'metadata' in gt and 'dap' in gt['metadata']:
            gt['metadata']['dap'] = dap
        elif 'field' in gt and 'plant_age' in gt['field']:
            gt['field']['plant_age'] = dap
            
        el, az = get_gt_sun_position_from_filename(image_stem)
        if el is not None and az is not None:
            if 'environment' in gt and 'sun' in gt['environment']:
                gt['environment']['sun']['elevation_degrees'] = el
                gt['environment']['sun']['azimuth_degrees'] = az
            elif 'sun_position' in gt:
                gt['sun_position']['elevation_degrees'] = el
                gt['sun_position']['azimuth_degrees'] = az
                
        cnt, plants_m, pw, ph = get_gt_plant_info_from_coco(row, col)
        if cnt is not None:
            if 'field' in gt and 'plots' in gt['field'] and len(gt['field']['plots']) > 0:
                gt['field']['plots'][0]['plants'] = plants_m
                if 'layout' in gt['field']:
                    gt['field']['layout']['plot_size_x'] = pw
                    gt['field']['layout']['plot_size_y'] = ph
            elif 'field' in gt and 'plants' in gt['field']:
                gt['field']['plants'] = plants_m
                gt['field']['plot_width'] = pw
                gt['field']['plot_length'] = ph
                
        res.ground_truth_str = json.dumps(gt, indent=4)
        try:
            res.ground_truth = gt
        except Exception:
            pass

# 1. Update real_ortho qwen3-vl_32b results with pseudo GT
model_name_for_comparison = 'qwen3-vl_32b'
finetuned_model_name = 'qwen3-vl_32b_finetuned_all'


qwen_ro_results = metrics_by_model_real_ortho[model_name_for_comparison].get('eval_results', [])
finetuned_ro_results = metrics_by_model_real_ortho.get(finetuned_model_name, {}).get('eval_results', [])

# Parameter template used to build the pseudo ground truth.
# Prefer the vendored `simulator/` template, fall back to the internal checkout.
_template_path_candidates = [
    PROJECT_ROOT / "simulator/params.json",
    PROJECT_ROOT / "Digital-Crops/projects/syntheticdata_generation/params.json",
]
template_path = next(
    (p for p in _template_path_candidates if p.exists()),
    _template_path_candidates[0],
)

generate_pseudo_gt_for_real_ortho(qwen_ro_results, template_path)
evaluate_biophysical_accuracy_real_ortho(qwen_ro_results)

# ── Run JSON integrity + BLEU with pseudo GT for real_ortho ──────────────────
# Now that ground_truth is populated, we can evaluate integrity and n-gram similarity
print("\nRunning JSON integrity evaluation for real_ortho (with pseudo GT schema)...")
try:
    ro_integrity_summary, ro_integrity_metrics = evaluate_json_integrity(
        qwen_ro_results, reference_json_path=_ref_params, real_ortho=True
    )
    metrics_by_model_real_ortho[model_name_for_comparison]['integrity_summary'] = ro_integrity_summary
    metrics_by_model_real_ortho[model_name_for_comparison]['integrity_metrics'] = ro_integrity_metrics
    print("  ✓ real_ortho integrity metrics updated")
except Exception as e:
    print(f"  ⚠ Integrity eval failed: {e}")

print("Running BLEU/ROUGE evaluation for real_ortho (with pseudo GT)...")
try:
    ro_ngram_summary, ro_ngram_metrics = evaluate_ngram_similarity_fast(qwen_ro_results)
    metrics_by_model_real_ortho[model_name_for_comparison]['ngram_summary'] = ro_ngram_summary
    metrics_by_model_real_ortho[model_name_for_comparison]['ngram_metrics'] = ro_ngram_metrics
    print("  ✓ real_ortho ngram metrics updated")
except Exception as e:
    print(f"  ⚠ N-gram eval failed: {e}")

if finetuned_ro_results:
    generate_pseudo_gt_for_real_ortho(finetuned_ro_results, template_path)
    evaluate_biophysical_accuracy_real_ortho(finetuned_ro_results)

    print("\nRunning JSON integrity + BLEU for finetuned real_ortho (with pseudo GT)...")
    try:
        ft_ro_int_sum, ft_ro_int_met = evaluate_json_integrity(
            finetuned_ro_results, reference_json_path=_ref_params, real_ortho=True
        )
        metrics_by_model_real_ortho[finetuned_model_name]['integrity_summary'] = ft_ro_int_sum
        metrics_by_model_real_ortho[finetuned_model_name]['integrity_metrics'] = ft_ro_int_met
    except Exception as e:
        print(f"  ⚠ FT integrity eval failed: {e}")
    try:
        ft_ro_ng_sum, ft_ro_ng_met = evaluate_ngram_similarity_fast(finetuned_ro_results)
        metrics_by_model_real_ortho[finetuned_model_name]['ngram_summary'] = ft_ro_ng_sum
        metrics_by_model_real_ortho[finetuned_model_name]['ngram_metrics'] = ft_ro_ng_met
    except Exception as e:
        print(f"  ⚠ FT n-gram eval failed: {e}")

# 3. Load "No Image" (Ablation) results for comparison
REAL_ORTHO_ABLATION_OUTPUT = EVAL_ROOT / "real_ortho_20260327_ablation"

def load_ablation_metrics(model_dir_name):
    ablation_dir = REAL_ORTHO_ABLATION_OUTPUT / model_dir_name
    if ablation_dir.exists():
        print(f"\nLoading 'No Image' results from {ablation_dir}...")
        no_image_results = load_results_from_folder(
            data_folder=ablation_dir, eval_folder=ablation_dir, real_ortho=True
        )
        generate_pseudo_gt_for_real_ortho(no_image_results, template_path)
        _, no_img_metrics_all = evaluate_biophysical_accuracy_real_ortho(no_image_results)
        result = {'biophysical_metrics': no_img_metrics_all}
        # JSON integrity and BLEU with pseudo GT
        try:
            _, ni_integrity = evaluate_json_integrity(
                no_image_results, reference_json_path=_ref_params, real_ortho=True
            )
            result['integrity_metrics'] = ni_integrity
        except Exception as e:
            print(f"  ⚠ No-Image integrity eval failed: {e}")
        try:
            _, ni_ngram = evaluate_ngram_similarity_fast(no_image_results)
            result['ngram_metrics'] = ni_ngram
        except Exception as e:
            print(f"  ⚠ No-Image n-gram eval failed: {e}")
        return result
    else:
        print(f"⚠ Ablation folder not found: {ablation_dir}")
        return None

no_image_metrics_dict = load_ablation_metrics(model_name_for_comparison)
no_image_metrics_dict_ft = load_ablation_metrics(finetuned_model_name) if finetuned_model_name else None

# ── 5-shot real_ortho results removed ───────────────────────────────────────

# 3. Plot Comparison using the generalized CI plotting function


def plot_synthetic_vs_real_generalized(model_name, finetuned_model_name=None):
    syn  = metrics_by_model.get(model_name, {})
    real = metrics_by_model_real_ortho.get(model_name, {})
    
    label_syn_base = 'Synthetic target \n (Synthetic 3 shot)'
    label_real_base = 'Real target \n  (Synthetic 3 shot)'
    label_blind = 'Blind guess (no image, real ground truth)'
    
    wrapper_metrics = {
        label_syn_base: syn,
        label_real_base: real,
        label_blind: no_image_metrics_dict
    }
    datasets = [label_syn_base, label_real_base, label_blind]
    
    colors = {
        label_syn_base: (0.2, 0.4, 0.8),       # Blue
        label_real_base: (1.0, 0.5, 0.0),      # Orange
        label_blind: (0.5, 0.5, 0.5)           # Gray
    }
    
    if finetuned_model_name:
        ft_syn = metrics_by_model.get(finetuned_model_name, {})
        ft_real = metrics_by_model_real_ortho.get(finetuned_model_name, {})
        
        label_syn_ft = 'Synthetic target \n (LoRa finetuned)'
        label_real_ft = 'Real target \n  (LoRa finetuned)'
        
        wrapper_metrics[label_syn_ft] = ft_syn
        wrapper_metrics[label_real_ft] = ft_real
        datasets.insert(2, label_syn_ft)
        datasets.insert(3, label_real_ft)
        colors[label_syn_ft] = (0.2, 0.6, 0.9) # Cyan
        colors[label_real_ft] = (0.1, 0.7, 0.3) # Green

    # Extract all results to calculate Naive Baseline
    all_results = metrics_by_model[model_name].get('eval_results', [])

    fig, axes = plt.subplots(1, 5, figsize=(28, 6.5))
    
    # (a) DAP sMAPE
    plot_metric_with_ci_multi_grouped(
        models=datasets, metrics_by_model=wrapper_metrics, 
        category='biophysical_metrics', metric_name='dap_errors_pe', 
        ax=axes[0], binary=False, title='(a) DAP sMAPE', ylabel='sMAPE (%)', units="%", model_colors=colors
    )
    mg = calculate_mean_guess_baseline(all_results, 'dap', as_percent=True)
    _add_baselines(axes[0], mg, units="")

    # (b) Plant Count sMAPE
    plot_metric_with_ci_multi_grouped(
        models=datasets, metrics_by_model=wrapper_metrics, 
        category='biophysical_metrics', metric_name='plant_count_errors_pe', 
        ax=axes[1], binary=False, title='(b) Plant Count sMAPE', units="%", model_colors=colors
    )
    mg = calculate_mean_guess_baseline(all_results, 'plant_count', as_percent=True)
    _add_baselines(axes[1], mg, units="")

    # (c) Plant Location Chamfer Distance
    plot_metric_with_ci_multi_grouped(
        models=datasets, metrics_by_model=wrapper_metrics, 
        category='biophysical_metrics', metric_name='location_errors', 
        ax=axes[2], binary=False, title='(c) Plant Location Chamfer Distance', units="m", model_colors=colors
    )
    mg = calculate_mean_guess_baseline(all_results, 'location')
    _add_baselines(axes[2], mg, units="")

    # (d) Sun Elev MAE
    plot_metric_with_ci_multi_grouped(
        models=datasets, metrics_by_model=wrapper_metrics, 
        category='biophysical_metrics', metric_name='sun_elevation_errors', 
        ax=axes[3], binary=False, title='(d) Sun Elev MAE', units="", model_colors=colors
    )
    mg = calculate_mean_guess_baseline(all_results, 'sun_elevation')
    _add_baselines(axes[3], mg, units="°")

    # (e) Sun Azimuth MAE
    plot_metric_with_ci_multi_grouped(
        models=datasets, metrics_by_model=wrapper_metrics, 
        category='biophysical_metrics', metric_name='sun_azimuth_errors', 
        ax=axes[4], binary=False, title='(e) Sun Azimuth MAE', units="", model_colors=colors
    )
    mg = calculate_mean_guess_baseline(all_results, 'sun_azimuth')
    _add_baselines(axes[4], mg, units="°")
    
    for ax in axes.flatten():
        leg = ax.get_legend()
        if leg: leg.remove()

    plt.tight_layout(rect=[0, 0, 1, 0.85])
    
    fig.suptitle(f"{model_name}: Synthetic vs Real Ortho Performance (Relative Error)", 
                 fontsize=24, fontweight='bold', y=0.98)
    
    from matplotlib.lines import Line2D
    custom_lines = [Line2D([0], [0], color=colors[d], lw=7) for d in datasets]
    custom_lines.append(Line2D([0], [0], color='blue', lw=2, ls='-.'))
    
    legend_labels = list(datasets)
    legend_labels.append('Mean guess')
    
    fig.legend(custom_lines, legend_labels, loc='upper center', 
               bbox_to_anchor=(0.5, 0.93), ncol=len(custom_lines), fontsize=16, frameon=True, edgecolor='black')
               
    out_dir = FIGURES_OUTPUT
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{model_name}_synthetic_vs_real_ortho.png"
    pdf_path = out_dir / f"{model_name}_synthetic_vs_real_ortho.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"✓ Saved Synthetic vs Real comparison: {png_path}")

# ── sMAPE version Synthetic vs Real (disabled) ──
# plot_synthetic_vs_real_generalized(model_name_for_comparison, finetuned_model_name)


# %%
# ─────────────────────────────────────────────────────────────────────────────
# Synthetic vs Real Ortho Comparison — MAE version
# ─────────────────────────────────────────────────────────────────────────────

def plot_synthetic_vs_real_mae(model_name, finetuned_model_name=None):
    syn  = metrics_by_model.get(model_name, {})
    real = metrics_by_model_real_ortho.get(model_name, {})
    
    datasets = [
        'Base Model (Synth)', 'Base Model (Real)', 'Base Model (No Image)'
    ]
    wrapper_metrics = {
        'Base Model (Synth)': syn,
        'Base Model (Real)': real,
        'Base Model (No Image)': no_image_metrics_dict if no_image_metrics_dict else {},
    }
    
    # Colors match _make_dap_colors() bases: orange for base, green for finetuned
    # brightness factors: 1.0 (Synth=darkest) → 0.7 (Real) → 0.45 (No Image=lightest)
    _qwen_base = np.array([1.0, 0.5, 0.0])
    _ft_base   = np.array([0.1, 0.7, 0.3])
    colors = {
        'Base Model (Synth)':    tuple(_qwen_base * 1.00),  # Dark Orange
        'Base Model (Real)':     tuple(_qwen_base * 0.75),  # Medium Orange
        'Base Model (No Image)': tuple(_qwen_base * 0.50),  # Light Orange
    }
    if finetuned_model_name:
        ft_syn  = metrics_by_model.get(finetuned_model_name, {})
        ft_real = metrics_by_model_real_ortho.get(finetuned_model_name, {})
        datasets.extend(['LoRA FT (Synth)', 'LoRA FT (Real)', 'LoRA FT (No Image)'])
        wrapper_metrics.update({
            'LoRA FT (Synth)':    ft_syn,
            'LoRA FT (Real)':     ft_real,
            'LoRA FT (No Image)': no_image_metrics_dict_ft if no_image_metrics_dict_ft else {},
        })
        colors.update({
            'LoRA FT (Synth)':    tuple(_ft_base * 1.00),   # Dark Green
            'LoRA FT (Real)':     tuple(_ft_base * 0.80),   # Medium Green
            'LoRA FT (No Image)': tuple(_ft_base * 0.60),   # Light Green
        })

    all_results = metrics_by_model[model_name].get('eval_results', [])

    # ── 3×3 compact layout — mirrors DAP partial chart style ─────────────────
    fig, axes = plt.subplots(3, 3, figsize=(22, 3 * 3))
    fig.suptitle(f'{model_name}: Modality Comparison — Absolute Error (MAE) with 95% CI',
                 fontsize=18, fontweight='bold', y=1.04)

    def add_hdr(y, text, line=True):
        if line:
            fig.add_artist(plt.Line2D([0.05, 0.95], [y + 0.01] * 2,
                                      transform=fig.transFigure,
                                      color='black', lw=1.5, ls='--'))
        fig.text(0.5, y, text, ha='center', fontsize=17, fontweight='bold',
                 bbox=dict(facecolor='white', alpha=0.9, edgecolor='none'))

    def hide_ax(ax, msg="N/A\n(no JSON GT)", title=None):
        """Hide an axes panel and overlay a grey explanatory label (+ optional title)."""
        ax.set_visible(False)
        pos = ax.get_position()
        cx  = pos.x0 + pos.width  / 2
        cy  = pos.y0 + pos.height / 2
        if title:
            # Render the subplot title at the top of the invisible axes area
            fig.text(cx, pos.y1 + 0.005, title, ha='center', va='bottom',
                     fontsize=12, fontweight='bold')
        fig.text(cx, cy, msg, ha='center', va='center', fontsize=12,
                 color='gray', style='italic',
                 bbox=dict(facecolor='#f0f0f0', alpha=0.7,
                           edgecolor='lightgray', boxstyle='round'))

    # 1. JSON Evaluation Metrics — category is 'integrity_metrics' (where evaluate_json_integrity stores them)
    # add_hdr(0.92, "1. JSON Evaluation Metrics", line=False)
    plot_metric_with_ci_multi_grouped(datasets, wrapper_metrics, 'integrity_metrics', 'syntax_errors',           axes[0, 0], binary=True,  title='(a) Syntax Error Rate',   units='%', model_colors=colors, compact=True)
    plot_metric_with_ci_multi_grouped(datasets, wrapper_metrics, 'integrity_metrics', 'nested_key_missing_rate', axes[0, 1], binary=False, title='(b) Key Missing Rate',    units='%', model_colors=colors, compact=True)
    # (c) BLEU-4 hidden — axes[0,2] has no data, hide the frame
    axes[0, 2].set_visible(False)

    # 2. Geometric Parameters
    # add_hdr(0.65, "2. Geometric Parameters (MAE)")
    plot_metric_with_ci_multi_grouped(datasets, wrapper_metrics, 'biophysical_metrics', 'dap_errors',           axes[1, 0], binary=False, title='(d) DAP* MAE',        ylabel='Days',   model_colors=colors, compact=True)
    mg = calculate_mean_guess_baseline(all_results, 'dap')
    _add_baselines(axes[1, 0], mg, units="d")

    plot_metric_with_ci_multi_grouped(datasets, wrapper_metrics, 'biophysical_metrics', 'plant_count_errors',   axes[1, 1], binary=False, title='(e) Plant Count* MAE', ylabel='Count',  model_colors=colors, compact=True)
    mg = calculate_mean_guess_baseline(all_results, 'plant_count')
    _add_baselines(axes[1, 1], mg)

    plot_metric_with_ci_multi_grouped(datasets, wrapper_metrics, 'biophysical_metrics', 'location_errors',      axes[1, 2], binary=False, title='(f) Plant Location* Chamfer Distance', ylabel='CD [m]', model_colors=colors, compact=True)
    mg = calculate_mean_guess_baseline(all_results, 'location')
    _add_baselines(axes[1, 2], mg, units="m")

    plot_metric_with_ci_multi_grouped(datasets, wrapper_metrics, 'biophysical_metrics', 'sun_elevation_errors', axes[2, 0], binary=False, title='(g) Sun Elevation* MAE', ylabel='Deg', model_colors=colors, compact=True)
    mg = calculate_mean_guess_baseline(all_results, 'sun_elevation')
    _add_baselines(axes[2, 0], mg, units="°")

    plot_metric_with_ci_multi_grouped(datasets, wrapper_metrics, 'biophysical_metrics', 'sun_azimuth_errors',   axes[2, 1], binary=False, title='(h) Sun Azimuth* MAE',   ylabel='Deg', model_colors=colors, compact=True)
    mg = calculate_mean_guess_baseline(all_results, 'sun_azimuth')
    _add_baselines(axes[2, 1], mg, units="°")

    # (i) Leaf Pitch — axes[2,2] has no data, hide the frame
    axes[2, 2].set_visible(False)

    # Remove individual subplot legends
    for ax in axes.flatten():
        leg = ax.get_legend()
        if leg:
            leg.remove()

    plt.tight_layout(rect=[0.0, 0.03, 1.0, 0.94])
    fig.subplots_adjust(hspace=0.5)

    # ── Legend — Colorbars for Modality per Model (matches DAP chart style) ──
    import matplotlib as mpl
    cb_height = 0.015

    families = []
    base_name_clean = _get_model_display_name(model_name)
    families.append((base_name_clean,
                     ['Synth', 'Real', 'No Image'],
                     [colors['Base Model (Synth)'], colors['Base Model (Real)'], colors['Base Model (No Image)']]))
    if finetuned_model_name:
        ft_name_clean = _get_model_display_name(finetuned_model_name)
        families.append((ft_name_clean,
                         ['Synth', 'Real', 'No Image'],
                         [colors['LoRA FT (Synth)'], colors['LoRA FT (Real)'], colors['LoRA FT (No Image)']]))

    n_fams  = len(families)
    cb_w    = 0.20
    start_x = 0.5 - (n_fams * cb_w + (n_fams - 1) * 0.05) / 2

    for i, (model, labels, fam_colors) in enumerate(families):
        cax  = fig.add_axes([start_x + i * (cb_w + 0.05), 0.955, cb_w, cb_height])
        cmap = mpl.colors.ListedColormap([list(c) + [0.8] for c in fam_colors])
        bounds = list(range(len(labels) + 1))
        norm   = mpl.colors.BoundaryNorm(bounds, cmap.N)
        cb     = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, orientation='horizontal')
        cb.set_ticks([j + 0.5 for j in range(len(labels))])
        cb.set_ticklabels(labels)
        cb.set_label(f'{model} (Modality)', fontsize=12, labelpad=5)
        cb.ax.tick_params(labelsize=10)

    # Footnotes (matches DAP partial chart style)
    fig.text(0.05, 0.01,
             "*In the +Grounding method, DAP, plant count, plant locations, "
             "sun elevation, and sun azimuth are provided.  ",
            #  "†BLEU-4 only valid for Synth modality (Real/No Image have no JSON GT).",
             ha='left', fontsize=10, fontweight='bold', color='darkblue')
    fig.text(0.95, 0.01,
             "Error bars = 95% CI | same hue = same model | "
             "Blue dash-dotted line: Mean guess baseline",
             ha='right', fontsize=11, style='italic')

    out_dir = FIGURES_OUTPUT
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{model_name}_synthetic_vs_real_mae_comparison.png"
    pdf_path = out_dir / f"{model_name}_synthetic_vs_real_mae_comparison.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"✓ Saved Synthetic vs Real MAE comparison: {png_path}")

plot_synthetic_vs_real_mae(model_name_for_comparison, finetuned_model_name)

for package_name, package_models in FIGURE_PACKAGES:
    export_figure_package(package_name, package_models, metrics_by_model, output_root=FIGURES_OUTPUT)

# ── 4. Regeneration of DAP subset comparison with baselines ──────────────────
all_results_for_naive = metrics_by_model[model_name_for_comparison].get('eval_results', [])

# ── DAP subset comparison (disabled) ──
# plot_comparison_charts_dap_mae_subset(
#     metrics_by_dap,
#     save_dir=FIGURES_OUTPUT,
#     file_stem=f"{DATASET_NAME}_dap_mae_subset_comparison",
#     results_for_naive=all_results_for_naive
# )


# %%



