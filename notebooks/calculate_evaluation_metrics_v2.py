#!/usr/bin/env python3
"""CLI evaluator for packaged metrics over evaluation result folders.

This v2 script is notebook-independent and can be used both as:
1) a normal CLI entrypoint
2) an importable module from notebooks
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import re
import sys
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import matplotlib
import numpy as np
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prompt_generation import (
	clean_json_fields,
	parse_json_response
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import itertools
from scipy import stats

try:
	from brokenaxes import brokenaxes as _brokenaxes  # noqa: F401
	HAS_BROKENAXES = True
except ImportError:
	HAS_BROKENAXES = False

try:
	import torch
	import torchvision.transforms as T
	from PIL import Image
	HAS_TORCH = True
except ImportError:
	HAS_TORCH = False


IMAGE_EXTS = (".jpeg", ".jpg", ".png")
RESULT_EXTS = (".json", ".md")
RESULT_FILE_RE = re.compile(r"^(?P<stem>.+?)_(?P<method>Method\d+.+?)\.(?P<ext>json|md)$")
EXCLUDED_DIR_NAMES = {
	"paper_figures",
	"embeddings",
	"images",
	"__pycache__",
}


@dataclass(frozen=True)
class Config:
	syn_fewshot_syn_image_dir: Optional[Path]
	syn_fewshot_real_image_dir: Optional[Path]
	real_fewshot_real_image_dir: Optional[Path]
	real_fewshot_real_image_ablation_dir: Optional[Path]
	output_dir: Path
	model_filter: List[str]
	debug: bool
	debug_limit: int
	cache_mode: str
	run_helios: bool


class DinoV2FewShotEvaluator:
	"""Trains a few-shot linear regression model on DINOv2 embeddings."""
	def __init__(self, golden_set_path: Path, image_dir: Path, device: str = "cpu", cache_root: Optional[Path] = None):
		self.golden_set_path = golden_set_path
		self.image_dir = image_dir
		self.device = device
		self.model = None
		self.transform = None
		self.W = None
		self.cache_dir = cache_root / "dinov2_embeddings" if cache_root else None
		if self.cache_dir:
			ensure_dir(self.cache_dir)
		
		self.param_keys = ["dap", "plant_count", "sun_el", "sun_az", "chlorophyll"]
		self.param_map = {
			"dap": ("geometrical_metrics", "dap_mae"),
			"plant_count": ("geometrical_metrics", "plant_count_mae"),
			"sun_el": ("environmental_metrics", "sun_elevation_mae"),
			"sun_az": ("environmental_metrics", "sun_azimuth_mae"),
			"chlorophyll": ("biophysical_metrics", "chlorophyll_mae")
		}

class FoundationModelFewShotEvaluator:
	def __init__(self, model_source: str, model_name: str, golden_set_path: Path, image_dir: Path, cache_dir: Optional[Path] = None, display_name: str = "DINOv2", weights: Optional[str] = None):
		"""
		model_source: 'hub', 'hf', or 'local_hub'
		model_name: hub repo/model(hub), HF model ID(hf), or entrypoint(local_hub)
		weights: URL or path for weights (only for local_hub)
		"""
		self.model_source = model_source
		self.model_name = model_name
		self.golden_set_path = golden_set_path
		self.image_dir = image_dir
		self.cache_dir = cache_dir
		self.display_name = display_name
		self.weights = weights
		self.device = "cuda" if torch.cuda.is_available() else "cpu"
		self.model = None
		self.processor = None
		self.W = None
		self.param_keys = ["dap", "plant_count", "sun_el", "sun_az", "chlorophyll"]
		self.param_map = {
			"dap": ("temporal_metrics", "dap_mae"),
			"plant_count": ("structural_metrics", "plant_count_mae"),
			"sun_el": ("environmental_metrics", "sun_elevation_mae"),
			"sun_az": ("environmental_metrics", "sun_azimuth_mae"),
			"chlorophyll": ("biophysical_metrics", "chlorophyll_mae")
		}

	def _load_model(self):
		if self.model is not None:
			return
		
		if self.model_source == "hf":
			from transformers import AutoImageProcessor, AutoModel
			import os
			token = os.environ.get("HF_TOKEN")
			logging.info(f"Loading {self.display_name} HF model ({self.model_name}) to {self.device}...")
			try:
				self.processor = AutoImageProcessor.from_pretrained(self.model_name, token=token)
			except Exception:
				logging.warning(f"Failed to load processor for {self.model_name}, falling back to DINOv2 processor")
				self.processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
			
			self.model = AutoModel.from_pretrained(self.model_name, token=token, trust_remote_code=True)
			self.model.eval()
			self.model.to(self.device)
		elif self.model_source == "local_hub":
			import os
			repo_dir = os.environ.get("DINOV3_REPO_DIR", str(PROJECT_ROOT / "models/dinov3"))
			logging.info(f"Loading {self.display_name} locally from {repo_dir} with weights {self.weights}...")
			# DINOv3 requires specific dependencies if run locally, but we already installed them
			self.model = torch.hub.load(repo_dir, self.model_name, source='local', weights=self.weights)
			self.model.eval()
			self.model.to(self.device)
			self.transform = T.Compose([
				T.Resize(256),
				T.CenterCrop(224),
				T.ToTensor(),
				T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
			])
		else:
			logging.info(f"Loading {self.display_name} Hub model ({self.model_name}) from {self.model_source} to {self.device}...")
			self.model = torch.hub.load(self.model_source, self.model_name)
			self.model.eval()
			self.model.to(self.device)
			self.transform = T.Compose([
				T.Resize(256),
				T.CenterCrop(224),
				T.ToTensor(),
				T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
			])

	def _extract_embedding(self, img_path: Path):
		# Check cache first
		cache_file = None
		if self.cache_dir:
			ensure_dir(self.cache_dir)
			cache_file = self.cache_dir / f"{img_path.stem}.npy"
			if cache_file.exists():
				try:
					return np.load(cache_file)
				except Exception as e:
					logging.warning(f"Failed to load cache for {img_path.name}: {e}")

		self._load_model()
		img = Image.open(img_path).convert("RGB")
		
		if self.model_source == "hf":
			inputs = self.processor(images=img, return_tensors="pt").to(self.device)
			with torch.no_grad():
				outputs = self.model(**inputs)
				# DINOv3 HF model typically has pooler_output or can use last_hidden_state mean
				if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
					emb = outputs.pooler_output[0]
				else:
					# Use CLS token from last_hidden_state
					emb = outputs.last_hidden_state[0, 0]
		else:
			x = self.transform(img).unsqueeze(0).to(self.device)
			with torch.no_grad():
				feats = self.model.forward_features(x)
				if isinstance(feats, list): feats = feats[-1]
			
			if isinstance(feats, dict) and "x_norm_clstoken" in feats:
				emb = feats["x_norm_clstoken"]
			elif isinstance(feats, torch.Tensor):
				emb = feats
			else:
				raise ValueError(f"Unexpected features format from {self.display_name}: {type(feats)}")

			if len(emb.shape) > 1:
				emb = emb[0]
		
		emb_np = emb.cpu().numpy()
		if cache_file:
			try:
				np.save(cache_file, emb_np)
			except Exception as e:
				logging.warning(f"Failed to save cache for {img_path.name}: {e}")
		return emb_np

	def train(self):
		if not self.golden_set_path.exists():
			logging.error(f"Golden set path not found: {self.golden_set_path}")
			return False
		
		with open(self.golden_set_path, 'r') as f:
			golden_set = json.load(f)
		
		self._load_model()
		
		embeddings = []
		targets = []
		for item in golden_set:
			img_path = self.image_dir / item["img_path"]
			if not img_path.exists():
				logging.warning(f"Golden set image not found: {img_path}")
				continue
			emb = self._extract_embedding(img_path)
			embeddings.append(emb)
			targets.append([item[k] for k in self.param_keys])
		
		if not embeddings:
			return False
		
		X = np.array(embeddings)
		Y = np.array(targets)
		X_aug = np.hstack([X, np.ones((X.shape[0], 1))])
		self.W = np.linalg.pinv(X_aug) @ Y
		logging.info(f"{self.display_name} Few-Shot model trained successfully.")
		return True

	def evaluate_dataset(self, gt_map: Dict[str, Dict[str, Any]], search_dirs: List[Path]) -> Dict[str, Any]:
		if self.W is None:
			return {}
		
		results: List[Dict[str, Any]] = []
		for stem, gt in tqdm(gt_map.items(), desc=f"{self.display_name} Inference"):
			# Try to find image in multiple directories
			img_path = None
			for base_dir in search_dirs:
				for ext in IMAGE_EXTS:
					p = base_dir / f"{stem}{ext}"
					if p.exists(): img_path = p; break
					p = base_dir / f"{stem}_0000{ext}"
					if p.exists(): img_path = p; break
					alt_ext = ".jpeg" if ext == ".jpg" else (".jpg" if ext == ".jpeg" else None)
					if alt_ext:
						p = base_dir / f"{stem}{alt_ext}"
						if p.exists(): img_path = p; break
				if img_path: break
			
			if img_path is None:
				continue
			results.append((stem, gt, img_path))
		
		logging.info(f"{self.display_name}: Found {len(results)} images out of {len(gt_map)} in GT map")
		
		processed_results: List[Dict[str, Any]] = []
		for stem, gt, img_path in tqdm(results, desc=f"Extracting {self.display_name} Embeddings"):
			emb = self._extract_embedding(img_path)
			emb_aug = np.append(emb, 1.0)
			pred = emb_aug @ self.W
			
			rec = {
				"stem": stem,
				"method": f"FewShot_{self.display_name}",
				"dap": _extract_dap(gt),
				"metrics": {}
			}
			m = rec["metrics"]
			m["syntax_error_rate"] = 0.0
			m["nested_key_completeness"] = 1.0
			
			for i, k in enumerate(self.param_keys):
				pred_val = float(pred[i])
				gt_val = None
				
				if k == "dap": gt_val = _extract_dap(gt)
				elif k == "plant_count": gt_val = float(len(_extract_all_plants(gt)))
				elif k == "sun_el": gt_val = to_numeric(safe_extract_nested(gt, ["environment", "sun", "elevation_degrees"]))
				elif k == "sun_az": gt_val = to_numeric(safe_extract_nested(gt, ["environment", "sun", "azimuth_degrees"]))
				elif k == "chlorophyll": gt_val = to_numeric(safe_extract_nested(gt, ["plant_properties", "leaf_optics", "chlorophyll_content"]))
				
				if gt_val is not None:
					diff = abs(gt_val - pred_val)
					if k == "sun_az":
						diff = diff % 360.0
						if diff > 180.0: diff = 360.0 - diff
					
					metric_name = self.param_map[k][1]
					m[metric_name] = diff
					m[metric_name.replace("_mae", "_smape")] = _calculate_smape(gt_val, pred_val)
					
					param_base = metric_name.replace("_mae", "")
					m[f"raw_gt_{param_base}"] = gt_val
					m[f"raw_gen_{param_base}"] = pred_val
			
			processed_results.append(rec)
		
		if not processed_results:
			return {}

		summary: Dict[str, Any] = {
			"model": f"FewShot_{self.display_name}",
			"dataset": "N/A",
			"json_integrity_metrics": aggregate_integrity(processed_results),
			"ngram_metrics": {},
			"environmental_metrics": aggregate_environmental(processed_results),
			"geometrical_metrics": aggregate_geometrical(processed_results),
			"biophysical_metrics": aggregate_biophysical(processed_results),
			"dap_metrics_by_dap": aggregate_by_dap(processed_results),
			"raw_biophysical_values": aggregate_raw_biophysical(processed_results),
			"n_loaded_results": len(processed_results),
			"n_image_stems": len(gt_map),
		}
		summary["_cache_status"] = "computed"
		summary["_cache_path"] = ""
		return summary
	
# --- GLOBAL CONFIGURATION & CONSTANTS ---

METHODS = {
	"Method1_Baseline": "M1:\nBaseline",
	"Method2_+Schema": "M2:\n+Schema",
	"Method3_+FewshotJSON": "M3:\n+FS JSON",
	"Method4_+FewshotImages": "M4:\n+FS Images",
	"Method5_+Grounding": "M5:\n+Grounding",
}
METHOD_ORDER = list(METHODS.keys())
METHOD_DISPLAY = METHODS

ASTERISK_METRIC_KEYS = {
	"dap_mae", "dap_smape",
	"plant_count_mae", "plant_count_smape",
	"plant_location_cd",
	"sun_elevation_mae", "sun_elevation_smape",
	"sun_azimuth_mae", "sun_azimuth_smape"
}
M5_ASTERISK_FOOTNOTE = (
	"Error bars represent 95% Confidence Intervals. "
	"Compact letter display are shown for significantly different groups\n"
	"Green/red values indicate the lowest and highest result per panel.\n"
	"*Asterisk (*) for M5: +Grounding indicates parameters where ground-truth values were provided as inputs."
)
USE_BREAK_METRICS = {
	# "dap_mae",
	#"plant_count_mae",
	#"plant_location_cd",
	# "sun_elevation_mae",
	# "sun_azimuth_mae",
	# "leaf_pitch_mae",
	# "chlorophyll_mae",
	# "dap_smape",
	# "plant_count_smape",
	# "sun_elevation_smape",
	# "sun_azimuth_smape",
	# "leaf_pitch_smape",
	# "chlorophyll_smape",
}

OLD_PACKAGE_MODELS = [
	"gemma3_4b",
	"gemma3_12b",
	"gemma3_27b",
	"qwen3-vl_4b",
	"qwen3-vl_8b",
	"qwen3-vl_32b",
	#"qwen3-vl_32b_finetuned_chl_lp",
	"FewShot_DINOv2",
	"FewShot_DINOv3_sat"
]

NEW_PACKAGE_MODELS = [
	"gemma_4_e2b_it",
	"gemma_4_e4b_it",
	"gemma4_31b",
	"qwen3.5_4b",
	"qwen3.5_9b",
	"qwen3.5_27b",
	"gemma4_31b_finetuned_syn_3epochs",
	"qwen3.5_27b_finetuned_syn_updated",
	"FewShot_DINOv2",
	"FewShot_DINOv3_sat"
]

COMPREHENSIVE_MODELS = list(dict.fromkeys(OLD_PACKAGE_MODELS + NEW_PACKAGE_MODELS))

FIGURE_PACKAGES = [
	("0_comprehensive", COMPREHENSIVE_MODELS),
	("1_old", OLD_PACKAGE_MODELS),
	("2_new", NEW_PACKAGE_MODELS),
]


@dataclass(frozen=True)
class DatasetSpec:
	key: str
	eval_dir: Optional[Path]
	source_dir: Optional[Path] = None  # Original images for DINOv2
	fewshot_golden_set_path: Optional[Path] = None


@dataclass
class DatasetStatus:
	key: str
	path: Optional[Path]
	available: bool
	reason: str = ""


@dataclass
class EvaluationResult:
	image_stem: str
	method_name: str
	ground_truth: Optional[Dict[str, Any]]
	generated: Optional[Dict[str, Any]]
	success: bool
	raw_response: str = ""
	error_type: Optional[str] = None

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

def safe_extract_nested(d: Dict, keys: List[str], default=None):
    """Safely extract nested dictionary value with fuzzy key matching."""
    for key in keys:
        if not isinstance(d, dict):
            return default
        
        # 1. Exact match
        if key in d:
            d = d[key]
            continue
            
        # 2. Fuzzy match: Case-insensitive and normalized (spaces/underscores)
        key_norm = key.lower().replace(" ", "_")
        found = False
        for k in d.keys():
            if k.lower().replace(" ", "_") == key_norm:
                d = d[k]
                found = True
                break
        
        if not found:
            return default
            
    return d



def _has_candidate_files(path: Path) -> bool:
	if not path.exists() or not path.is_dir():
		return False
	for child in path.iterdir():
		if not child.is_file():
			continue
		suffix = child.suffix.lower()
		if suffix not in RESULT_EXTS:
			continue
		if child.name.endswith("_ground_truth.json"):
			return True
		if RESULT_FILE_RE.match(child.name):
			return True
	return False


def resolve_dataset(spec: DatasetSpec) -> DatasetStatus:
	if spec.eval_dir is None:
		return DatasetStatus(spec.key, None, False, "path not provided")

	path = spec.eval_dir
	if not path.exists():
		return DatasetStatus(spec.key, path, False, "path does not exist")
	if not path.is_dir():
		return DatasetStatus(spec.key, path, False, "path is not a directory")

	direct_has_files = _has_candidate_files(path)
	nested_has_files = any(
		_has_candidate_files(p)
		for p in path.iterdir()
		if p.is_dir() and p.name not in EXCLUDED_DIR_NAMES
	)
	if not direct_has_files and not nested_has_files:
		return DatasetStatus(spec.key, path, False, "no model result files found")

	return DatasetStatus(spec.key, path, True, "")


def discover_model_dirs(dataset_dir: Path, model_filter: Sequence[str]) -> List[Path]:
	child_models = [
		p
		for p in sorted(dataset_dir.iterdir())
		if p.is_dir() and p.name not in EXCLUDED_DIR_NAMES and _has_candidate_files(p)
	]
	if child_models:
		models = child_models
	elif _has_candidate_files(dataset_dir):
		models = [dataset_dir]
	else:
		models = []

	if not model_filter:
		return models

	lowered_filters = [f.lower() for f in model_filter]
	normalized_filters = [_normalize_model_name(f) for f in model_filter]
	filtered: List[Path] = []
	for m in models:
		name_lower = m.name.lower()
		name_norm = _normalize_model_name(m.name)
		if any(f in name_lower for f in lowered_filters) or any(f in name_norm for f in normalized_filters):
			filtered.append(m)
	return filtered


def _extract_all_plants(data: Dict[str, Any]) -> List[Dict[str, Any]]:
	plots = safe_extract_nested(data, ["field", "plots"], None)
	if isinstance(plots, list):
		all_plants: List[Dict[str, Any]] = []
		for plot in plots:
			if isinstance(plot, dict):
				plants = plot.get("plants", [])
				if isinstance(plants, list):
					all_plants.extend([p for p in plants if isinstance(p, dict)])
		return all_plants

	plants = safe_extract_nested(data, ["field", "plants"], [])
	if isinstance(plants, list):
		return [p for p in plants if isinstance(p, dict)]
	return []


def _build_schema_from_value(value: Any) -> Dict[str, Any]:
	if isinstance(value, dict):
		return {
			"type": "object",
			"properties": {k: _build_schema_from_value(v) for k, v in value.items()},
		}
	if isinstance(value, list):
		item_schema = _build_schema_from_value(value[0]) if value else {"type": "any"}
		return {"type": "array", "items": item_schema}
	if isinstance(value, bool):
		return {"type": "boolean"}
	if isinstance(value, int):
		return {"type": "integer"}
	if isinstance(value, float):
		return {"type": "number"}
	if isinstance(value, str):
		return {"type": "string"}
	return {"type": "any"}


def _check_keys_recursive(
	generated: Dict[str, Any],
	schema: Dict[str, Any],
	prefix: str = "",
) -> Tuple[int, int, List[str], List[str]]:
	present = 0
	total = 0
	missing: List[str] = []
	type_errors: List[str] = []

	properties = schema.get("properties", {})
	for key, key_schema in properties.items():
		total += 1
		full_key = f"{prefix}{key}" if not prefix else f"{prefix}.{key}"
		if key not in generated:
			missing.append(full_key)
			continue

		present += 1
		value = generated[key]
		expected_type = key_schema.get("type", "any")

		if expected_type == "object":
			if isinstance(value, dict):
				s_present, s_total, s_missing, s_type_errors = _check_keys_recursive(value, key_schema, full_key)
				present += s_present
				total += s_total
				missing.extend(s_missing)
				type_errors.extend(s_type_errors)
			else:
				type_errors.append(f"{full_key}: expected object, got {type(value).__name__}")
		elif expected_type == "array":
			if not isinstance(value, list):
				type_errors.append(f"{full_key}: expected array, got {type(value).__name__}")
		elif expected_type == "integer":
			if isinstance(value, bool) or not isinstance(value, (int, float)):
				type_errors.append(f"{full_key}: expected integer, got {type(value).__name__}")
		elif expected_type == "number":
			if isinstance(value, bool) or not isinstance(value, (int, float)):
				type_errors.append(f"{full_key}: expected number, got {type(value).__name__}")
		elif expected_type == "boolean":
			if not isinstance(value, bool):
				type_errors.append(f"{full_key}: expected boolean, got {type(value).__name__}")
		elif expected_type == "string":
			if not isinstance(value, str):
				type_errors.append(f"{full_key}: expected string, got {type(value).__name__}")

	return present, total, missing, type_errors



def _parse_json_from_md(md_content: str) -> Optional[Dict[str, Any]]:
	if not md_content.strip():
		return None
		
	try:
		raw_response = ""
		if "## Raw Response" in md_content:
			parts = md_content.split("## Raw Response")
			if len(parts) > 1:
				raw_response = parts[1].strip()
				if raw_response.startswith("```\n"):
					raw_response = raw_response[4:]
				if raw_response.endswith("```"):
					raw_response = raw_response[:-3].strip()

		parsed = parse_json_response(raw_response)
		if isinstance(parsed, dict):
			return parsed
	except json.JSONDecodeError:
		pass
	return None


def load_dataset_ground_truth(eval_dir: Path) -> Dict[str, Dict[str, Any]]:
	"""Scan model directories for [stem]_ground_truth.json files."""
	gt_map: Dict[str, Dict[str, Any]] = {}

	model_dirs = [d for d in eval_dir.iterdir() if d.is_dir() and d.name not in EXCLUDED_DIR_NAMES]
	for md in model_dirs:
		for f in md.glob("*_ground_truth.json"):
			stem = f.name[: -len("_ground_truth.json")]
			if stem in gt_map:
				continue
			try:
				data = json.loads(f.read_text(encoding="utf-8"))
				data = clean_json_fields(data)
				if isinstance(data, dict):
					gt_map[stem] = data
			except:
				pass

	if gt_map:
		warnings.warn(f"[gt] Resolved {len(gt_map)} ground truth records from local model folders.")
	return gt_map


def _stem_sort_key(stem: str) -> Tuple[Any, ...]:
	"""Extract Numeric (Bed, Tier, DAP) for representative debug-mode loading."""
	# Pattern: dap_{dap}_plot_{bed}_{tier}[_...]
	m = re.match(r"^dap_(\d+)_plot_(\d+)_(\d+)", stem)
	if m:
		dap, bed, tier = map(int, m.groups())
		return (bed, tier, dap, stem)
	return (999, 999, 999, stem)


def load_results_only_from_model_dir(
	model_dir: Path,
	debug: bool,
	debug_limit: int,
	golden_stems: Optional[set] = None,
) -> List[EvaluationResult]:
	"""Load generated results in parallel using multi-threading for IO efficiency."""
	from concurrent.futures import ThreadPoolExecutor

	if golden_stems:
		logging.info(f"load_results_only_from_model_dir: received {len(golden_stems)} golden stems to filter.")
	
	count_filtered = 0
	grouped_methods: Dict[str, Dict[str, Path]] = defaultdict(dict)
	for f in sorted(model_dir.iterdir()):
		m = RESULT_FILE_RE.match(f.name)
		if m:
			stem = m.group("stem")
			if golden_stems and stem in golden_stems:
				count_filtered += 1
				continue
			grouped_methods[stem][m.group("method")] = f # it will be overwrited by last JSON or md result
	
	if count_filtered > 0:
		logging.info(f"load_results_only_from_model_dir: skipped {count_filtered} files due to golden stem filtering.")

	all_stems = sorted(grouped_methods.keys(), key=_stem_sort_key)
	selected_stems = all_stems[: debug_limit if debug else None]
	
	load_tasks = []
	for stem in selected_stems:
		for method, path in sorted(grouped_methods[stem].items()):
			load_tasks.append((stem, method, path))

	def _load_worker(task: Tuple[str, str, Path]) -> EvaluationResult:
		stem, method, path = task
		try:
			content = path.read_text(encoding="utf-8")
			# Use specialized parser for MD files, direct JSON load for others.
			if path.suffix == ".json":
				try:
					data = json.loads(content)
				except json.JSONDecodeError:
					data = _parse_json_from_md(content) # Fallback for malformed files
			else:
				data = _parse_json_from_md(content)

			if isinstance(data, dict):
				return EvaluationResult(stem, method, None, data, True)
			else:
				return EvaluationResult(stem, method, None, None, False, raw_response=content, error_type="json_not_object")
		except Exception as e:
			return EvaluationResult(stem, method, None, None, False, error_type=type(e).__name__)

	# Using 32 workers for parallel IO, which scales well for many small JSON files.
	with ThreadPoolExecutor(max_workers=32) as executor:
		results = list(executor.map(_load_worker, load_tasks))
		
	return results



def _tokenize_json_text(text: str) -> List[str]:
	return re.findall(r"\w+|[^\w\s]", text.lower())


def _fallback_bleu_score(ref: List[str], hyp: List[str]) -> float:
	if not ref or not hyp: return 0.0
	r_s, h_s = set(ref), set(hyp)
	return float(len(r_s & h_s) / max(1, len(r_s | h_s)))


def _calculate_smape(gt: float, pred: float) -> float:
	den = abs(gt) + abs(pred)
	return float(200.0 * abs(pred - gt) / den) if den > 1e-12 else 0.0


def _worker_extract_single_image_metrics(task_args: Tuple[str, str, bool, Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]) -> Dict[str, Any]:
	"""Worker function using minimal serialized data to avoid IPC overhead."""
	stem, method, success, gen_dict, gt, schema = task_args
	rec = {"stem": stem, "method": method, "dap": _extract_dap_from_stem(stem), "metrics": {}}
	m = rec["metrics"]
	
	m["syntax_error_rate"] = 0.0 if (success and isinstance(gen_dict, dict)) else 1.0
	if schema:
		if isinstance(gen_dict, dict):
			pres, tot, miss, t_err = _check_keys_recursive(gen_dict, schema)
			m["nested_key_missing_rate"] = 1.0 - (pres / tot if tot > 0 else 1.0)
			m["nested_key_completeness"] = 1.0 - m["nested_key_missing_rate"]
			m["missing_key_count"], m["type_error_count"] = float(len(miss)), float(len(t_err))

	if not (success and isinstance(gen_dict, dict) and gt):
		# if not gt:
		# 	logging.debug(f"[MetricFail] Ground truth missing for stem: {stem}")
		# if not (success and isinstance(gen_dict, dict)):
		# 	logging.debug(f"[MetricFail] JSON invalid or success=False for stem: {stem}, method: {method}")
		return rec

	# NLP - local import to avoid overhead in parent
	try:
		from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
		_smoothie = SmoothingFunction().method1
		
		# Tokenize and score
		gen_txt = json.dumps(gen_dict, sort_keys=True, ensure_ascii=False)
		gt_txt = json.dumps(gt, sort_keys=True, ensure_ascii=False)
		ref_t, hyp_t = _tokenize_json_text(gt_txt), _tokenize_json_text(gen_txt)
		
		try: m["bleu_4"] = float(sentence_bleu([ref_t], hyp_t, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=_smoothie))
		except Exception: m["bleu_4"] = _fallback_bleu_score(ref_t, hyp_t)
	except Exception:
		# Fallback if NLTK fails
		pass

	# Geometrical
	gt_d, gen_d = _extract_dap(gt), _extract_dap(gen_dict)
	if gt_d is not None and gen_d is not None:
		m["dap_mae"], m["dap_smape"] = float(abs(gt_d - gen_d)), _calculate_smape(gt_d, gen_d)
		m["raw_gt_dap"], m["raw_gen_dap"] = float(gt_d), float(gen_d)

	gt_p, gen_p = _extract_all_plants(gt), _extract_all_plants(gen_dict)
	m["plant_count_mae"], m["plant_count_smape"] = float(abs(len(gt_p) - len(gen_p))), _calculate_smape(float(len(gt_p)), float(len(gen_p)))
	cham = _plant_location_chamfer_distance(gt_p, gen_p)
	if cham is not None: m["plant_location_cd"] = float(cham)

	# Geometrical / Environmental / Biophysical Raw Recording
	m["raw_gt_plant_count"], m["raw_gen_plant_count"] = float(len(gt_p)), float(len(gen_p))
	
	paths = [
		("sun_elevation_mae", ["environment", "sun", "elevation_degrees"]),
		("sun_azimuth_mae", ["environment", "sun", "azimuth_degrees"]),
		("leaf_pitch_mae", ["plant_properties", "architecture", "phytomer_parameters", "leaf_pitch"]),
		("chlorophyll_mae", ["plant_properties", "leaf_optics", "chlorophyll_content"])
	]
	for name, path in paths:
		gt_v, gen_v = to_numeric(safe_extract_nested(gt, path)), to_numeric(safe_extract_nested(gen_dict, path))
		if gt_v is not None and gen_v is not None:
			diff = abs(gt_v - gen_v)
			if name == "sun_azimuth_mae":
				diff = diff % 360.0
				if diff > 180.0: diff = 360.0 - diff
			m[name], m[name.replace("_mae", "_smape")] = float(diff), _calculate_smape(gt_v, gen_v)
			
			# Collect raw values for scatter plots
			param_base = name.replace("_mae", "")
			m[f"raw_gt_{param_base}"], m[f"raw_gen_{param_base}"] = float(gt_v), float(gen_v)
	return rec


def extract_metrics_per_image(
	results: List[EvaluationResult],
	gt_map: Dict[str, Dict[str, Any]],
	max_workers: Optional[int] = None,
) -> List[Dict[str, Any]]:
	"""Multi-process metric extraction to accelerate CPU-heavy calculations like BLEU."""
	from concurrent.futures import ProcessPoolExecutor
	
	# Determine schema
	schema = None
	if gt_map:
		schema = _build_schema_from_value(next(iter(gt_map.values())))

	tasks = []
	for r in results:
		gt = gt_map.get(r.image_stem)
		if gt is None:
			# Fuzzy fallback: dap_10_plot_1_1_0000 -> dap_10_plot_1_1
			clean_stem = re.sub(r"_\d{4}$", "", r.image_stem)
			gt = gt_map.get(clean_stem)
		
		# Relaxed JSON parsing for Method 1 and other malformed responses
		tasks.append((r.image_stem, r.method_name, r.success, r.generated, gt, schema))
	
	records: List[Dict[str, Any]] = []
	with ProcessPoolExecutor(max_workers=max_workers) as executor:
		records = list(tqdm(executor.map(_worker_extract_single_image_metrics, tasks), total=len(tasks), desc="Extracting Metrics (Multi-process)"))
	
	return records


def aggregate_integrity(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
	acc = defaultdict(lambda: defaultdict(list))
	for r in records:
		m, met = r["method"], r["metrics"]
		acc[m]["syntax_error_rate"].append(met.get("syntax_error_rate", 1.0))
		
		# Only aggregate schema metrics if at least the completeness key exists
		if "nested_key_completeness" in met:
			for k in ["nested_key_completeness", "nested_key_missing_rate", "missing_key_count", "type_error_count"]:
				if k in met:
					acc[m][k].append(met[k])
	
	res = {}
	for m, d in acc.items():
		res[m] = {
			**{k: float(np.mean(v)) for k, v in d.items()},
			**{k + "_raw": list(v) for k, v in d.items()},
			"n_evaluated": len(d["syntax_error_rate"])
		}
	return res


def aggregate_nlp(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
	acc = defaultdict(list)
	for r in records:
		if "bleu_4" in r["metrics"]: acc[r["method"]].append(r["metrics"]["bleu_4"])
	
	res = {}
	for m, v in acc.items():
		if v:
			res[m] = {
				"bleu_4": float(np.mean(v)),
				"bleu_4_raw": list(v),
				"n_evaluated": len(v)
			}
	return res


def aggregate_geometrical(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
	acc = defaultdict(lambda: defaultdict(list))
	keys = ["dap_mae", "dap_smape", "plant_count_mae", "plant_count_smape", "plant_location_cd"]
	for r in records:
		for k in keys:
			if k in r["metrics"]: acc[r["method"]][k].append(r["metrics"][k])
	
	res = {}
	for m, d in acc.items():
		if d:
			res[m] = {
				**{k: float(np.mean(v)) for k, v in d.items()},
				**{k + "_raw": list(v) for k, v in d.items()},
				"n_evaluated": max(len(v) for v in d.values())
			}
	return res


def aggregate_environmental(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
	acc = defaultdict(lambda: defaultdict(list))
	keys = ["sun_elevation_mae", "sun_elevation_smape", "sun_azimuth_mae", "sun_azimuth_smape"]
	for r in records:
		for k in keys:
			if k in r["metrics"]: acc[r["method"]][k].append(r["metrics"][k])
	
	res = {}
	for m, d in acc.items():
		if d:
			res[m] = {
				**{k: float(np.mean(v)) for k, v in d.items()},
				**{k + "_raw": list(v) for k, v in d.items()},
				"n_evaluated": max(len(v) for v in d.values())
			}
	return res


def aggregate_biophysical(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
	acc = defaultdict(lambda: defaultdict(list))
	keys = ["leaf_pitch_mae", "leaf_pitch_smape", "chlorophyll_mae", "chlorophyll_smape"]
	for r in records:
		for k in keys:
			if k in r["metrics"]: acc[r["method"]][k].append(r["metrics"][k])
	
	res = {}
	for m, d in acc.items():
		if d:
			res[m] = {
				**{k: float(np.mean(v)) for k, v in d.items()},
				**{k + "_raw": list(v) for k, v in d.items()},
				"n_evaluated": max(len(v) for v in d.values())
			}
	return res


def aggregate_by_dap(records: List[Dict[str, Any]]) -> Dict[int, Dict[str, Dict[str, List[float]]]]:
	struct = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
	for r in records:
		if r["dap"] is None:
			continue
		method = r["method"]
		for k, v in r["metrics"].items():
			struct[int(r["dap"])][method][k].append(v)
	return {int(d): {str(m): {str(met): list(vals) for met, vals in metrics.items()} for m, metrics in methods.items()} for d, methods in struct.items()}


def aggregate_raw_biophysical(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, float]]]:
	"""Group raw GT/GEN values by stem and method for cross-method averaging in scatter plots."""
	acc = defaultdict(lambda: defaultdict(dict))
	for r in records:
		stem = r["stem"]
		method = r["method"]
		for k, v in r["metrics"].items():
			if k.startswith("raw_gt_") or k.startswith("raw_gen_"):
				acc[stem][method][k] = v
	return {s: {m: dict(d) for m, d in m_map.items()} for s, m_map in acc.items()}


def _extract_dap(data: Dict[str, Any]) -> Optional[float]:
	val = safe_extract_nested(data, ["metadata", "dap"], None)
	if val is None:
		val = safe_extract_nested(data, ["field", "plant_age"], None)
	return to_numeric(val)


def _plant_location_chamfer_distance(gt_plants: List[Dict[str, Any]], gen_plants: List[Dict[str, Any]]) -> Optional[float]:
	"""Symmetric Chamfer distance between GT and generated plant coordinates."""
	if not isinstance(gt_plants, list) or not isinstance(gen_plants, list):
		return None
	if not gt_plants or not gen_plants:
		return None

	def _coords(plants: List[Dict[str, Any]]) -> np.ndarray:
		pts: List[Tuple[float, float]] = []
		for p in plants:
			if not isinstance(p, dict):
				continue
			x = to_numeric(p.get("x"))
			y = to_numeric(p.get("y"))
			if x is None or y is None:
				continue
			pts.append((float(x), float(y)))
		if not pts:
			return np.empty((0, 2), dtype=float)
		return np.asarray(pts, dtype=float)

	gt_coords = _coords(gt_plants)
	gen_coords = _coords(gen_plants)
	if gt_coords.size == 0 or gen_coords.size == 0:
		return None

	try:
		from scipy.spatial import cKDTree as KDTree  # type: ignore
	except Exception:
		KDTree = None

	def _nn_mean(src: np.ndarray, dst: np.ndarray) -> Optional[float]:
		if KDTree is not None:
			dists, _ = KDTree(dst).query(src, k=1)
			return float(np.mean(dists))
		# Fallback if scipy is unavailable.
		dists: List[float] = []
		for pt in src:
			d = np.sqrt(np.sum((dst - pt) ** 2, axis=1))
			if len(d) > 0:
				dists.append(float(np.min(d)))
		return float(np.mean(dists)) if dists else None

	d_gt_to_gen = _nn_mean(gt_coords, gen_coords)
	d_gen_to_gt = _nn_mean(gen_coords, gt_coords)
	if d_gt_to_gen is None or d_gen_to_gt is None:
		return None
	return float((d_gt_to_gen + d_gen_to_gt) / 2.0)




def _normalize_model_name(model_name: str) -> str:
	"""Normalize model names so hyphen/underscore/dot variants match reliably."""
	return re.sub(r"[^a-z0-9]+", "", model_name.lower())


def _model_family_and_size(model_name: str) -> Tuple[str, int]:
	lower = model_name.lower()
	if "gemma3" in lower or "gemma_3" in lower:
		family = "gemma3"
	elif "qwen3-vl" in lower or "qwen3_vl" in lower:
		family = "qwen3-vl"
	elif "gemma4" in lower or "gemma_4" in lower or "gemma-4" in lower:
		family = "gemma4"
	elif "qwen3.5" in lower or "qwen3_5" in lower or "qwen3-5" in lower:
		family = "qwen3.5"
	elif "dinov2" in lower:
		family = "FewShot_DINOv2"
	elif "dinov3" in lower:
		family = "FewShot_DINOv3_sat"
	else:
		family = "other"
	
	# Handle both 27b and e2b/e4b style
	size_match = re.search(r"(\d+)b", lower)
	if size_match:
		size = int(size_match.group(1))
	else:
		# Fallback for e2b/e4b
		e_match = re.search(r"e(\d+)b", lower)
		size = int(e_match.group(1)) if e_match else 999
	
	return family, size


def _build_family_model_colors(model_names: Sequence[str]) -> Dict[str, Tuple[float, float, float, float]]:
	"""
	Generates model colors by family. Gemma models (3 & 4) share a Blue palette,
	and Qwen models share an Orange palette, each across a linear scale.
	"""
	# Gemma models (both 3 and 4)
	gemma_models = sorted(
		[m for m in model_names if _model_family_and_size(m)[0] in {"gemma3", "gemma4"}],
		key=lambda m: _model_family_and_size(m)
	)
	# Qwen models (both 3-vl and 3.5)
	qwen_models = sorted(
		[m for m in model_names if _model_family_and_size(m)[0] in {"qwen3-vl", "qwen3.5"}],
		key=lambda m: _model_family_and_size(m)
	)
	# Other models
	other_models = sorted(
		[m for m in model_names if _model_family_and_size(m)[0] not in {"gemma3", "gemma4", "qwen3-vl", "qwen3.5"}],
		key=lambda m: _model_family_and_size(m)
	)

	model_colors: Dict[str, Tuple[float, float, float, float]] = {}

	# Gemma: Blues (Intensity range 0.45 to 0.85)
	if gemma_models:
		colors = cm.Blues(np.linspace(0.45, 0.85, len(gemma_models)))
		for i, m in enumerate(gemma_models):
			model_colors[m] = tuple(colors[i])
		
	# Qwen: Oranges (Intensity range 0.45 to 0.85)
	if qwen_models:
		colors = cm.Oranges(np.linspace(0.45, 0.85, len(qwen_models)))
		for i, m in enumerate(qwen_models):
			model_colors[m] = tuple(colors[i])

	if other_models:
		colors = cm.Greys(np.linspace(0.45, 0.85, len(other_models)))
		for i, m in enumerate(other_models):
			model_colors[m] = tuple(colors[i])

	return model_colors

def _draw_modality_legend_matrix(fig, model_names, base_colors, y_pos=0.865):
	"""Draws a row of colorbars, one per model, each showing the 3 modality shading levels."""
	import matplotlib as mpl
	n_models = len(model_names)
	if n_models == 0: return 0, 0

	# Sizing constants - Slim academic style
	cb_width = 0.16
	cb_height = 0.007
	gap = 0.05
	
	total_w = n_models * cb_width + (n_models - 1) * gap
	start_x = 0.5 - total_w / 2.0
	
	for i, model in enumerate(model_names):
		x = start_x + i * (cb_width + gap)
		
		# Create colorbar axes
		cax = fig.add_axes([x, y_pos, cb_width, cb_height])
		base_color = base_colors.get(model, (0.5, 0.5, 0.5, 1.0))
		
		# More distinct modality colors with higher alpha
		mod_colors = [
			tuple([c * 1.0 for c in base_color[:3]] + [0.95]),
			tuple([c * 0.7 for c in base_color[:3]] + [0.95]),
			tuple([c * 0.4 for c in base_color[:3]] + [0.95]),
		]
		cmap = mpl.colors.ListedColormap(mod_colors)
		norm = mpl.colors.BoundaryNorm([0, 1, 2, 3], cmap.N)
		cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, orientation="horizontal")
		
		# Refined tick labels matching family colorbar style
		cb.set_ticks([0.5, 1.5, 2.5])
		cb.set_ticklabels(["Syn FS", "Real FS", "Ablation"])
		cb.ax.tick_params(labelsize=9.5, pad=2, length=0)
		
		# Modern Model Label using standard set_label for consistency
		display_name = _format_model_name_for_display(model)
		cb.set_label(display_name, fontsize=11, fontweight="bold", labelpad=5, color="#333333")
	
	return start_x, total_w


def _draw_baseline_line_legend(fig, x_start, y_pos):
	"""Draws a refined vertical sidebar legend for the Median and Random baseline lines."""
	import matplotlib.lines as mlines
	# Create axes for vertical sidebar legend
	ax_leg = fig.add_axes([x_start + 0.005, y_pos - 0.012, 0.12, 0.05])
	ax_leg.axis('off')
	
	handles = [
		mlines.Line2D([], [], color="royalblue", linestyle="-.", label="Median Baseline", linewidth=1.6),
		mlines.Line2D([], [], color="crimson", linestyle=":", label="Random Baseline", linewidth=1.6),
	]
	
	# Create legend with vertical stack and NO frame for a cleaner look
	leg = ax_leg.legend(handles=handles, loc='center left', ncol=1, fontsize=9.5, 
						frameon=False, handlelength=2.8, borderaxespad=0, labelspacing=0.8)
	
	# Color-code the legend text to match the lines for instant recognition
	for text, handle in zip(leg.get_texts(), handles):
		text.set_color(handle.get_color())
		text.set_weight("bold")


def _collect_methods(summaries: Sequence[Dict[str, Any]]) -> List[str]:
	methods = {
		method
		for s in summaries
		for method in s.get("json_integrity_metrics", {}).keys()
	}
	ordered = [m for m in METHOD_ORDER if m in methods]
	for method in sorted(methods):
		if method not in ordered:
			ordered.append(method)
	return ordered


def _model_size_tick_label(model_name: str) -> str:
	match = re.search(r"(\d+b)", model_name, re.IGNORECASE)
	if match:
		return match.group(1).upper()
	return model_name if len(model_name) < 10 else f"{model_name[:7]}.."


def _format_model_name_for_display(model_name: str) -> str:
	if model_name == "FewShot_DINOv2":
		return "FewShot DINOv2"
	if model_name == "FewShot_DINOv3_sat":
		return "FewShot DINOv3 (Satellite)"
	
	family, size = _model_family_and_size(model_name)
	family_pretty = {
		"gemma3": "Gemma3",
		"gemma4": "Gemma4",
		"qwen3-vl": "Qwen3-VL",
		"qwen3.5": "Qwen3.5",
	}.get(family, family.capitalize())
	
	size_str = f" {size}B" if size != 999 else ""
	ft_suffix = " (FT)" if ("finetuned" in model_name.lower() or "_ft" in model_name.lower()) else ""
	return f"{family_pretty}{size_str}{ft_suffix}"


def _metric_value(summary: Dict[str, Any], category_key: str, method: str, metric_key: str) -> float:
	category = summary.get(category_key, {})
	if not isinstance(category, dict):
		return np.nan
	payload = category.get(method, {})
	if not isinstance(payload, dict):
		return np.nan
	v = payload.get(metric_key, np.nan)
	if isinstance(v, (int, float)) and not np.isnan(v):
		return float(v)
	return np.nan


def _calculate_baselines_for_distribution(values: List[float]) -> Dict[str, float]:
	"""Calculates both Median and Random-Uniform baseline errors for a distribution."""
	if not values:
		return {"median": 0.0, "random": 0.0}
	arr = np.asarray(values, dtype=float)
	
	# 1. Median Guess (Theoretical Optimum for MAE)
	med = float(np.median(arr))
	median_mae = float(np.mean(np.abs(arr - med)))
	
	# 2. Random Uniform Guess (Within observed range)
	v_min, v_max = float(np.min(arr)), float(np.max(arr))
	if v_max > v_min:
		rng = np.random.RandomState(42)
		# Monte Carlo estimate of expected error for uniform guessing
		# We sample enough to converge on the true expectation
		samples = rng.uniform(v_min, v_max, 1000)
		# Calculate average MAE across all GT records for each random sample
		all_errors = []
		for s in samples:
			all_errors.append(np.mean(np.abs(arr - s)))
		random_mae = float(np.mean(all_errors))
	else:
		random_mae = median_mae # If range is 0, both are same
		
	return {"median": median_mae, "random": random_mae}


def _compute_all_baselines(gt_map: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
	"""Compute multi-level baselines (Median and Random Uniform) from a centralized GT map."""
	dap_vals: List[float] = []
	plant_count_vals: List[float] = []
	sun_elev_vals: List[float] = []
	sun_azi_vals: List[float] = []
	leaf_pitch_vals: List[float] = []
	chloro_vals: List[float] = []

	for gt in gt_map.values():
		dap = _extract_dap(gt); 
		if dap is not None: dap_vals.append(float(dap))

		plant_locations = _extract_all_plants(gt)
		plant_count_vals.append(float(len(plant_locations)))

		sun_elev = to_numeric(safe_extract_nested(gt, ["environment", "sun", "elevation_degrees"], None))
		if sun_elev is not None: sun_elev_vals.append(float(sun_elev))

		sun_azi = to_numeric(safe_extract_nested(gt, ["environment", "sun", "azimuth_degrees"], None))
		if sun_azi is not None: sun_azi_vals.append(float(sun_azi))

		leaf_pitch = to_numeric(safe_extract_nested(gt, ["plant_properties", "architecture", "phytomer_parameters", "leaf_pitch"], None))
		if leaf_pitch is not None: leaf_pitch_vals.append(float(leaf_pitch))

		chloro = to_numeric(safe_extract_nested(gt, ["plant_properties", "leaf_optics", "chlorophyll_content"], None))
		if chloro is not None: chloro_vals.append(float(chloro))

	baseline_results: Dict[str, Dict[str, float]] = {}
	metric_mapping = [
		("dap_mae", dap_vals),
		("plant_count_mae", plant_count_vals),
		("sun_elevation_mae", sun_elev_vals),
		("sun_azimuth_mae", sun_azi_vals),
		("leaf_pitch_mae", leaf_pitch_vals),
		("chlorophyll_mae", chloro_vals),
	]
	for m_key, vals in metric_mapping:
		baseline_results[m_key] = _calculate_baselines_for_distribution(vals)

	# Handle Plant Location CD baseline
	plant_locations_vals = []
	for gt in gt_map.values():
		plants = _extract_all_plants(gt)
		if plants: plant_locations_vals.append(plants)
		
	if plant_locations_vals:
		# Median count for random sampling
		median_count = int(np.round(np.median(plant_count_vals))) if plant_count_vals else 0
		if median_count > 0:
			all_x, all_y = [], []
			for plants in plant_locations_vals:
				for p in plants:
					x, y = to_numeric(p.get("x")), to_numeric(p.get("y"))
					if x is not None and y is not None:
						all_x.append(x)
						all_y.append(y)
			
			if all_x and all_y:
				rng = np.random.RandomState(42)
				v_min_x, v_max_x = min(all_x), max(all_x)
				v_min_y, v_max_y = min(all_y), max(all_y)
				
				# Generate random plants uniform distributed in valid range
				random_plants = [
					{"x": float(x), "y": float(y)}
					for x, y in zip(
						rng.uniform(v_min_x, v_max_x, median_count),
						rng.uniform(v_min_y, v_max_y, median_count),
					)
				]
				cd_vals_random = []
				for gt_plants in plant_locations_vals:
					cd = _plant_location_chamfer_distance(gt_plants, random_plants)
					if cd is not None: cd_vals_random.append(cd)
				
				# For location, we compute a Random baseline, and a 'Median' baseline via K-Means clustering.
				baseline_results["plant_location_cd"] = {}
				if cd_vals_random:
					baseline_results["plant_location_cd"]["random"] = float(np.mean(cd_vals_random))
					
				# K-means to find 'median' locations
				cd_vals_median = []
				try:
					from sklearn.cluster import KMeans
					coords = np.column_stack((all_x, all_y))
					kmeans = KMeans(n_clusters=median_count, random_state=42, n_init="auto").fit(coords)
					median_plants = [{"x": float(c[0]), "y": float(c[1])} for c in kmeans.cluster_centers_]
					for gt_plants in plant_locations_vals:
						cd = _plant_location_chamfer_distance(gt_plants, median_plants)
						if cd is not None: cd_vals_median.append(cd)
					if cd_vals_median:
						baseline_results["plant_location_cd"]["median"] = float(np.mean(cd_vals_median))
				except Exception as e:
					pass

	return baseline_results


def _plot_grouped_metric(
	ax: plt.Axes,
	summaries_by_model: Dict[str, Dict[str, Any]],
	model_order: Sequence[str],
	methods: Sequence[str],
	category_key: str,
	metric_key: str,
	title: str,
	colors: Dict[str, Tuple[float, float, float, float]],
	ylabel: str = "",
) -> None:
	x = np.arange(len(methods), dtype=float)
	bar_group_width = 0.82
	bar_width = bar_group_width / max(1, len(model_order))

	for i, model_name in enumerate(model_order):
		summary = summaries_by_model[model_name]
		values = [_metric_value(summary, category_key, method, metric_key) for method in methods]
		offset = (i - (len(model_order) - 1) / 2.0) * bar_width
		ax.bar(x + offset, values, width=bar_width, color=colors[model_name], alpha=0.9, label=model_name)

	ax.set_title(title, fontsize=12, fontweight="bold")
	ax.set_xticks(x)
	ax.set_xticklabels([METHOD_DISPLAY.get(m, m) for m in methods], fontsize=8)
	ax.grid(axis="y", linestyle="--", alpha=0.3)
	ax.set_axisbelow(True)
	ax.set_ylim(bottom=0)
	if ylabel:
		ax.set_ylabel(ylabel)


def _get_metric_raw_data(summary: Dict[str, Any], category_key: str, method: str, metric_key: str) -> List[float]:
	"""Retrieve raw error list for a specific metric."""
	category = summary.get(category_key, {})
	if not isinstance(category, dict):
		return []
	payload = category.get(method, {})
	if not isinstance(payload, dict):
		return []
	raw_key = metric_key + "_raw"
	data = payload.get(raw_key, [])
	if isinstance(data, list):
		return [float(x) for x in data if np.isfinite(x)]
	return []


def _apply_upper_limit_from_random_baseline(
	ax: plt.Axes,
	random_baseline: Optional[float],
	is_percentage: bool,
) -> None:
	"""Set y-axis upper limit using max(default autoscale, >2x random baseline)."""
	if random_baseline is None or not np.isfinite(random_baseline):
		return
	effective = float(random_baseline) * (100.0 if is_percentage else 1.0)
	if effective <= 0:
		return
	ymin, current_top = ax.get_ylim()
	# Keep axis headroom strictly above 2x baseline while never shrinking below autoscale.
	baseline_top = 2.1 * effective
	new_top = max(float(current_top), baseline_top)
	ax.set_ylim(bottom=float(ymin), top=float(new_top))


def _get_modality_color(base_rgba, ds_idx, n_ds):
	"""
	Linear brightness scaling for modality comparison.
	Order: 0: Synth (1.0), 1: Real (0.75), 2: No Image (0.50/Ablation)
	"""
	factors = [1.0, 0.75, 0.50]
	f = factors[ds_idx] if ds_idx < len(factors) else 1.0
	
	rgb = np.clip(np.array(base_rgba[:3]) * f, 0.0, 1.0)
	return (float(rgb[0]), float(rgb[1]), float(rgb[2]), 0.85)


def _collect_metric_group_means(
	models: Sequence[str],
	metrics_by_model: Dict[str, Dict[str, Any]],
	category: str,
	metric_name: str,
	methods: Sequence[str],
	units: Optional[str] = None,
) -> List[float]:
	"""Collect finite bar heights for outlier-aware axis-break decisions."""
	vals: List[float] = []
	scale = 100.0 if units == '%' else 1.0
	for model in models:
		summary = metrics_by_model.get(model)
		if summary is None:
			continue
		for method in methods:
			data = _get_metric_raw_data(summary, category, method, metric_name)
			if not data:
				continue
			arr = np.asarray(data, dtype=float)
			arr = arr[np.isfinite(arr)]
			if arr.size == 0:
				continue
			vals.append(float(np.mean(arr) * scale))
	return vals


def _compute_axis_break_ylims(values: Sequence[float]) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], str]]:
	"""Build y-limits for broken y-axis when heavy upper-tail outliers exist."""
	if len(values) < 6:
		return None
	arr = np.asarray(values, dtype=float)
	arr = arr[np.isfinite(arr)]
	arr = arr[arr >= 0.0]
	if arr.size < 6:
		return None
	arr = np.sort(arr)

	v_max = float(np.max(arr))
	if v_max <= 0:
		return None

	q25 = float(np.percentile(arr, 25))
	q50 = float(np.percentile(arr, 50))
	q75 = float(np.percentile(arr, 75))
	q90 = float(np.percentile(arr, 90))
	q95 = float(np.percentile(arr, 95))
	q99 = float(np.percentile(arr, 99))

	# Activate only for clearly skewed/outlier-heavy panels.
	# Use the largest gap in the sorted values so a single extreme bar can
	# trigger a break even when percentiles are not very informative.
	diffs = np.diff(arr)
	if diffs.size == 0:
		return None
	gap_idx = int(np.argmax(diffs))
	lower_val = float(arr[gap_idx])
	upper_val = float(arr[gap_idx + 1])
	gap = upper_val - lower_val
	upper_tail_count = int(arr.size - (gap_idx + 1))
	tail_ratio = upper_val / max(lower_val, 1e-9)

	# Require the split to isolate a small upper tail, otherwise we risk
	# introducing a break for a broad distribution with no real outlier.
	if upper_tail_count > max(3, int(np.ceil(arr.size * 0.30))):
		return None

	# Make sure the jump is meaningfully larger than the typical spread.
	iqr = max(q75 - q25, 1e-9)
	if gap < max(iqr * 1.8, q50 * 0.25, 0.5):
		return None

	# Stronger evidence is needed when the split is less dramatic.
	if tail_ratio < 1.35 and v_max < 1.6 * q95 and v_max < 1.4 * q99:
		return None

	lower_top = max(lower_val * 0.92, lower_val + gap * 0.10, q90 * 0.96)
	upper_bottom = min(upper_val * 0.97, upper_val - gap * 0.10)
	upper_top = max(v_max * 1.32, upper_val * 1.22)

	if not (0 < lower_top < upper_bottom < upper_top):
		return None

	break_label = f"Break: {lower_top:.1f} to {upper_bottom:.1f}"
	return (0.0, lower_top), (upper_bottom, upper_top), break_label


def _style_brokenaxis_diagonals(bax: Any) -> None:
	"""Make zigzag markers bolder for publication readability."""
	handles = getattr(bax, "diag_handles", [])
	for item in handles:
		if isinstance(item, (list, tuple)):
			for h in item:
				if hasattr(h, "set_linewidth"):
					h.set_linewidth(2.4)
				if hasattr(h, "set_color"):
					h.set_color("black")
		else:
			if hasattr(item, "set_linewidth"):
				item.set_linewidth(2.4)
			if hasattr(item, "set_color"):
				item.set_color("black")
			if hasattr(item, "set_fontweight"):
				item.set_fontweight("bold")
			if hasattr(item, "set_fontsize"):
				item.set_fontsize(13)


@dataclass
class _LocalBrokenAxis:
	fig: plt.Figure
	axs: List[plt.Axes]
	diag_handles: List[Any]

	def bar(self, *args, **kwargs):
		bottom_bars = self.axs[-1].bar(*args, **kwargs)
		self.axs[0].bar(*args, **kwargs)
		return bottom_bars

	def set_title(self, *args, **kwargs):
		return self.axs[0].set_title(*args, **kwargs)

	def set_ylabel(self, *args, **kwargs):
		for ax in self.axs:
			ax.set_ylabel(*args, **kwargs)

	def set_xticks(self, *args, **kwargs):
		return self.axs[-1].set_xticks(*args, **kwargs)

	def set_xticklabels(self, *args, **kwargs):
		return self.axs[-1].set_xticklabels(*args, **kwargs)

	def grid(self, *args, **kwargs):
		for ax in self.axs:
			ax.grid(*args, **kwargs)

	def set_ylim(self, *args, **kwargs):
		for ax in self.axs:
			ax.set_ylim(*args, **kwargs)

	def get_ylim(self):
		return self.axs[-1].get_ylim()

	def get_legend(self):
		return self.axs[-1].get_legend()

	def scatter(self, *args, **kwargs):
		return self.axs[-1].scatter(*args, **kwargs)

	def text(self, *args, **kwargs):
		return self.axs[-1].text(*args, **kwargs)

	def axhline(self, y=0, *args, **kwargs):
		handles = []
		for ax in self.axs:
			handles.append(ax.axhline(y=y, *args, **kwargs))
		return handles


def _create_local_brokenaxis(fig: plt.Figure, base_ax: plt.Axes, lower_ylim: Tuple[float, float], upper_ylim: Tuple[float, float]) -> _LocalBrokenAxis:
	"""Create a simple two-panel broken y-axis that is compatible with the local plot code."""
	ss = base_ax.get_subplotspec()
	base_ax.remove()
	gs = ss.subgridspec(2, 1, height_ratios=[1, 3], hspace=0.05)
	top_ax = fig.add_subplot(gs[0])
	bottom_ax = fig.add_subplot(gs[1], sharex=top_ax)

	top_ax.set_ylim(upper_ylim)
	bottom_ax.set_ylim(lower_ylim)
	top_ax.spines["bottom"].set_visible(False)
	bottom_ax.spines["top"].set_visible(False)
	top_ax.tick_params(labelbottom=False)
	bottom_ax.xaxis.tick_bottom()

	# Draw stacked tildes at the break join (requested visual style).
	diag_handles: List[Any] = []
	diag_handles.append(
		top_ax.text(
			0.0,
			-0.06,
			"~",
			transform=top_ax.transAxes,
			ha="center",
			va="center",
			linespacing=0.75,
			color="black",
			clip_on=False,
		)
	)
	diag_handles.append(
		top_ax.text(
			0.0,
			0.06,
			"~",
			transform=top_ax.transAxes,
			ha="center",
			va="center",
			linespacing=0.75,
			color="black",
			clip_on=False,
		)
	)
	diag_handles.append(
		top_ax.text(
			1.0,
			-0.06,
			"~",
			transform=top_ax.transAxes,
			ha="center",
			va="center",
			linespacing=0.75,
			color="black",
			clip_on=False,
		)
	)
	diag_handles.append(
		top_ax.text(
			1.0,
			0.06,
			"~",
			transform=top_ax.transAxes,
			ha="center",
			va="center",
			linespacing=0.75,
			color="black",
			clip_on=False,
		)
	)

	return _LocalBrokenAxis(fig=fig, axs=[top_ax, bottom_ax], diag_handles=diag_handles)


def _maybe_create_brokenaxis(
	fig: plt.Figure,
	base_ax: plt.Axes,
	models: Sequence[str],
	metrics_by_model: Dict[str, Dict[str, Any]],
	category: str,
	metric_name: str,
	methods: Sequence[str],
	units: Optional[str],
) -> Tuple[Any, bool]:
	"""Create broken y-axis for outlier-heavy panel, otherwise return original axis."""
	vals = _collect_metric_group_means(models, metrics_by_model, category, metric_name, methods, units)
	break_cfg = _compute_axis_break_ylims(vals)
	if break_cfg is None:
		return base_ax, False

	lower_ylim, upper_ylim, break_label = break_cfg
	bax = _create_local_brokenaxis(fig, base_ax, lower_ylim, upper_ylim)
	_style_brokenaxis_diagonals(bax)
	if getattr(bax, "axs", None):
		top_ax = bax.axs[0]
		top_ax.text(
			0.98,
			0.90,
			break_label,
			transform=top_ax.transAxes,
			ha="right",
			va="top",
			fontsize=8,
			fontweight="bold",
			bbox=dict(facecolor="white", edgecolor="black", linewidth=0.7, alpha=0.85, boxstyle="round,pad=0.2"),
		)
	return bax, True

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
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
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


def plot_metric_with_ci_multi_grouped(models, metrics_by_model, category, metric_name, ax,
									 binary=True, title=None, ylabel=None, units=None, model_colors=None,
									 compact=False, cld_mode='method', methods=None,
									 random_baseline=None,
									 disable_y_cap: bool = False):
	"""
	X-axis: Methods (Dynamic)
	Bars: Grouped by Model inside each Method
	CI: 95% Confidence Interval
	cld_mode: 'global' (compares all bars), 'method' (within each prompt), 'model' (within each model)
	"""
	if methods is None:
		methods = METHOD_ORDER

	n_models = len(models)
	n_methods = len(methods)

	is_broken_axes = hasattr(ax, "axs") and isinstance(getattr(ax, "axs"), list)
	random_effective = None
	if random_baseline is not None and np.isfinite(random_baseline):
		candidate = float(random_baseline) * (100.0 if units == '%' else 1.0)
		if candidate > 0:
			random_effective = candidate
	y_cap = (2.0 * random_effective) if random_effective is not None else None
	if disable_y_cap:
		y_cap = None

	total_group_width = 0.8
	bar_width = total_group_width / max(1, n_models)
	x_base = np.arange(n_methods)
	label_specs = []

	# To store labels for statistical testing
	cld_mapping = {}

	if cld_mode == 'global':
		# Compare all bars in the entire subplot (N_methods * N_models comparisons)
		all_bar_data = {}
		for method, model in itertools.product(methods, models):
			data_list = _get_metric_raw_data(metrics_by_model[model], category, method, metric_name)
			data = np.array(data_list, dtype=float)
			all_bar_data[f"{method}_{model}"] = data[np.isfinite(data)]
		cld_mapping = _compute_cld_for_groups(all_bar_data, lower_is_better=True)

	elif cld_mode == 'method':
		# Compare models WITHIN each method group separately
		for method in methods:
			method_level_data = {}
			for model in models:
				summary = metrics_by_model.get(model)
				if summary is None:
					continue
				data_list = _get_metric_raw_data(summary, category, method, metric_name)
				data = np.array(data_list, dtype=float)
				method_level_data[model] = data[np.isfinite(data)]
			method_cld = _compute_cld_for_groups(method_level_data, lower_is_better=True)
			for model, letter in method_cld.items():
				cld_mapping[f"{method}_{model}"] = letter

	elif cld_mode == 'model':
		# Compare methods WITHIN each model separately
		for model in models:
			model_level_data = {}
			for method in methods:
				summary = metrics_by_model.get(model)
				if summary is None:
					continue
				data_list = _get_metric_raw_data(summary, category, method, metric_name)
				data = np.array(data_list, dtype=float)
				model_level_data[method] = data[np.isfinite(data)]
			model_cld = _compute_cld_for_groups(model_level_data, lower_is_better=True)
			for method, letter in model_cld.items():
				cld_mapping[f"{method}_{model}"] = letter

	for i, model in enumerate(models):
		means = []
		errors = []
		cld_letters = []

		for method in methods:
			summary = metrics_by_model.get(model)
			if summary is None:
				means.append(0)
				errors.append(0)
				cld_letters.append('')
				continue

			data_list = _get_metric_raw_data(summary, category, method, metric_name)
			data = np.array(data_list, dtype=float)
			data = data[np.isfinite(data)]
			n = len(data)
			cld_letters.append(cld_mapping.get(f"{method}_{model}", ''))

			if n == 0:
				means.append(0)
				errors.append(0)
				cld_letters[-1] = "N/A"
				continue

			mean_val = np.mean(data)
			# 95% CI Calculation
			if binary:
				# Bernoulli trial: 1.96 * sqrt(p(1-p)/n)
				se = np.sqrt(mean_val * (1 - mean_val) / n) if n > 0 else 0
			else:
				# Continuous mean: 1.96 * (std / sqrt(n))
				std_val = np.std(data, ddof=1) if n > 1 else 0
				se = std_val / np.sqrt(n)
			moe = 1.96 * se

			if units == '%':
				means.append(mean_val * 100)
				errors.append(moe * 100)
			else:
				means.append(mean_val)
				errors.append(moe)

		# Positioning bars side-by-side
		offset = (i - (n_models - 1) / 2) * bar_width
		x_pos = x_base + offset
		default_color = (0.55, 0.55, 0.55)
		bar_color = model_colors.get(model, default_color) if model_colors else default_color

		bars = ax.bar(x_pos, means, yerr=errors, width=bar_width * 0.9, color=bar_color,
					  alpha=0.8, capsize=3, label=model)

		# Defer labels/markers until final y-limits are known.
		for j, (bar, cld) in enumerate(zip(bars, cld_letters)):
			h = bar.get_height()
			overflow = bool(y_cap is not None and h > y_cap)
			err = float(errors[j]) if j < len(errors) else 0.0
			
			if cld == "N/A":
				label_specs.append({
					"x": bar.get_x() + bar.get_width() / 2,
					"height": h,
					"error": 0.0,
					"text": "N/A",
					"overflow": overflow,
					"is_na": True,
				})
				continue

			if h >= 0:
				if h < 0.005 and err < 0.005:
					# Skip adding annotation for true zeros to reduce visual clutter
					continue
					
				label_specs.append({
					"x": bar.get_x() + bar.get_width() / 2,
					"height": h,
					"error": max(0.0, err),
					"text": f'{h:.2f}',
					"cld": cld or '',
					"overflow": overflow,
					"is_na": False,
					"model": model,
					"bar_w": bar_width,  # used for x-offset to clear CI whisker
				})

	# Formatting each subplot - match Image 1 style: simple metric names
	if title:
		# Keep title as-is (e.g., "(a) Syntax Error Rate") to match Image 1 style
		subplot_title = title
	else:
		subplot_title = metric_name
	ax.set_title(subplot_title, fontsize=14, fontweight='bold', pad=15)
	if ylabel:
		ax.set_ylabel(ylabel, fontsize=14)
	if is_broken_axes:
		for sub_ax in ax.axs:
			sub_ax.grid(axis='y', linestyle='--', alpha=0.3)
		# for sub_ax in ax.axs[:-1]:
		# 	sub_ax.set_xticks([])
		bottom_ax = ax.axs[-1]
		bottom_ax.set_xticks(x_base)
		xtick_labels = []
		for m in methods:
			label = METHOD_DISPLAY.get(m, m)
			if m == "Method5_+Grounding" and metric_name in ASTERISK_METRIC_KEYS:
				label += "*"
			xtick_labels.append(label)
		bottom_ax.set_xticklabels(xtick_labels, rotation=0, ha='center', fontsize=12)
	else:
		ax.set_xticks(x_base)
		xtick_labels = []
		for m in methods:
			label = METHOD_DISPLAY.get(m, m)
			if m == "Method5_+Grounding" and metric_name in ASTERISK_METRIC_KEYS:
				label += "*"
			xtick_labels.append(label)
		ax.set_xticklabels(xtick_labels, rotation=0, ha='center', fontsize=12)
		ax.grid(axis='y', linestyle='--', alpha=0.3)
		
		# Determine if all values are zero for premium styling
		all_h = [s["height"] for s in label_specs if not s["is_na"]]
		all_err = [s["error"] for s in label_specs if not s["is_na"]]
		max_val = max([h + e for h, e in zip(all_h, all_err)]) if all_h else 0
		
		if max_val == 0:
			# Premium "All-Zero" Styling
			# 1. Standardized range for zero-plots to provide whitespace
			y_limit_top = 0.5 if units == '%' else 0.1
			ax.set_ylim(-0.02 * y_limit_top, y_limit_top)
			
			# 2. Subtle Ideal Zone shading (Narrowed for a "Target Band" look)
			ax.axhspan(0, 0.05, color='royalblue', alpha=0.08, lw=0, zorder=0)
			
			# 3. Transparent notice box
			ax.text(0.5, 0.5, "Zero errors observed\nacross all models/methods", 
					transform=ax.transAxes, ha='center', va='center', fontsize=10, 
					fontweight='bold', color='#555555', alpha=0.6,
					bbox=dict(facecolor='white', alpha=0.4, boxstyle='round,pad=0.5', edgecolor='none'))
		else:
			ax.set_ylim(bottom=0)
			current_ymin, current_ymax = ax.get_ylim()
			if y_cap is not None:
				ax.set_ylim(current_ymin, y_cap)
			else:
				# Give extra headroom for dense plots with many rotated vertical labels
				if disable_y_cap:
					headroom = 1.22
				else:
					headroom = 1.55 if n_models > 5 else 1.4
				ax.set_ylim(current_ymin, current_ymax * headroom)
		
		# 4. Baseline Anchor: Thickened y=0 line for professional anchoring
		ax.axhline(0, color='black', linewidth=1.2, alpha=0.8, zorder=5)

	# ── Selective annotation: best (min) + worst (max) per model FAMILY ──
	# Groups Gemma variants together, Qwen variants together, etc.
	# Result: up to 2 labels per family × n_families (typically 4 total).
	non_na = [s for s in label_specs if not s["is_na"]]
	na_only = [s for s in label_specs if s["is_na"]]

	def _coarse_family(model_name: str) -> str:
		n = model_name.lower()
		if 'gemma' in n: return 'gemma'
		if 'qwen' in n: return 'qwen'
		if 'dino' in n: return 'dino'
		return 'other'

	if len(non_na) > 2:
		from collections import defaultdict
		family_buckets = defaultdict(list)
		for s in non_na:
			s.setdefault("is_best", False)
			s.setdefault("is_worst", False)
			family_buckets[_coarse_family(s.get("model", ""))].append(s)

		selected_valued = []
		for fam, specs in family_buckets.items():
			if len(specs) >= 2:
				b = min(specs, key=lambda s: s["height"])
				w = max(specs, key=lambda s: s["height"])
				# Only annotate if they differ (avoid duplicate label on same bar)
				if b is not w:
					b["is_best"] = True
					w["is_worst"] = True
					selected_valued += [b, w]
				else:
					b["is_best"] = True
					selected_valued.append(b)
			else:
				selected_valued += specs
		label_specs = na_only + selected_valued
	else:
		for s in non_na:
			s.setdefault("is_best", False)
			s.setdefault("is_worst", False)
		label_specs = na_only + non_na

	# ── Option A: draw CLD letters at fixed base position for ALL non-NA bars ──
	# Separate from the best/worst value labels — ensures full statistical story.
	_cld_specs_all = [s for s in (na_only + non_na) if not s["is_na"] and s.get("cld")]

	# Draw labels and overflow markers after y-limits are finalized.
	if is_broken_axes:
		sorted_axes = sorted(ax.axs, key=lambda a: a.get_ylim()[0])
		bottom_axis = sorted_axes[0]
		top_axis = sorted_axes[-1]
		y_low_base, y_high_base = bottom_axis.get_ylim()
		cld_y = y_low_base + (y_high_base - y_low_base) * 0.03
		for cs in _cld_specs_all:
			bottom_axis.text(
				cs["x"], cld_y, cs["cld"],
				ha='center', va='bottom',
				fontsize=8, color='black', fontweight='bold',
			)
		for spec in label_specs:
			x = spec["x"]
			h = spec["height"]
			if spec["is_na"]:
				label_y = bottom_axis.get_ylim()[0] + (bottom_axis.get_ylim()[1] - bottom_axis.get_ylim()[0]) * 0.03
				bottom_axis.text(x, label_y, "N/A", ha="center", va="bottom",
					fontsize=10, color="gray", rotation=90, alpha=0.8)
				continue
			is_best = spec.get("is_best", False)
			is_worst = spec.get("is_worst", False)
			label_color = '#1a7a1a' if is_best else ('#cc2200' if is_worst else 'black')
			text = spec["text"]
			bw = spec.get("bar_w", 0.0)
			
			# Shift direction: flee to margins (left half -> shift left, right half -> shift right)
			center_x = (n_methods - 1) / 2.0
			is_left_half = (x < center_x)
			x_shift = -bw * 1.4 if is_left_half else bw * 1.4
			tip_x = x - (bw * 0.3) if is_left_half else x + (bw * 0.3)

			# Callout: fixed length, floating label (/- style)
			arrow_tip_y = h
			fixed_offset = y_range * 0.12 # Fixed visual length
			
			# Position ALL labels above the bar height for consistency
			text_y = h + fixed_offset
			ceiling_limit = y_high - y_range * 0.08
			is_overflow = (text_y > ceiling_limit) and is_worst
			
			if is_overflow:
				# Arrow points UP to the label outside the box
				text_y = y_high + y_range * 0.02
				curr_xy = (x + x_shift, text_y)
				curr_xytext = (tip_x, min(h, y_high - y_range * 0.01))
			else:
				text_y = min(text_y, ceiling_limit) 
				text_y = max(text_y, h + y_range * 0.03)
				curr_xy = (tip_x, arrow_tip_y)
				curr_xytext = (x + x_shift, text_y)

			target_axis.annotate(
				text,
				xy=curr_xy,
				xytext=curr_xytext,
				ha='center', va='bottom',
				fontsize=9, fontweight='bold', color=label_color,
				rotation=0,
				clip_on=False,
				arrowprops=dict(
					arrowstyle='->', color=label_color, lw=1.0,
					shrinkA=2, shrinkB=2,
					connectionstyle='arc3,rad=0',
				),
			)
	else:
		y_top = ax.get_ylim()[1]
		if y_top <= 0:
			y_top = 1.0
		label_ceiling = y_top * 0.93
		overflow_marker_y = y_top * 0.985
		# Draw CLD letters ABOVE each bar (above CI cap) — only for method groups
		# where ≥ 2 distinct letters exist (i.e., actual significant differences).
		if _cld_specs_all:
			xticks = ax.get_xticks()
			def _nearest_tick(xval):
				return min(xticks, key=lambda t: abs(t - xval)) if len(xticks) else xval
			from collections import defaultdict as _dd
			tick_groups = _dd(list)
			for cs in _cld_specs_all:
				tick_groups[_nearest_tick(cs["x"])].append(cs)
			cld_pad = y_top * 0.025  # small gap above CI cap
			for tick, group_specs in tick_groups.items():
				distinct = set(gs["cld"] for gs in group_specs)
				if len(distinct) < 2:
					continue  # all same letter → silent
				for cs in group_specs:
					cld_y = min(cs["height"] + cs.get("error", 0.0) + cld_pad, label_ceiling)
					ax.text(
						cs["x"], cld_y, cs["cld"],
						ha='center', va='bottom',
						fontsize=9, color='black', fontweight='bold',
					)
		for spec in label_specs:
			x = spec["x"]
			h = spec["height"]
			is_na = spec["is_na"]
			if is_na:
				ax.text(x, y_top * 0.02, "N/A", ha="center", va="bottom",
					fontsize=10, color="gray", rotation=90, alpha=0.8)
				continue
			is_best = spec.get("is_best", False)
			is_worst = spec.get("is_worst", False)
			label_color = '#1a7a1a' if is_best else ('#cc2200' if is_worst else 'black')
			text = spec["text"]
			bw = spec.get("bar_w", 0.0)
			
			# Shift direction: flee to margins (left half -> shift left, right half -> shift right)
			center_x = (n_methods - 1) / 2.0
			is_left_half = (x < center_x)
			x_shift = -bw * 1.4 if is_left_half else bw * 1.4
			tip_x = x - (bw * 0.3) if is_left_half else x + (bw * 0.3)

			# Fixed length arrow (/- style)
			arrow_tip_y = h
			fixed_offset = y_top * 0.12 # Fixed length relative to axis

			# Position ALL labels above the bar height for consistency
			text_y = h + fixed_offset
			ceiling_limit = y_top * 0.92
			is_overflow = (text_y > ceiling_limit) and is_worst

			if is_overflow:
				# Arrow points UP to the label outside the box
				text_y = y_top * 1.04
				curr_xy = (x + x_shift, text_y)
				curr_xytext = (tip_x, min(h, y_top * 0.985))
			else:
				text_y = min(text_y, ceiling_limit)
				text_y = max(text_y, h + y_top * 0.03)
				curr_xy = (tip_x, arrow_tip_y)
				curr_xytext = (x + x_shift, text_y)

			# Callout: horizontal text, straight diagonal arrow (/- style) to bar shoulder
			ax.annotate(
				text,
				xy=curr_xy,
				xytext=curr_xytext,
				ha='center', va='bottom',
				fontsize=9, fontweight='bold', color=label_color,
				rotation=0,
				clip_on=False,
				arrowprops=dict(
					arrowstyle='->', color=label_color, lw=1.0,
					shrinkA=2, shrinkB=2,
					connectionstyle='arc3,rad=0',
				),
			)


def plot_fewshot_comparison(
	dataset_summaries_map: Dict[str, List[Dict[str, Any]]],
	out_file: Path,
	title_prefix: str = "Few shot example effect on real data evaluation",
	mean_guess_baselines: Optional[Dict[str, float]] = None,
	disable_y_cap: bool = False,
) -> None:
	"""
	Generates a 3x3 layout comparing modalities across multiple models.
	X-axis: Prompting Methods (1-5).
	Bars: Modalities (Synth FS, Real FS, No Image) grouped by Model.
	"""
	dataset_keys = ["syn_fewshot_real_image", "real_fewshot_real_image", "real_fewshot_real_image_ablation"]
	
	active_keys = [dk for dk in dataset_keys if dk in dataset_summaries_map]
	if not active_keys:
		warnings.warn(f"[skip] modality comparison: no datasets found")
		return

	# Identify all models to build the groups (Restricted to specific families)
	allowed_families = {"gemma3", "qwen3-vl", "gemma4", "qwen3.5"}
	all_models_set = {
		s["model"] for dk in active_keys for s in dataset_summaries_map[dk]
		if _model_family_and_size(s.get("model", ""))[0] in allowed_families
		and "finetuned" not in s.get("model", "").lower() # Exclude finetuned models as requested
	}
	all_models = sorted(list(all_models_set), key=lambda m: _model_family_and_size(m) + (m,))
	base_colors = _build_family_model_colors(all_models)
	if "FewShot_DINOv2" in base_colors:
		base_colors["FewShot_DINOv2"] = (0.86, 0.08, 0.24, 1.0) # crimson
	
	# Grouping Logic: (Model, Dataset)
	# Each bar corresponds to a (Model, Modality) pair.
	group_order = []
	group_summaries = {}
	group_colors = {}
	dataset_idx_map = {dk: i for i, dk in enumerate(dataset_keys)}

	for model_name in all_models:
		for ds_key in active_keys:
			# Find summary for this model in this dataset
			found = [s for s in dataset_summaries_map[ds_key] if s.get("model") == model_name]
			if found:
				group_key = f"{model_name}_{ds_key}"
				group_order.append(group_key)
				group_summaries[group_key] = found[0]
				
				# Colors: Model base color shaded by modality index
				base_rgba = base_colors.get(model_name, (0.5, 0.5, 0.5, 1.0))
				ds_idx = dataset_idx_map[ds_key]
				# We use n_ds=3 for consistent shading even if some modalities are missing
				group_colors[group_key] = _get_modality_color(base_rgba, ds_idx, 3)

	fig, axes = plt.subplots(4, 2, figsize=(16, 22))
	full_title = f"{title_prefix} — Absolute Error with 95% CI\n"
	if disable_y_cap:
		full_title += " (Original Scale)"
	else:
		full_title += " (Y-Axis Capped at 2x Baseline)"
		
	
	specs = [
		("json_integrity_metrics", "syntax_error_rate", "(a) Syntax Error Rate", "%", "%", axes[0, 0]),
		("json_integrity_metrics", "nested_key_missing_rate", "(b) Key Missing Rate", "%", "%", axes[0, 1]),
		# BLEU-4 removed
		("geometrical_metrics", "dap_mae", "(c) DAP MAE", "MAE", "Days", axes[1, 0]),
		("geometrical_metrics", "plant_count_mae", "(d) Plant Count MAE", "MAE", "Count", axes[1, 1]),
		("geometrical_metrics", "plant_location_cd", "(e) Plant Location CD", "CD", "m", axes[2, 0]),
		("environmental_metrics", "sun_elevation_mae", "(f) Sun Elevation MAE", "MAE", "Deg", axes[2, 1]),
		("environmental_metrics", "sun_azimuth_mae", "(g) Sun Azimuth MAE", "MAE", "Deg", axes[3, 0]),
		("biophysical_metrics", "chlorophyll_mae", "(h) Chlorophyll MAE", "MAE", "ug/cm2", axes[3, 1]),
	]

	plot_methods = list(METHOD_ORDER)

	for cat, met, label, ylabel, units, ax in specs:
		is_binary_ci = met == "syntax_error_rate"
		is_percentage = units == "%"
		if met in USE_BREAK_METRICS:
			plot_ax, used_break = _maybe_create_brokenaxis(
				fig,
				ax,
				group_order,
				group_summaries,
				cat,
				met,
				plot_methods,
				units,
			)
		else:
			plot_ax, used_break = ax, False
		random_baseline = None
		if mean_guess_baselines and met in mean_guess_baselines:
			random_baseline = mean_guess_baselines[met].get("random")
		
		plot_metric_with_ci_multi_grouped(
			models=group_order,
			metrics_by_model=group_summaries,
			category=cat,
			metric_name=met,
			ax=plot_ax,
			binary=is_binary_ci,
			title=label,
			ylabel=ylabel,
			units=units,
			model_colors=group_colors,
			methods=plot_methods,
			cld_mode='method',
			compact=True,
			random_baseline=random_baseline,
			disable_y_cap=disable_y_cap or used_break,
		)

		if mean_guess_baselines and met in mean_guess_baselines:
			b_data = mean_guess_baselines[met]
			for b_type, b_style, b_color, b_alpha in [
				("median", "-.", "royalblue", 0.95),
				("random", ":", "crimson", 0.65),
			]:
				base_val = b_data.get(b_type)
				if base_val is not None:
					eff_val = base_val * 100 if is_percentage else base_val
					plot_ax.axhline(eff_val, color=b_color, linestyle=b_style, linewidth=1.6, alpha=b_alpha, zorder=5)
			if not used_break and not disable_y_cap:
				_apply_upper_limit_from_random_baseline(plot_ax, b_data.get("random"), is_percentage)


	# Remove individual subplots legends
	for ax in axes.flatten():
		if ax.get_legend(): ax.get_legend().remove()
	
	# Figure Title (1 line, so colorbar has room)
	fig.suptitle(
		full_title,
		fontsize=24,
		fontweight="bold",
		y=0.99,
		linespacing=1.2,
	)

	# Draw individual colorbars per model showing their [Syn | Real] shades
	start_x, total_w = _draw_modality_legend_matrix(fig, all_models, base_colors, y_pos=0.930)
	
	# Draw baseline lines legend on the right
	_draw_baseline_line_legend(fig, start_x + total_w + 0.02, y_pos=0.915)
	# CI note as subtitle text sits just below the colorbar
	fig.text(0.05, 0.005, M5_ASTERISK_FOOTNOTE, ha='left', fontsize=11, fontstyle='italic', alpha=0.85)
	fig.subplots_adjust(top=0.88, bottom=0.05, left=0.07, right=0.98, hspace=0.38, wspace=0.22)

	ensure_dir(out_file.parent)
	plt.savefig(out_file, dpi=300, bbox_inches="tight")
	plt.close()


def _draw_modality_colorbars(
	fig: plt.Figure,
	model_names: Sequence[str],
	base_colors: Dict[str, Tuple[float, float, float, float]],
	cb_y_pos: float = 0.865,
) -> None:
	"""
	Draws model-specific multi-segment colorbars identifying modalities (Synth, Real, No Image).
	Similar to the reference provided by the user.
	"""
	import matplotlib as mpl
	if not model_names:
		return

	n_models = len(model_names)
	
	# Responsive scaling for colorbars
	total_avail_w = 0.92  # 92% of figure width
	gap = 0.04 if n_models < 4 else 0.025
	cb_w = (total_avail_w - (n_models - 1) * gap) / n_models
	cb_h = 0.007  # Standardized for top-tier journal style
	start_x = 0.5 - total_avail_w / 2.0
	
	modality_labels = ["Synth", "Real", "No Image"]
	n_mod = len(modality_labels)

	for i, mname in enumerate(model_names):
		base_rgba = base_colors.get(mname, (0.5, 0.5, 0.5, 1.0))
		x_pos = start_x + i * (cb_w + gap)
		
		# Create discrete colormap for the 3 modalities
		mod_colors = [_get_modality_color(base_rgba, j, n_mod) for j in range(n_mod)]
		cmap = mpl.colors.ListedColormap(mod_colors)
		bounds = list(range(n_mod + 1))
		norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
		
		cax = fig.add_axes([x_pos, cb_y_pos, cb_w, cb_h])
		cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, orientation="horizontal")
		
		# Set styling according to reference
		cb.set_ticks([j + 0.5 for j in range(n_mod)])
		cb.set_ticklabels(modality_labels)
		cb.ax.tick_params(labelsize=9, pad=1)
		cb.outline.set_linewidth(0.5)
		
		# Model name as colorbar label (placed below by default in horizontal)
		display_name = mname.replace("_", " ").title()
		cb.set_label(f"{display_name} Fewshot -> Real Eval", fontsize=10, fontweight="bold", labelpad=5)


def _draw_family_colorbars(
	fig: plt.Figure,
	model_order: Sequence[str],
	colors: Dict[str, Tuple[float, float, float, float]],
	cb_y_pos: float = 0.875,
) -> None:
	import matplotlib as mpl

	families = [
		("Gemma3", [m for m in model_order if _model_family_and_size(m)[0] == "gemma3"]),
		("Gemma4", [m for m in model_order if _model_family_and_size(m)[0] == "gemma4"]),
		("Qwen3-VL", [m for m in model_order if _model_family_and_size(m)[0] == "qwen3-vl"]),
		("Qwen3.5", [m for m in model_order if _model_family_and_size(m)[0] == "qwen3.5"]),
		("Other", [m for m in model_order if _model_family_and_size(m)[0] == "other"]),
	]
	families = [(name, models) for name, models in families if models]

	if not families:
		return

	cb_width = 0.16
	cb_height = 0.007  # Slim colorbar strip only
	gap = 0.02
	n_fams = len(families)
	total_w = n_fams * cb_width + (n_fams - 1) * gap
	start_x = 0.5 - total_w / 2.0

	for i, (fam_name, fam_models) in enumerate(families):
		fam_colors = [colors[m] for m in fam_models]
		cax = fig.add_axes([start_x + i * (cb_width + gap), cb_y_pos, cb_width, cb_height])

		fam_colors_alpha = []
		for c in fam_colors:
			c_list = list(c)
			if len(c_list) == 3:
				c_list.append(0.85)
			else:
				c_list[3] = 0.85
			fam_colors_alpha.append(c_list)

		cmap = mpl.colors.ListedColormap(fam_colors_alpha)
		bounds = list(range(len(fam_models) + 1))
		norm = mpl.colors.BoundaryNorm(bounds, cmap.N)

		cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, orientation="horizontal")
		cb.set_ticks([j + 0.5 for j in range(len(fam_models))])
		cb.set_ticklabels([_model_size_tick_label(m) for m in fam_models])
		cb.set_label(fam_name, fontsize=12, labelpad=5, fontweight="bold")
		cb.ax.tick_params(labelsize=10, pad=2)

	return start_x, total_w


def plot_comparative_performance(
	dataset_name: str,
	summaries: List[Dict[str, Any]],
	out_file: Path,
	smape: bool = False,
	model_filter: Optional[Sequence[str]] = None,
	mean_guess_baselines: Optional[Dict[str, float]] = None,
	disable_y_cap: bool = False,
) -> None:
	selected = [s for s in summaries if isinstance(s.get("model"), str)]
	if model_filter:
		wanted = {m.lower() for m in model_filter}
		selected = [s for s in selected if str(s.get("model", "")).lower() in wanted]

	selected = [
		s for s in selected
		if _model_family_and_size(str(s.get("model", "")))[0] in {"gemma3", "qwen3-vl", "gemma4", "qwen3.5"}
		and "finetuned" not in str(s.get("model", "")).lower()
	]

	if not selected:
		warnings.warn(f"[skip] {dataset_name}: no matching model summaries for 5x2 figure")
		return

	selected = sorted(selected, key=lambda s: _model_family_and_size(str(s.get("model", ""))) + (str(s.get("model", "")),))
	model_order = [str(s.get("model", "")) for s in selected]
	summaries_by_model = {str(s.get("model", "")): s for s in selected}
	methods = _collect_methods(selected)
	if not methods:
		warnings.warn(f"[skip] {dataset_name}: no methods found for 5x2 figure")
		return

	if smape:
		metric_specs = [
			("json_integrity_metrics", "syntax_error_rate", "(a) Syntax Error Rate", "%"),
			("json_integrity_metrics", "nested_key_missing_rate", "(b) Key Missing Rate", "%"),
			# BLEU-4 removed
			("geometrical_metrics", "dap_smape", "(c) DAP sMAPE", "%"),
			("geometrical_metrics", "plant_count_smape", "(d) Plant Count sMAPE", "%"),
			("geometrical_metrics", "plant_location_cd", "(e) Plant Location CD", "m"),
			("environmental_metrics", "sun_elevation_smape", "(f) Sun Elevation sMAPE", "%"),
			("environmental_metrics", "sun_azimuth_smape", "(g) Sun Azimuth sMAPE", "%"),
			("biophysical_metrics", "chlorophyll_smape", "(h) Chlorophyll sMAPE", "%"),
		]
		title = f"{dataset_name}\nMulti-Model Performance Comparison - Percentage Errors (sMAPE)"
	else:
		metric_specs = [
			("json_integrity_metrics", "syntax_error_rate", "(a) Syntax Error Rate", "%"),
			("json_integrity_metrics", "nested_key_missing_rate", "(b) Key Missing Rate", "%"),
			# BLEU-4 removed
			("geometrical_metrics", "dap_mae", "(c) DAP MAE", "Days"),
			("geometrical_metrics", "plant_count_mae", "(d) Plant Count MAE", "Count"),
			("geometrical_metrics", "plant_location_cd", "(e) Plant Location CD", "m"),
			("environmental_metrics", "sun_elevation_mae", "(f) Sun Elevation MAE", "Deg"),
			("environmental_metrics", "sun_azimuth_mae", "(g) Sun Azimuth MAE", "Deg"),
			("biophysical_metrics", "chlorophyll_mae", "(h) Chlorophyll MAE", "ug/cm2"),
		]
		title = f"{dataset_name}\nMulti-Model Performance Comparison - Absolute Errors (MAE)"

	colors = _build_family_model_colors(model_order)
	fig, axes = plt.subplots(4, 2, figsize=(16, 22))
	# 2-line suptitle (title only) + separate CI subtitle below colorbars
	# This prevents the 3-line suptitle from overlapping with colorbars
	fig.suptitle(
		title,
		fontsize=24,
		fontweight="bold",
		y=0.99,
		linespacing=1.2,
	)

	for idx, (cat_key, metric_key, label, ylabel) in enumerate(metric_specs):
		ax = axes[idx // 2, idx % 2]
		
		# Determine binary and units
		is_binary_ci = metric_key == "syntax_error_rate"
		is_percentage = ((smape and metric_key.endswith('_smape')) or metric_key in ("syntax_error_rate", "nested_key_missing_rate"))
		plot_units = '%' if is_percentage else None
		if metric_key in USE_BREAK_METRICS:
			plot_ax, used_break = _maybe_create_brokenaxis(
				fig,
				ax,
				model_order,
				summaries_by_model,
				cat_key,
				metric_key,
				methods,
				plot_units,
			)
		else:
			plot_ax, used_break = ax, False
		random_baseline = None
		if (not smape) and mean_guess_baselines and metric_key in mean_guess_baselines:
			random_baseline = mean_guess_baselines[metric_key].get("random")
		
		# Selective scale handling: even in 'original scale' mode, we keep CD capped to prevent extreme outliers from ruining the plot layout.
		should_disable_cap = (disable_y_cap or used_break) and metric_key != 'plant_location_cd'
		
		plot_metric_with_ci_multi_grouped(
			models=model_order,
			metrics_by_model=summaries_by_model,
			category=cat_key,
			metric_name=metric_key,
			ax=plot_ax,
			binary=is_binary_ci,
			title=label,
			ylabel=ylabel,
			units=plot_units,
			model_colors=colors,
			methods=methods,
			random_baseline=random_baseline,
			disable_y_cap=should_disable_cap,
		)
		
		# Add baseline if available
		if (not smape) and mean_guess_baselines and metric_key in mean_guess_baselines:
			b_data = mean_guess_baselines[metric_key]
			for b_type, b_style, b_color, b_alpha in [
				("median", "-.", "royalblue", 0.95),
				("random", ":", "crimson", 0.65),
			]:
				baseline_value = b_data.get(b_type)
				if baseline_value is not None:
					if is_percentage: baseline_value *= 100
					plot_ax.axhline(y=baseline_value, color=b_color, linestyle=b_style, linewidth=2.0, alpha=b_alpha, zorder=5)
			if not should_disable_cap:
				_apply_upper_limit_from_random_baseline(plot_ax, b_data.get("random"), is_percentage)

	# Layout: suptitle(2 lines, ~0.96 bottom) → colorbar(0.930-0.943) → subplots(top=0.925)
	start_x, total_w = _draw_family_colorbars(fig, model_order, colors, cb_y_pos=0.930)
	
	if (not smape) and mean_guess_baselines:
		_draw_baseline_line_legend(fig, start_x + total_w + 0.02, y_pos=0.915)

	# CI note as subtitle text sits just below the colorbar
	fig.text(0.05, 0.005, M5_ASTERISK_FOOTNOTE, ha='left', fontsize=11, fontstyle='italic', alpha=0.85)

	fig.subplots_adjust(top=0.88, bottom=0.05, left=0.07, right=0.98, hspace=0.38, wspace=0.22)
	ensure_dir(out_file.parent)
	plt.savefig(out_file, dpi=300, bbox_inches="tight")
	plt.close(fig)


def plot_performance_by_dap(
	dataset_name: str,
	synthetic_dataset_dir: Optional[Path],
	model_names: Sequence[str],
	out_file: Path,
	partial: bool,
	per_model_dap: Optional[Dict[str, Dict[int, Dict[str, Dict[str, List[float]]]]]] = None,
	mean_guess_baselines: Optional[Dict[str, float]] = None,
	disable_y_cap: bool = False,
) -> None:
	import matplotlib as mpl

	metric_specs_full = [
		("syntax_error_rate", "(a) Syntax Error Rate", "%"),
		("nested_key_missing_rate", "(b) Key Missing Rate", "%"),
		("dap_mae", "(c) DAP MAE", "Days"),
		("plant_count_mae", "(d) Plant Count MAE", "Count"),
		("plant_location_cd", "(e) Plant Location CD", "m"),
		("sun_elevation_mae", "(f) Sun Elevation MAE", "Deg"),
		("sun_azimuth_mae", "(g) Sun Azimuth MAE", "Deg"),
		("chlorophyll_mae", "(h) Chlorophyll MAE", "ug/cm2"),
	]
	metric_specs = metric_specs_full[:3] if partial else metric_specs_full

	if per_model_dap is None:
		if synthetic_dataset_dir is None:
			warnings.warn(f"[skip] {dataset_name}: missing synthetic_dataset_dir for DAP figure")
			return
		# Filter models: must exist and NOT be finetuned
		available_models = [
			m for m in model_names 
			if (synthetic_dataset_dir / m).is_dir() and "finetuned" not in m.lower()
		]
		if not available_models:
			warnings.warn(f"[skip] {dataset_name}: no non-finetuned models found for DAP figure")
			return
		per_model_dap = {m: _build_dap_mae_summary(synthetic_dataset_dir / m) for m in available_models}
	else:
		available_models = [m for m in model_names if m in per_model_dap and "finetuned" not in m.lower()]
	
	if not available_models:
		warnings.warn(f"[skip] {dataset_name}: no requested models found for DAP figure")
		return

	daps = sorted({d for m in available_models for d in per_model_dap[m].keys()})
	if not daps:
		warnings.warn(f"[skip] {dataset_name}: no DAP-tagged stems for DAP figure")
		return

	methods = [m for m in METHOD_ORDER if any(m in per_model_dap[model].get(d, {}) for model in available_models for d in daps)]
	if not methods:
		warnings.warn(f"[skip] {dataset_name}: no method-wise records for DAP figure")
		return

	# Use the common family-based colors as bases
	base_family_colors = _build_family_model_colors(available_models)

	# Group results by (model, DAP) for compatibility with plot_metric_with_ci_multi_grouped
	group_order = []
	group_summaries = {}
	group_colors = {}
	
	for model_name in available_models:
		family, _ = _model_family_and_size(model_name)
		# Use vibrant colormaps matching 01_ plots
		if family in ("gemma3", "gemma4"):
			family_cmap = cm.Blues
		elif family in ("qwen3-vl", "qwen3.5"):
			family_cmap = cm.Oranges
		else:
			family_cmap = cm.Greys
		
		# Linear scale across the colormap for DAPs (Standard range 0.4 to 0.9)
		dap_colors = family_cmap(np.linspace(0.40, 0.90, len(daps)))
		
		for idx, dap in enumerate(daps):
			group_key = f"{model_name}_DAP{dap}"
			group_order.append(group_key)
			
			# Extract vibrant color for this DAP segment
			rgba = dap_colors[idx]
			group_colors[group_key] = (float(rgba[0]), float(rgba[1]), float(rgba[2]), 0.85)
			
			# Construct dummy summary for this (Model, DAP) group
			group_summaries[group_key] = {
				"model": group_key,
				"metrics": {
					method: {
						f"{met_key}_raw": per_model_dap[model_name][dap].get(method, {}).get(met_key, [])
						for met_key, _, _ in metric_specs_full
					}
					for method in methods
				}
			}

	n_cols = 2
	n_rows = 4
	fig, axes = plt.subplots(4, 2, figsize=(16, 22))
	ax_arr = np.array(axes).reshape(-1)
	# Two-line suptitle matching Image 1 style
	# Format: Dataset context on line 1, analysis type on line 2
	if ":" in dataset_name:
		base_title = dataset_name.split(":")[0]
	else:
		base_title = dataset_name
	type_str = "Percentage Errors (sMAPE)" if metric_specs[0][0].endswith("_smape") else "Absolute Errors (MAE)"
	if disable_y_cap:
		type_str += " (Original Scale)"
	fig.suptitle(f"{base_title}\nMulti-Model Performance Comparison - {type_str}", fontsize=24, fontweight="bold", y=0.99)
	
	for idx, (metric_key, title, ylabel) in enumerate(metric_specs):
		ax = ax_arr[idx]
		is_binary_ci = metric_key == "syntax_error_rate"
		is_percentage = metric_key in ("syntax_error_rate", "nested_key_missing_rate")
		plot_units = '%' if is_percentage else None
		if metric_key in USE_BREAK_METRICS:
			plot_ax, used_break = _maybe_create_brokenaxis(
				fig,
				ax,
				group_order,
				group_summaries,
				"metrics",
				metric_key,
				methods,
				plot_units,
			)
		else:
			plot_ax, used_break = ax, False
		random_baseline = None
		if mean_guess_baselines and metric_key in mean_guess_baselines:
			random_baseline = mean_guess_baselines[metric_key].get("random")
		
		# Call CI-aware plotting function
		plot_metric_with_ci_multi_grouped(
			models=group_order,
			metrics_by_model=group_summaries,
			category="metrics",
			metric_name=metric_key,
			ax=plot_ax,
			binary=is_binary_ci,
			title=title,
			ylabel=ylabel,
			units=plot_units,
			model_colors=group_colors,
			methods=methods,
			cld_mode='method', # Compare (Model, DAP) groups within each method
			random_baseline=random_baseline,
			disable_y_cap=used_break or disable_y_cap,
		)

		if mean_guess_baselines and metric_key in mean_guess_baselines:
			b_data = mean_guess_baselines[metric_key]
			for b_type, b_style, b_color, b_alpha in [
				("median", "-.", "royalblue", 0.95),
				("random", ":", "crimson", 0.65),
			]:
				baseline_value = b_data.get(b_type)
				if baseline_value is not None:
					if is_percentage: baseline_value *= 100
					plot_ax.axhline(y=baseline_value, color=b_color, linestyle=b_style, linewidth=1.2, alpha=b_alpha, zorder=5)
			if not used_break and not disable_y_cap:
				_apply_upper_limit_from_random_baseline(plot_ax, b_data.get("random"), is_percentage)

	for j in range(len(metric_specs), len(ax_arr)):
		ax_arr[j].axis("off")

	# Remove individual subplots legends
	for ax in axes.flatten():
		if ax.get_legend(): ax.get_legend().remove()

	# Logic for drawing separate DAP colorbars per model - matching Image 1 style
	# Group models by family to match Image 1's layout
	family_groups = {}
	for model_name in available_models:
		family, _ = _model_family_and_size(model_name)
		if family not in family_groups:
			family_groups[family] = []
		family_groups[family].append(model_name)
	
	# Use same style as _draw_family_colorbars for consistency with Image 1
	cb_height = 0.007  # Slim colorbar strip only
	gap_between_families = 0.08
	n_families = len(family_groups)
	
	# Calculate total width based on number of DAP values
	total_w_cbs = n_families * (len(daps) * 0.04) + (n_families - 1) * gap_between_families
	start_x_cbs = 0.5 - total_w_cbs / 2.0
	
	current_x = start_x_cbs
	for family, models in family_groups.items():
		# Only show first model per family with DAP ticks (simpler, matches Image 1)
		model_name = models[0]
		colors_for_model = [group_colors[f"{model_name}_DAP{dap}"] for dap in daps]
		cb_width = len(daps) * 0.04
		
		cax = fig.add_axes([current_x, 0.930, cb_width, cb_height])
		
		cmap = mpl.colors.ListedColormap(colors_for_model)
		bounds = list(range(len(daps) + 1))
		norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
		
		cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, orientation="horizontal")
		cb.set_ticks([j + 0.5 for j in range(len(daps))])
		
		# Format family name to match Image 1 style
		family_pretty = {
			"gemma3": "Gemma3",
			"gemma4": "Gemma4",
			"qwen3-vl": "Qwen3-VL",
			"qwen3.5": "Qwen3.5",
		}.get(family, family.capitalize())
		
		cb.set_ticklabels([f"{d} DAP" for d in daps])
		cb.set_label(family_pretty, fontsize=12, labelpad=5, fontweight="bold")
		cb.ax.tick_params(labelsize=10, pad=2)
		
		current_x += cb_width + gap_between_families

	# Baseline legend on top right
	if mean_guess_baselines:
		# Draw the baseline line legend at the end of the colorbar row
		_draw_baseline_line_legend(fig, current_x + 0.02, y_pos=0.915)

	# CI note as subtitle text sits just below the colorbar
	fig.text(0.05, 0.005, M5_ASTERISK_FOOTNOTE, ha='left', fontsize=11, fontstyle='italic', alpha=0.85)
	fig.subplots_adjust(top=0.88, bottom=0.05, left=0.07, right=0.98, hspace=0.38, wspace=0.22)

	ensure_dir(out_file.parent)
	plt.savefig(out_file, dpi=300, bbox_inches="tight")
	plt.close(fig)

def plot_performance_by_dap_lines(
	dataset_name: str,
	synthetic_dataset_dir: Optional[Path],
	model_names: List[str],
	out_file: Path,
	partial: bool = False,
	per_model_dap: Optional[Dict[str, Dict[int, Dict[str, Dict[str, List[float]]]]]] = None,
	mean_guess_baselines: Optional[Dict[str, float]] = None,
	disable_y_cap: bool = False,
) -> None:
	import matplotlib as mpl
	
	metric_specs_full = [
		("syntax_error_rate", "(a) Syntax Error Rate", "%"),
		("nested_key_missing_rate", "(b) Key Missing Rate", "%"),
		("dap_mae", "(c) DAP MAE", "Days"),
		("plant_count_mae", "(d) Plant Count MAE", "Count"),
		("plant_location_cd", "(e) Plant Location CD", "m"),
		("sun_elevation_mae", "(f) Sun Elevation MAE", "Deg"),
		("sun_azimuth_mae", "(g) Sun Azimuth MAE", "Deg"),
		("chlorophyll_mae", "(h) Chlorophyll MAE", "ug/cm2"),
	]
	metric_specs = metric_specs_full[:3] if partial else metric_specs_full

	if per_model_dap is None:
		return
	
	available_models = [m for m in model_names if m in per_model_dap and "finetuned" not in m.lower()]
	if not available_models: return

	daps = sorted({d for m in available_models for d in per_model_dap[m].keys()})
	if not daps: return

	methods = [m for m in METHOD_ORDER if any(m in per_model_dap[model].get(d, {}) for model in available_models for d in daps)]
	if not methods: return

	fig, axes = plt.subplots(4, 2, figsize=(16, 22))
	ax_arr = np.array(axes).reshape(-1)
	
	base_title = dataset_name.split(":")[0] if ":" in dataset_name else dataset_name
	type_str = "Percentage Errors (sMAPE)" if metric_specs[0][0].endswith("_smape") else "Absolute Errors (MAE)"
	if disable_y_cap: type_str += " (Original Scale)"
	fig.suptitle(f"{base_title}\nTemporal Trends by Method - {type_str}", fontsize=24, fontweight="bold", y=0.99)
	
	method_colors = {"Method1_Baseline": "gray", "Method2_+Schema": "orange", "Method3_+FewshotJSON": "green", "Method4_+FewshotImages": "royalblue", "Method5_+Grounding": "crimson"}
	method_markers = {"Method1_Baseline": "o", "Method2_+Schema": "s", "Method3_+FewshotJSON": "^", "Method4_+FewshotImages": "D", "Method5_+Grounding": "*"}

	for idx, (metric_key, title, ylabel) in enumerate(metric_specs):
		ax = ax_arr[idx]
		is_percentage = metric_key in ("syntax_error_rate", "nested_key_missing_rate")
		
		# 1. Gather all values by DAP and Method to compute CLD
		data_by_dap_method = {d: {} for d in daps}
		for dap in daps:
			for method in methods:
				all_vals = []
				for model in available_models:
					vals = per_model_dap[model].get(dap, {}).get(method, {}).get(metric_key, [])
					all_vals.extend(vals)
				data_by_dap_method[dap][method] = all_vals
		
		# 2. Compute CLD per DAP
		dap_cld = {}
		for dap in daps:
			groups_dict = {m: v for m, v in data_by_dap_method[dap].items() if len(v) > 0}
			if len(groups_dict) > 1:
				cld = _compute_cld_for_groups(groups_dict, lower_is_better=not is_percentage)
				if len(set(cld.values())) >= 2:
					dap_cld[dap] = cld

		# For multiple models, we average their performance per DAP and Method
		final_points = []
		for method in methods:
			y_means = []
			y_errs = []
			x_daps = []
			color = method_colors.get(method, "black")
			
			for dap in daps:
				data_list = data_by_dap_method[dap].get(method, [])
				data = np.array(data_list, dtype=float)
				data = data[np.isfinite(data)]
				if len(data) > 0:
					mean_val = np.mean(data)
					if is_percentage:
						# bernoulli
						se = np.sqrt(mean_val * (1 - mean_val) / len(data))
						mean_val_scaled = mean_val * 100
						err_val = 1.96 * se * 100
					else:
						se = np.std(data, ddof=1) / np.sqrt(len(data)) if len(data) > 1 else 0
						mean_val_scaled = mean_val
						err_val = 1.96 * se
						
					y_means.append(mean_val_scaled)
					y_errs.append(err_val)
					x_daps.append(dap)
			
			if len(x_daps) > 0:
				color = method_colors.get(method, "black")
				marker = method_markers.get(method, "o")
				display_name = METHOD_DISPLAY.get(method, method).replace("\n", " ")
				ax.errorbar(x_daps, y_means, yerr=y_errs, marker=marker, color=color, 
							linestyle='-', linewidth=2, markersize=8, capsize=4, label=display_name, alpha=0.8)

				# Add data labels for quantitative analysis
				for x_val, y_val in zip(x_daps, y_means):
					ax.annotate(f"{y_val:.1f}", (x_val, y_val),
								textcoords="offset points", xytext=(0, 10),
								ha='center', va='bottom', color=color,
								fontsize=9, fontweight='bold',
								bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.6),
								zorder=10)

				method_short = method.split('_')[0]
				if method_short.startswith("Method"):
					method_short = "M" + method_short[6:]
				elif method == "FewShot_DINOv2":
					method_short = "DINOv2"
				elif method == "FewShot_DINOv3_sat":
					method_short = "DINOv3"
				
				final_points.append({
					"y": y_means[-1],
					"x": x_daps[-1],
					"label": method_short,
					"color": color
				})
		
		# Annotate with staggered dotted arrows
		if final_points:
			final_points.sort(key=lambda p: p["y"])
			for i, p in enumerate(final_points):
				offset_y = (i - (len(final_points) - 1) / 2.0) * 18 # 18 points vertical separation
				ax.annotate(
					p["label"], 
					xy=(p["x"], p["y"]), 
					xytext=(15, offset_y),
					textcoords="offset points", 
					va="center", 
					ha="left",
					color=p["color"], 
					fontsize=13, 
					fontweight="bold",
					bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7),
					arrowprops=dict(arrowstyle="-", linestyle=":", color=p["color"], alpha=0.7)
				)

		# 4. Draw CLD annotations (Aggregated by letter to avoid duplicates/overlap)
		dap_annotations = {}
		for dap in daps:
			cld = dap_cld.get(dap)
			if not cld: continue
			
			letter_groups = {}
			for method, letter in cld.items():
				if not letter or letter == "-": continue
				data_list = data_by_dap_method[dap].get(method, [])
				data = np.array(data_list, dtype=float)
				data = data[np.isfinite(data)]
				if len(data) > 0:
					mean_val = np.mean(data)
					se = np.sqrt(mean_val * (1 - mean_val) / len(data)) if is_percentage else (np.std(data, ddof=1) / np.sqrt(len(data)) if len(data) > 1 else 0)
					y = (mean_val + 1.96 * se) * (100 if is_percentage else 1)
					if letter not in letter_groups:
						letter_groups[letter] = []
					letter_groups[letter].append((y, method_colors.get(method, "black")))
			
			sorted_letters = []
			for l, items in letter_groups.items():
				max_y = max([i[0] for i in items])
				c = "black"
				sorted_letters.append({"l": l, "y": max_y, "c": c})
			
			sorted_letters.sort(key=lambda x: x["y"])
			# Minimal separation heuristic
			if len(sorted_letters) > 1:
				y_range = ax.get_ylim()[1] - ax.get_ylim()[0] if ax.get_ylim()[1] != ax.get_ylim()[0] else 1.0
				min_sep = y_range * 0.05
				for i in range(1, len(sorted_letters)):
					if sorted_letters[i]["y"] - sorted_letters[i-1]["y"] < min_sep:
						sorted_letters[i]["y"] = sorted_letters[i-1]["y"] + min_sep

			for item in sorted_letters:
				ax.text(dap, item["y"], 
						item["l"], color=item["c"],
						fontsize=11, fontweight='bold', ha='center', va='bottom',
						bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.5))
				
		ax.set_title(title, fontsize=16, fontweight='bold', pad=15)
		if ylabel: ax.set_ylabel(ylabel, fontsize=15)
		ax.set_xlabel("Days After Planting (DAP)", fontsize=14)
		ax.tick_params(axis='both', which='major', labelsize=12)
		ax.set_xticks(daps)
		ax.set_xlim(left=daps[0] - 2, right=daps[-1] + (daps[-1] - daps[0]) * 0.12) # Extra space for direct labels
		ax.grid(True, linestyle='--', alpha=0.4)
		ax.axhline(0, color='black', linewidth=1.2, alpha=0.8, zorder=5)
		
		if mean_guess_baselines and metric_key in mean_guess_baselines:
			b_data = mean_guess_baselines[metric_key]
			for b_type, b_style, b_color, b_alpha in [("median", "-.", "royalblue", 0.95), ("random", ":", "crimson", 0.65)]:
				b_val = b_data.get(b_type)
				if b_val is not None:
					ax.axhline(b_val * (100 if is_percentage else 1), color=b_color, linestyle=b_style, alpha=b_alpha, label=f"Baseline ({b_type})", zorder=4)

		if not disable_y_cap:
			if mean_guess_baselines and metric_key in mean_guess_baselines and mean_guess_baselines[metric_key].get("random") is not None:
				cap = mean_guess_baselines[metric_key]["random"] * (100 if is_percentage else 1) * 2.0
				ax.set_ylim(bottom=-cap*0.02, top=cap)
			else:
				ax.set_ylim(bottom=0)
		else:
			# For disable_y_cap=True (Original scale), add slight top headroom 
			# so baselines don't perfectly stick to the upper spine.
			y_min, y_max = ax.get_ylim()
			if y_max > y_min:
				ax.set_ylim(top=y_max + (y_max - y_min) * 0.05)
				
	# Remove unused subplots
	for j in range(len(metric_specs), len(ax_arr)):
		ax_arr[j].axis("off")

	# Legend
	all_handles = []
	all_labels = []
	for ax in ax_arr:
		h, l = ax.get_legend_handles_labels()
		for handle, label in zip(h, l):
			if label not in all_labels:
				all_labels.append(label)
				all_handles.append(handle)
				
	methods_labels = [l for l in all_labels if "Baseline (" not in l]
	baselines_labels = [l for l in all_labels if "Baseline (" in l]
	
	padded_labels = list(methods_labels)
	padded_handles = [all_handles[all_labels.index(l)] for l in methods_labels]
	
	import matplotlib.patches as mpatches
	# Pad to multiple of 5 to force baselines to the next row
	while len(padded_labels) % 5 != 0:
		padded_labels.append("")
		padded_handles.append(mpatches.Rectangle((0,0), 1, 1, fill=False, edgecolor='none', visible=False))
		
	for l in baselines_labels:
		padded_labels.append(l)
		padded_handles.append(all_handles[all_labels.index(l)])
		
	fig.legend(padded_handles, padded_labels, loc='upper center', ncol=5, fontsize=13, bbox_to_anchor=(0.5, 0.89))

	plt.tight_layout(rect=[0, 0.02, 1, 0.88])
	ensure_dir(out_file.parent)
	plt.savefig(out_file, dpi=300, bbox_inches="tight")
	plt.close(fig)

def plot_biophysical_parameter_scatters(
	summaries: List[Dict[str, Any]],
	out_file: Path,
	show_n: bool = False,
) -> None:
	"""Detailed scatter plots mapping Real vs Predicted for 5 key biophysical parameters."""
	best_models = _pick_best_models_per_family(summaries)
	if not best_models:
		return

	# Columns: DAP, Plant Count, Sun Elevation, Sun Azimuth, Chlorophyll
	# Rows: Models
	metrics = [
		("dap", "DAP", "Days"),
		("plant_count", "Plant Count", "Scalar"),
		("sun_elevation", "Sun Elevation", "Degrees"),
		("sun_azimuth", "Sun Azimuth", "Degrees"),
		("chlorophyll", "Chlorophyll", "ug/cm2"),
	]
	
	n_rows = len(best_models)
	n_cols = len(metrics)
	
	fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4.5 * n_rows))
	if n_rows == 1: axes = np.expand_dims(axes, axis=0)
	
	fig.suptitle("Real vs Estimated (Methods 1-4 Average) — Biophysical Parameters", 
				 fontsize=22, fontweight="bold", y=0.985)

	# Colors for each model family
	model_colors = _build_family_model_colors(best_models)
	model_colors["FewShot_DINOv2"] = "crimson" # Distinct color for the solution

	# Pre-compute axis bounds per metric for uniform x and y limits
	metric_bounds = {}
	for _, (p_key, _, _) in enumerate(metrics):
		global_vals = []
		for model in best_models:
			summary = next((s for s in summaries if s["model"] == model), None)
			if summary and "raw_biophysical_values" in summary:
				if model in ["FewShot_DINOv2", "FewShot_DINOv3_sat"]:
					target_methods = [model]
				else:
					target_methods = METHOD_ORDER[:4]
				
				for stem, methods_data in summary["raw_biophysical_values"].items():
					for m_name in target_methods:
						m_rec = methods_data.get(m_name, {})
						gen_v = m_rec.get(f"raw_gen_{p_key}")
						gt_v = m_rec.get(f"raw_gt_{p_key}")
						if gen_v is not None: global_vals.append(gen_v)
						if gt_v is not None: global_vals.append(gt_v)
		if global_vals:
			if p_key == "plant_count":
				# Robust scaling: avoid stretching by model hallucinations (outliers)
				low, high = np.percentile(global_vals, [0, 99.5])
				high = max(high, 10.0) # Maintain a reasonable default range
			else:
				low, high = min(global_vals), max(global_vals)
			margin = (high - low) * 0.05 if high > low else 1.0
			metric_bounds[p_key] = (low - margin, high + margin)

	for r_idx, model in enumerate(best_models):
		summary = next((s for s in summaries if s["model"] == model), None)
		if not summary: continue
		
		# raw_vals: {stem: {method: {key: val}}}
		raw_vals = summary.get("raw_biophysical_values", {})
		
		# Define methods to average
		if model in ["FewShot_DINOv2", "FewShot_DINOv3_sat"]:
			target_methods = [model]
		else:
			# Excluding Method 5 which has ground truth in prompt
			target_methods = METHOD_ORDER[:4]
		
		for c_idx, (p_key, p_label, p_unit) in enumerate(metrics):
			ax = axes[r_idx, c_idx]
			
			plot_gt, plot_gen = [], []
			
			for stem, methods_data in raw_vals.items():
				# Collect results from Methods 1-4 for this stem
				available_gens = []
				gt_val = None
				
				for m_name in target_methods:
					if m_name in methods_data:
						m_rec = methods_data[m_name]
						gen_v = m_rec.get(f"raw_gen_{p_key}")
						gt_v = m_rec.get(f"raw_gt_{p_key}")
						
						if gen_v is not None: available_gens.append(gen_v)
						if gt_v is not None: gt_val = gt_v # GT should be identical for all methods
				
				if available_gens and gt_val is not None:
					plot_gt.append(gt_val)
					plot_gen.append(np.mean(available_gens))
			
			if plot_gt and plot_gen:
				# Apply global bounds if available
				if p_key in metric_bounds:
					limit_low, limit_high = metric_bounds[p_key]
					ax.set_xlim(limit_low, limit_high)
					ax.set_ylim(limit_low, limit_high)
				else: # Fallback just in case
					low = min(min(plot_gt), min(plot_gen))
					high = max(max(plot_gt), max(plot_gen))
					margin = (high - low) * 0.05 if high > low else 1.0
					limit_low, limit_high = low - margin, high + margin
					
				# Scatter points
				ax.scatter(plot_gt, plot_gen, alpha=0.4, s=25, 
						   color=model_colors[model], edgecolors="white", linewidth=0.5)
				
				# Ideal 1:1 line
				ax.plot([limit_low, limit_high], [limit_low, limit_high], 
						color="black", linestyle="--", alpha=0.3, linewidth=1)
				
				# Regression Analysis
				from scipy.stats import linregress
				try:
					slope, intercept, r_val, p_val, std_err = linregress(plot_gt, plot_gen)
					pearson_r = r_val
					
					# Regression line
					reg_x = np.array([limit_low, limit_high])
					reg_y = slope * reg_x + intercept
					ax.plot(reg_x, reg_y, color=model_colors[model], linestyle="-", 
							alpha=0.6, linewidth=1.8, label="Linear Reg.")
				except ValueError:
					pearson_r = 0.0

				# Metrics calculation
				y_gt = np.array(plot_gt)
				y_gen = np.array(plot_gen)
				mae = np.mean(np.abs(y_gt - y_gen))
				rmse = np.sqrt(np.mean((y_gt - y_gen)**2))
				
				# Stats box
				stats_text = (f"$r={pearson_r:.2f}$\n"
							  f"MAE={mae:.2f}\n"
							  f"RMSE={rmse:.2f}")
				
				ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, 
						fontsize=9, fontweight="bold", verticalalignment='top',
						bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
				
				title_text = f"{p_label} ({p_unit})"
				if show_n:
					title_text += f" (N={len(plot_gt)})"
				ax.set_title(title_text, fontsize=13, fontweight="bold")
			
				# Labels
				if c_idx == 0:
					display_name = _format_model_name_for_display(model)
					ax.set_ylabel(f"{display_name}\n\nEstimated", fontsize=12, fontweight="bold")
			if r_idx == n_rows - 1:
				ax.set_xlabel("Ground Truth", fontsize=11)
			
			ax.grid(True, linestyle=":", alpha=0.4)

	plt.tight_layout(rect=[0, 0.03, 1, 0.95])
	ensure_dir(out_file.parent)
	plt.savefig(out_file, dpi=300, bbox_inches="tight")
	plt.close(fig)


def plot_biophysical_parameter_scatters_by_method(
	summaries: List[Dict[str, Any]],
	out_file: Path,
	methods_to_plot: Optional[List[str]] = None,
	show_n: bool = False,
) -> None:
	"""Detailed scatter plots mapping Real vs Predicted for 5 key biophysical parameters, colored BY METHOD."""
	best_models = _pick_best_models_per_family(summaries)
	if not best_models:
		return

	metrics = [
		("dap", "DAP", "Days"),
		("plant_count", "Plant Count", "Scalar"),
		("sun_elevation", "Sun Elevation", "Degrees"),
		("sun_azimuth", "Sun Azimuth", "Degrees"),
		("chlorophyll", "Chlorophyll", "ug/cm2"),
	]
	
	n_rows = len(best_models)
	n_cols = len(metrics)
	
	fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4.5 * n_rows))
	if n_rows == 1: axes = np.expand_dims(axes, axis=0)
	
	fig.suptitle("Real vs Estimated Biophysical Parameters — Colored by Method", 
				 fontsize=22, fontweight="bold", y=0.985)

	# Colors for each method
	method_keys = list(METHOD_ORDER) + ["FewShot_DINOv2", "FewShot_DINOv3_sat"]
	if methods_to_plot is not None:
		method_keys = [m for m in method_keys if m in methods_to_plot]

	# Colors for each model family matching the standard plot
	model_colors = _build_family_model_colors(best_models)
	model_colors["FewShot_DINOv2"] = "crimson"
	model_colors["FewShot_DINOv3_sat"] = "indigo"

	# Use markers instead of colors to distinguish methods inside the method plot
	marker_list = ["o", "s", "^", "D", "v", "p", "*"]
	method_markers = {m: marker_list[i % len(marker_list)] for i, m in enumerate(method_keys)}

	# Check which methods actually have data across the whole plot
	active_methods = set()
	for model in best_models:
		s = next((x for x in summaries if x.get("model") == model), None)
		if s and "raw_biophysical_values" in s:
			for methods_data in s["raw_biophysical_values"].values():
				for m_name in method_keys:
					if m_name in methods_data:
						active_methods.add(m_name)
	use_markers = len(active_methods) > 1

	# Pre-compute axis bounds per metric for uniform x and y limits
	metric_bounds = {}
	for _, (p_key, _, _) in enumerate(metrics):
		global_vals = []
		for model in best_models:
			s = next((x for x in summaries if x.get("model") == model), None)
			if s and "raw_biophysical_values" in s:
				for methods_data in s["raw_biophysical_values"].values():
					for m_name in method_keys:
						m_rec = methods_data.get(m_name, {})
						gen_v = m_rec.get(f"raw_gen_{p_key}")
						gt_v = m_rec.get(f"raw_gt_{p_key}")
						if gen_v is not None: global_vals.append(gen_v)
						if gt_v is not None: global_vals.append(gt_v)
		if global_vals:
			if p_key == "plant_count":
				# Robust scaling: avoid stretching by model hallucinations (outliers)
				low, high = np.percentile(global_vals, [0, 99.5])
				high = max(high, 10.0) # Maintain a reasonable default range
			else:
				low, high = min(global_vals), max(global_vals)
			margin = (high - low) * 0.05 if high > low else 1.0
			metric_bounds[p_key] = (low - margin, high + margin)

	for r_idx, model in enumerate(best_models):
		summary = next((s for s in summaries if s["model"] == model), None)
		if not summary: continue
		
		# raw_vals: {stem: {method: {key: val}}}
		raw_vals = summary.get("raw_biophysical_values", {})
		
		for c_idx, (p_key, p_label, p_unit) in enumerate(metrics):
			ax = axes[r_idx, c_idx]
			
			all_gt, all_gen = [], []
			
			for m_idx, m_name in enumerate(method_keys):
				m_gt, m_gen = [], []
				for stem, methods_data in raw_vals.items():
					if m_name in methods_data:
						m_rec = methods_data[m_name]
						gen_v = m_rec.get(f"raw_gen_{p_key}")
						gt_v = m_rec.get(f"raw_gt_{p_key}")
						if gen_v is not None and gt_v is not None:
							m_gt.append(gt_v)
							m_gen.append(gen_v)
				
				if m_gt:
					current_marker = method_markers[m_name] if use_markers else "o"
					ax.scatter(m_gt, m_gen, alpha=0.4, s=25, 
							   color=model_colors[model], marker=current_marker,
							   edgecolors="white", linewidth=0.5,
							   label=METHOD_DISPLAY.get(m_name, m_name).replace("\n", " "))
					all_gt.extend(m_gt)
					all_gen.extend(m_gen)
			
			if all_gt and all_gen:
				# Apply global bounds if available
				if p_key in metric_bounds:
					limit_low, limit_high = metric_bounds[p_key]
					ax.set_xlim(limit_low, limit_high)
					ax.set_ylim(limit_low, limit_high)
				else: # Fallback just in case
					low = min(min(all_gt), min(all_gen))
					high = max(max(all_gt), max(all_gen))
					margin = (high - low) * 0.05 if high > low else 1.0
					limit_low, limit_high = low - margin, high + margin
					
				# Ideal 1:1 line
				ax.plot([limit_low, limit_high], [limit_low, limit_high], 
						color="black", linestyle="--", alpha=0.3, linewidth=1)
				
				# Stats for corner
				from scipy.stats import linregress
				try:
					slope, intercept, r_val, p_val, std_err = linregress(all_gt, all_gen)
					pearson_r = r_val
					
					# Regression line (neutral color)
					reg_x = np.array([limit_low, limit_high])
					reg_y = slope * reg_x + intercept
					ax.plot(reg_x, reg_y, color="dimgray", linestyle="-", alpha=0.7, linewidth=1.5)
				except ValueError:
					pearson_r = 0.0
				
				y_gt, y_gen = np.array(all_gt), np.array(all_gen)
				mae = np.mean(np.abs(y_gt - y_gen))
				rmse = np.sqrt(np.mean((y_gt - y_gen)**2))
				
				stats_text = f"$r={pearson_r:.2f}$\nMAE={mae:.2f}\nRMSE={rmse:.2f}"
				ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, 
						fontsize=9, fontweight="bold", verticalalignment='top',
						bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
				
				title_text = f"{p_label} ({p_unit})"
				if show_n:
					title_text += f" (N={len(all_gt)})"
				ax.set_title(title_text, fontsize=13, fontweight="bold")
			
				# Labels
				if c_idx == 0:
					display_name = _format_model_name_for_display(model)
					ax.set_ylabel(f"{display_name}\n\nEstimated", fontsize=12, fontweight="bold")
			if r_idx == n_rows - 1:
				ax.set_xlabel("Ground Truth", fontsize=11)
			
			ax.grid(True, linestyle=":", alpha=0.4)

	import matplotlib.lines as mlines
	legend_handles = [
		mlines.Line2D([], [], color="gray", marker=(method_markers[m] if use_markers else "o"), linestyle="None", 
					  label=METHOD_DISPLAY.get(m, m).replace("\n", " "), markersize=8)
		for m in method_keys
	]
	fig.legend(handles=legend_handles, loc="lower center", ncol=5, fontsize=11, 
			   frameon=True, bbox_to_anchor=(0.5, 0.015))

	plt.tight_layout(rect=[0, 0.05, 1, 0.95])
	ensure_dir(out_file.parent)
	plt.savefig(out_file, dpi=300, bbox_inches="tight")
	plt.close(fig)


def _extract_dap_from_stem(stem: str) -> Optional[int]:
	match = re.search(r"dap_(\d+)", stem)
	if not match:
		return None
	return int(match.group(1))


def _build_dap_mae_summary(model_dir: Path) -> Dict[int, Dict[str, Dict[str, List[float]]]]:
	"""Build raw metric lists grouped by DAP for a single model directory."""
	gt_map: Dict[str, Dict[str, Any]] = {}
	for gt_file in model_dir.glob("*_ground_truth.json"):
		stem = gt_file.name[: -len("_ground_truth.json")]
		try:
			with gt_file.open("r", encoding="utf-8") as f:
				gt_data = json.load(f)
		except Exception:
			continue
		if isinstance(gt_data, dict):
			gt_map[stem] = gt_data

	if not gt_map:
		return {}

	results = load_results_only_from_model_dir(model_dir, debug=False, debug_limit=10**9)
	raw_records = extract_metrics_per_image(results, gt_map)
	return aggregate_by_dap(raw_records)


def _pick_best_models_per_family(summaries: List[Dict[str, Any]]) -> List[str]:
	"""Pick the largest model from each family found in the summaries."""
	families = defaultdict(list)
	for s in summaries:
		model_name = s.get("model", "")
		family, size = _model_family_and_size(model_name)
		families[family].append((size, model_name))
	
	best_models = []
	for family in ["gemma3", "gemma4", "qwen3-vl", "qwen3.5"]:
		if family in families:
			# Sort by size descending, then name
			sorted_models = sorted(families[family], key=lambda x: (-x[0], x[1]))
			# Include the representative largest model
			best_models.append(sorted_models[0][1])
			
			# Also include all fine-tuned models for comparison
			for _, m_name in sorted_models[1:]:
				if "finetuned" in m_name.lower() and m_name not in best_models:
					best_models.append(m_name)
	
	# Always append DINO family if present in the summaries
	for d_model in ["FewShot_DINOv2", "FewShot_DINOv3_sat"]:
		if any(s.get("model") == d_model for s in summaries):
			best_models.append(d_model)

	return best_models


def _inject_dinov2_methods(summaries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
	"""Inject DINO family metrics into all other models as a new method for direct scatter comparisons."""
	import copy
	foundation_summaries = {
		m: next((s for s in summaries if s.get("model") == m), None)
		for m in ["FewShot_DINOv2", "FewShot_DINOv3_sat"]
	}
	
	new_summaries = []
	for s in summaries:
		if s.get("model") in foundation_summaries:
			new_summaries.append(s) # Keep as separate rows
			continue
		
		new_s = copy.deepcopy(s)
		raw_vals = new_s.setdefault("raw_biophysical_values", {})
		
		for m_name, f_summary in foundation_summaries.items():
			if not f_summary: continue
			f_raw = f_summary.get("raw_biophysical_values", {})
			for stem, methods_data in f_raw.items():
				if m_name in methods_data:
					# Inject the foundation result into the current model's stem data
					stem_data = raw_vals.setdefault(stem, {})
					stem_data[m_name] = methods_data[m_name]
		
		new_summaries.append(new_s)
	
	return new_summaries





def export_figure_packages(
	all_summaries: Dict[str, List[Dict[str, Any]]],
	output_root: Path,
	all_baselines: Optional[Dict[str, Dict[str, float]]] = None,
) -> None:
	"""Export comprehensive figure packages across ALL datasets, restructured for cross-model synthesis."""
	ensure_dir(output_root)
	
	for package_name, desired_models in FIGURE_PACKAGES:
		package_dir = output_root / package_name
		ensure_dir(package_dir)
		desired_norm = {_normalize_model_name(m) for m in desired_models}
		pkg_all_summaries = {
			dk: [s for s in dss if _normalize_model_name(str(s.get("model", ""))) in desired_norm]
			for dk, dss in all_summaries.items()
		}
		
		# 1. Comprehensive Synthetic Performance (Methods vs Models + Family Colorbars)
		syn_pkg_summaries = pkg_all_summaries.get("syn_fewshot_syn_image", [])
		if syn_pkg_summaries:
			# Version 1: Standard (Capped at 2x Random Baseline)
			plot_comparative_performance(
				f"Synthesis: Synthetic (Package {package_name})", syn_pkg_summaries,
				package_dir / "01_synthetic_data_method_comparison.png",
				smape=False, mean_guess_baselines=all_baselines.get("syn_fewshot_syn_image"),
				disable_y_cap=False
			)
			# Version 2: Original Scale
			plot_comparative_performance(
				f"Synthesis: Synthetic (Package {package_name})", syn_pkg_summaries,
				package_dir / "01_synthetic_data_method_comparison_original_scale.png",
				smape=False, mean_guess_baselines=all_baselines.get("syn_fewshot_syn_image"),
				disable_y_cap=True
			)

		# 2. DAP Temporal Performance Trends (Overlaid models)
		if syn_pkg_summaries:
			best_models_syn = [
				m for m in _pick_best_models_per_family(syn_pkg_summaries)
				if "DINO" not in m
			]
			dap_data = {
				s["model"]: s.get("dap_metrics_by_dap", {}) 
				for s in syn_pkg_summaries if s["model"] in best_models_syn
			}
			if dap_data:
				# Version 1: Y-axis capped at 2× Random Baseline
				plot_performance_by_dap(
					f"Synthesis: Temporal Trends (Package {package_name})", None, best_models_syn,
					package_dir / "02_synthetic_data_temporal_trends.png",
					partial=False, per_model_dap=dap_data,
					mean_guess_baselines=all_baselines.get("syn_fewshot_syn_image") if all_baselines else None,
					disable_y_cap=False,
				)
				# Split line plots by model to avoid averaging or clutter
				gemma4_31b = [m for m in best_models_syn if _model_family_and_size(m)[0] == 'gemma4' and _model_family_and_size(m)[1] == 31]
				qwen35_27b = [m for m in best_models_syn if _model_family_and_size(m)[0] == 'qwen3.5' and _model_family_and_size(m)[1] == 27]

				if gemma4_31b:
					plot_performance_by_dap_lines(
						f"Synthesis: Temporal Trends — Gemma4 31B", None, gemma4_31b,
						package_dir / "02_synthetic_data_temporal_trends_lines_gemma4_31b_original_scale.png",
						partial=False, per_model_dap=dap_data,
						mean_guess_baselines=all_baselines.get("syn_fewshot_syn_image") if all_baselines else None,
						disable_y_cap=True,
					)
				if qwen35_27b:
					plot_performance_by_dap_lines(
						f"Synthesis: Temporal Trends — Qwen3.5 27B", None, qwen35_27b,
						package_dir / "02_synthetic_data_temporal_trends_lines_qwen3.5_27b_original_scale.png",
						partial=False, per_model_dap=dap_data,
						mean_guess_baselines=all_baselines.get("syn_fewshot_syn_image") if all_baselines else None,
						disable_y_cap=True,
					)
				
				# Version 2: All-models original scale → supplement
				plot_performance_by_dap(
					f"Synthesis: Temporal Trends (Package {package_name})", None, best_models_syn,
					package_dir / "02_synthetic_data_temporal_trends_original_scale_supplement.png",
					partial=False, per_model_dap=dap_data,
					mean_guess_baselines=all_baselines.get("syn_fewshot_syn_image") if all_baselines else None,
					disable_y_cap=True,
				)
				# Version 3: Gemma4 31B only — clean pattern view (primary original scale)
				gemma4_31b = [
					m for m in best_models_syn
					if _model_family_and_size(m)[0] == 'gemma4' and _model_family_and_size(m)[1] == 31
				]
				if gemma4_31b:
					plot_performance_by_dap(
						f"Synthesis: Temporal Trends — Gemma4 31B (Package {package_name})",
						None, gemma4_31b,
						package_dir / "02_synthetic_data_temporal_trends_original_scale.png",
						partial=False, per_model_dap=dap_data,
						mean_guess_baselines=all_baselines.get("syn_fewshot_syn_image") if all_baselines else None,
						disable_y_cap=True,
					)

		# 2. DAP Temporal Performance Trends (Overlaid models)
		real_pkg_summaries = pkg_all_summaries.get("real_fewshot_real_image", [])
		if real_pkg_summaries:
			best_models_syn = [
				m for m in _pick_best_models_per_family(real_pkg_summaries)
				if "DINO" not in m
			]
			dap_data = {
				s["model"]: s.get("dap_metrics_by_dap", {}) 
				for s in real_pkg_summaries if s["model"] in best_models_syn
			}
			if dap_data:
				plot_performance_by_dap(
					f"Synthesis: Temporal Trends (Package {package_name})", None, best_models_syn,
					package_dir / "02_real_data_temporal_trends.png",
					partial=False, per_model_dap=dap_data,
					mean_guess_baselines=all_baselines.get("real_fewshot_real_image") if all_baselines else None
				)

		# 3. Scatter plot for synthetic data
		plot_biophysical_parameter_scatters(pkg_all_summaries.get("syn_fewshot_syn_image", []), package_dir / "03_synthetic_data_biophysical_scatters.png", show_n=True)
		
		plot_biophysical_parameter_scatters_by_method(pkg_all_summaries.get("syn_fewshot_syn_image", []), 
							package_dir / "03_synthetic_data_biophysical_scatters_by_method.png",
							methods_to_plot=["Method4_+FewshotImages", "FewShot_DINOv2", "FewShot_DINOv3_sat"],
							show_n=True)
	
		# 4. Real Data Performance Synthesis
		real_pkg_summaries = (
			pkg_all_summaries.get("real_fewshot_real_image", []) +
			pkg_all_summaries.get("real_fewshot_real_image_ablation", []) +
			pkg_all_summaries.get("syn_fewshot_real_image", [])
		)
		if real_pkg_summaries:
			# Version 1: Y-axis capped at 2x Random Baseline
			plot_fewshot_comparison(pkg_all_summaries,
				out_file=package_dir / "04_real_data_fewshot_comparison.png",
				mean_guess_baselines=all_baselines.get("real_fewshot_real_image") if all_baselines else None,
				disable_y_cap=False
			)
			# Version 2: Original Scale
			plot_fewshot_comparison(pkg_all_summaries,
				out_file=package_dir / "04_real_data_fewshot_comparison_original_scale.png",
				mean_guess_baselines=all_baselines.get("real_fewshot_real_image") if all_baselines else None,
				disable_y_cap=True
			)

		# 5. Scatter plots for real data (Averaged and By-Method)
		# Case A: Real Few-Shot -> Real Evaluation
		real_pkg_summaries_scatter = pkg_all_summaries.get("real_fewshot_real_image", [])
		if real_pkg_summaries_scatter:
			out_p1 = package_dir / "05_real_fs_biophysical_scatters.png"
			out_p2 = package_dir / "05_real_fs_biophysical_scatters_by_method.png"
			logging.info(f"Generating Real FS Scatters for package {package_name} to {out_p2} (Models: {len(real_pkg_summaries_scatter)})")
			plot_biophysical_parameter_scatters(real_pkg_summaries_scatter, out_p1, show_n=True)
			plot_biophysical_parameter_scatters_by_method(
										real_pkg_summaries_scatter, out_p2,
										methods_to_plot=["Method4_+FewshotImages", "FewShot_DINOv2", "FewShot_DINOv3_sat"],
										show_n=True)

		# Case B: Synthetic Few-Shot -> Real Evaluation (Cross-Domain)
		syn_pkg_summaries_scatter = pkg_all_summaries.get("syn_fewshot_real_image", [])
		if syn_pkg_summaries_scatter:
			out_p3 = package_dir / "05_syn_fs_biophysical_scatters.png"
			out_p4 = package_dir / "05_syn_fs_biophysical_scatters_by_method.png"
			logging.info(f"Generating Syn FS Scatters for package {package_name} to {out_p4} (Models: {len(syn_pkg_summaries_scatter)})")
			plot_biophysical_parameter_scatters(syn_pkg_summaries_scatter, out_p3, show_n=True)
			plot_biophysical_parameter_scatters_by_method(
										syn_pkg_summaries_scatter, out_p4,
										methods_to_plot=["Method4_+FewshotImages", "FewShot_DINOv2", "FewShot_DINOv3_sat"],
										show_n=True)



def _pick_representative_models(package_models: Sequence[str]) -> List[str]:
	"""Pick concise representative models per package: largest Gemma, largest Qwen, and largest finetuned."""
	def _size(model_name: str) -> int:
		m = re.search(r"(\d+)b", model_name.lower())
		return int(m.group(1)) if m else -1

	gemma = sorted([m for m in package_models if "gemma" in m.lower()], key=_size, reverse=True)
	qwen_non_ft = sorted([m for m in package_models if "qwen" in m.lower() and "finetuned" not in m.lower()], key=_size, reverse=True)
	qwen_ft = sorted([m for m in package_models if "qwen" in m.lower() and "finetuned" in m.lower()], key=_size, reverse=True)

	selected: List[str] = []
	if gemma:
		selected.append(gemma[0])
	if qwen_non_ft:
		selected.append(qwen_non_ft[0])
	if qwen_ft:
		selected.append(qwen_ft[0])

	# Fallback: keep deterministic first few if pattern-matching found nothing.
	if not selected:
		selected = list(package_models[:3])
	return selected


def _dataset_name_from_summaries(dataset_key: str, summaries: Sequence[Dict[str, Any]]) -> str:
	for s in summaries:
		model_dir = s.get("model_dir")
		if isinstance(model_dir, str):
			p = Path(model_dir)
			if p.parent.name:
				return p.parent.name
	return dataset_key


def _group_results(model_dir: Path, golden_stems: Optional[set] = None) -> Tuple[Counter, Counter, Dict[str, Dict[str, set]], int]:
	ext_counts: Counter = Counter()
	image_count = 0
	grouped: Dict[str, Dict[str, set]] = defaultdict(lambda: defaultdict(set))
	ground_truth_count = 0

	for f in sorted(model_dir.iterdir()):
		if not f.is_file():
			continue

		suffix = f.suffix.lower()
		
		# Skip files corresponding to golden stems
		is_golden = False
		if golden_stems:
			if f.name.endswith("_ground_truth.json"):
				is_golden = f.name[:-18] in golden_stems
			else:
				m = RESULT_FILE_RE.match(f.name)
				if m and m.group("stem") in golden_stems:
					is_golden = True
				elif suffix in IMAGE_EXTS and f.stem in golden_stems:
					is_golden = True
		if is_golden:
			continue

		if suffix in IMAGE_EXTS:
			image_count += 1
			ext_counts[suffix] += 1
			continue
		if suffix not in RESULT_EXTS:
			ext_counts[suffix] += 1
			continue

		ext_counts[suffix] += 1
		if f.name.endswith("_ground_truth.json"):
			ground_truth_count += 1
			continue
		if "batch_summary" in f.name:
			continue

		m = RESULT_FILE_RE.match(f.name)
		if not m:
			continue
		stem = m.group("stem")
		method = m.group("method")
		grouped[stem][method].add(suffix.lstrip("."))

	return ext_counts, Counter({"images": image_count}), grouped, ground_truth_count


def slice_grouped_for_debug(
	grouped: Dict[str, Dict[str, set]],
	debug: bool,
	debug_limit: int,
) -> Dict[str, Dict[str, set]]:
	if not debug:
		return grouped
	selected_stems = sorted(grouped.keys())[:debug_limit]
	return {stem: grouped[stem] for stem in selected_stems}


def summarize_grouped(grouped: Dict[str, Dict[str, set]]) -> Dict[str, Any]:
	methods: Counter = Counter()
	missing_json_for_md = 0
	missing_md_for_json = 0
	complete_pairs = 0

	for stem_methods in grouped.values():
		for method, exts in stem_methods.items():
			methods[method] += 1
			has_json = "json" in exts
			has_md = "md" in exts
			if has_json and has_md:
				complete_pairs += 1
			elif has_md and not has_json:
				missing_json_for_md += 1
			elif has_json and not has_md:
				missing_md_for_json += 1

	return {
		"n_image_stems": len(grouped),
		"n_methods": len(methods),
		"method_coverage": dict(sorted(methods.items())),
		"complete_pairs": complete_pairs,
		"missing_json_for_md": missing_json_for_md,
		"missing_md_for_json": missing_md_for_json,
	}


def ensure_dir(path: Path) -> None:
	path.mkdir(parents=True, exist_ok=True)


def cache_file_for(
	cache_root: Path,
	dataset_key: str,
	model_name: str,
	debug: bool,
	debug_limit: int,
) -> Path:
	safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)
	suffix = f"_debug_{debug_limit}" if debug else "_full"
	return cache_root / dataset_key / safe_model / f"metrics{suffix}.pkl"


# Cache is intentionally metrics-only: no per-image generated/GT JSON payloads.
_CACHE_ALLOWED_KEYS = {
	"dataset", "model", "model_dir", "debug", "debug_limit",
	"extension_counts", "image_counts", "ground_truth_files",
	"json_integrity_metrics", "ngram_metrics",
	"environmental_metrics", "geometrical_metrics",
	"biophysical_metrics", "dap_metrics_by_dap",
	"n_loaded_results", "n_image_stems", "complete_pairs",
	"raw_biophysical_values",
}


def _calculate_95ci(data: Union[List[float], np.ndarray]) -> float:
	"""Calculate 95% confidence interval half-width."""
	if not isinstance(data, (list, np.ndarray)) or len(data) < 2:
		return 0.0
	arr = np.array(data)
	arr = arr[np.isfinite(arr)]
	if len(arr) < 2:
		return 0.0
	# 1.96 * standard error
	return float(1.96 * (np.std(arr, ddof=1) / np.sqrt(len(arr))))


def _cache_payload_has_raw_results(data: Any) -> bool:
	"""Best-effort guard against accidentally caching per-image JSON/result blobs."""
	if isinstance(data, EvaluationResult):
		return True
	if isinstance(data, (list, tuple)):
		for item in data:
			if _cache_payload_has_raw_results(item):
				return True
		return False
	if isinstance(data, dict):
		# Common raw-result markers that should never appear in metric cache.
		for forbidden_key in {
			"results",
			"eval_results",
			"generated",
			"ground_truth",
			"raw_response",
			"image_path",
			"image_stem",
			"method_name",
		}:
			if forbidden_key in data:
				return True
		for value in data.values():
			if _cache_payload_has_raw_results(value):
				return True
	return False


def _build_metrics_cache_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
	"""Keep cache strictly metrics-oriented and metadata-light."""
	cache_payload = {k: payload[k] for k in _CACHE_ALLOWED_KEYS if k in payload}
	if _cache_payload_has_raw_results(cache_payload):
		raise ValueError("Refusing to write cache: payload contains raw result/json content")
	return cache_payload


def load_or_compute_summary(
	dataset_key: str,
	model_dir: Path,
	config: Config,
	cache_root: Path,
	gt_map: Dict[str, Dict[str, Any]],
	golden_stems: Optional[set] = None,
) -> Dict[str, Any]:
	cache_path = cache_file_for(cache_root, dataset_key, model_dir.name, config.debug, config.debug_limit)

	if config.cache_mode == "auto" and cache_path.exists():
		try:
			with cache_path.open("rb") as f:
				cached = pickle.load(f)
				if isinstance(cached, dict) and not _cache_payload_has_raw_results(cached):
					# If few-shot golden stems were recently added, the cache might still contain them.
					# We check if any golden stem exists in the cached raw values.
					stale = False
					if golden_stems and "raw_biophysical_values" in cached:
						stems_in_cache = set(cached["raw_biophysical_values"].keys())
						if any(gs in stems_in_cache for gs in golden_stems):
							stale = True
					
					if not stale:
						cached = {k: v for k, v in cached.items() if k in _CACHE_ALLOWED_KEYS}
						cached["_cache_status"], cached["_cache_path"] = "loaded", str(cache_path)
						return cached
					else:
						logging.info(f"[cache] Invalidation: Cache for {model_dir.name} contains golden stems. Recomputing...")
		except Exception as exc:
			warnings.warn(f"[cache] Ignoring unreadable cache {cache_path}: {exc}")

	ext_counts, image_counter, grouped, ground_truth_count = _group_results(model_dir, golden_stems)
	summary = summarize_grouped(slice_grouped_for_debug(grouped, config.debug, config.debug_limit))

	results = load_results_only_from_model_dir(model_dir, config.debug, config.debug_limit, golden_stems)
	raw_records = extract_metrics_per_image(results, gt_map)

	payload: Dict[str, Any] = {
		"dataset": dataset_key, "model": model_dir.name, "model_dir": str(model_dir), "debug": config.debug, "debug_limit": config.debug_limit,
		"extension_counts": dict(ext_counts), "image_counts": dict(image_counter), "ground_truth_files": ground_truth_count,
		"json_integrity_metrics": aggregate_integrity(raw_records), "ngram_metrics": aggregate_nlp(raw_records),
		"environmental_metrics": aggregate_environmental(raw_records), "geometrical_metrics": aggregate_geometrical(raw_records),
		"biophysical_metrics": aggregate_biophysical(raw_records), "dap_metrics_by_dap": aggregate_by_dap(raw_records),
		"raw_biophysical_values": aggregate_raw_biophysical(raw_records),
		"n_loaded_results": len(results), **summary,
	}

	if config.cache_mode in {"auto", "refresh"}:
		ensure_dir(cache_path.parent)
		cache_payload = _build_metrics_cache_payload(payload)
		with cache_path.open("wb") as f:
			pickle.dump(cache_payload, f)
		payload["_cache_status"] = "saved"
		payload["_cache_path"] = str(cache_path)
	else:
		payload["_cache_status"] = "off"
		payload["_cache_path"] = ""

	return payload


def write_json(path: Path, data: Dict[str, Any]) -> None:
	ensure_dir(path.parent)
	with path.open("w", encoding="utf-8") as f:
		json.dump(data, f, indent=2, sort_keys=True)






def export_comparison_table(all_summaries: Dict[str, List[Dict[str, Any]]], output_dir: Path):
	"""Generates a comparison table between DINOv2 FewShot and other models."""
	rows = []
	for ds_key, summaries in all_summaries.items():
		for s in summaries:
			model_name = s["model"]
			mn_lower = model_name.lower()
			
			# User requested only gemma4_31b, qwen3.5_27b and their finetuned models
			is_gemma4 = "gemma4_31b" in mn_lower or "gemma_4" in mn_lower
			is_qwen35 = ("qwen3.5_27b" in mn_lower) or ("qwen3.5" in mn_lower and "27b" in mn_lower)
			is_dinov3 = "fewshot_dinov3_sat" in mn_lower
			if not (is_gemma4 or is_qwen35 or is_dinov3):
				continue

			methods = list(s.get("json_integrity_metrics", {}).keys())
			if not methods and "fewshot_dino" in mn_lower:
				methods = [s["model"]]

			for method in methods:
				row = {"Dataset": ds_key, "Model": model_name, "Method": method}
				raw_vals = s.get("raw_biophysical_values", {})
				for p_key, label_prefix in [
					("dap", "DAP"),
					("plant_count", "Plant Count"),
					("sun_elevation", "Sun Elevation"),
					("sun_azimuth", "Sun Azimuth"),
					("chlorophyll", "Chlorophyll")
				]:
					gts, gens = [], []
					for stem, m_data in raw_vals.items():
						if method in m_data:
							rec = m_data[method]
							gt_v = rec.get(f"raw_gt_{p_key}")
							gen_v = rec.get(f"raw_gen_{p_key}")
							if gt_v is not None and gen_v is not None:
								gts.append(gt_v)
								gens.append(gen_v)
					if gts and gens:
						y_gt, y_gen = np.array(gts), np.array(gens)
						mae = np.mean(np.abs(y_gt - y_gen))
						smape = float(np.mean(200.0 * np.abs(y_gt - y_gen) / (np.abs(y_gt) + np.abs(y_gen) + 1e-12)))
						from scipy.stats import linregress
						try:
							_, _, r_val, _, _ = linregress(y_gt, y_gen)
							pearson_r = r_val
						except ValueError:
							pearson_r = 0.0
						
						row[f"{label_prefix} r"] = f"{pearson_r:.4f}"
						row[f"{label_prefix} MAE"] = f"{mae:.4f}"
						row[f"{label_prefix} sMAPE"] = f"{smape:.2f}%"
					else:
						row[f"{label_prefix} r"] = "N/A"
						row[f"{label_prefix} MAE"] = "N/A"
						row[f"{label_prefix} sMAPE"] = "N/A"
						
				rows.append(row)
	
	if not rows:
		return

	# Write to CSV
	import csv
	csv_path = output_dir / "fewshot_comparison_table.csv"
	with open(csv_path, 'w', newline='') as f:
		writer = csv.DictWriter(f, fieldnames=rows[0].keys())
		writer.writeheader()
		writer.writerows(rows)
	
	# Generate Markdown Table for display
	md_path = output_dir / "fewshot_comparison_table.md"
	with open(md_path, 'w') as f:
		f.write("# Few-Shot Linear Model Comparison\n\n")
		# Headers
		headers = rows[0].keys()
		f.write("| " + " | ".join(headers) + " |\n")
		f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
		for row in rows:
			f.write("| " + " | ".join(str(row[h]) for h in headers) + " |\n")
	
	logging.info(f"Comparison table exported to {csv_path} and {md_path}")


def export_curated_fewshot_summary(all_summaries: Dict[str, List[Dict[str, Any]]], output_dir: Path):
	"""Generates a nested HTML table for curated comparison of models and modalities."""
	target_models = ["gemma4_31b", "qwen3.5_27b", "fewshot_dinov3_sat"]
	target_method = "Method4_+FewshotImages"
	params = [
		("dap", "DAP"),
		("plant_count", "Plant Count"),
		("sun_elevation", "Sun Elevation"),
		("sun_azimuth", "Sun Azimuth"),
		("chlorophyll", "Chlorophyll")
	]
	metrics = ["r", "MAE", "sMAPE"]
	modalities = {
		"syn_fewshot_real_image": "Syn FS (M4)",
		"real_fewshot_real_image": "Real FS (M4)"
	}
	
	# Structure: data[param][metric][model][modality]
	data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
	
	for ds_key, pkg_summaries in all_summaries.items():
		if ds_key not in modalities: continue
		mod_label = modalities[ds_key]
		
		for s in pkg_summaries:
			model_id = s["model"].lower()
			if model_id not in target_models: continue
			
			raw_map = s.get("raw_biophysical_values", {})
			is_dino = "dinov2" in model_id or "dinov3" in model_id
			
			# Define which methods to pull for this model/modality pair
			pull_configs = []
			if is_dino:
				m_key = "FewShot_DINOv3_sat" if "dinov3" in model_id else "FewShot_DINOv2"
				pull_configs.append((m_key, mod_label))
			else:
				# For LLMs: pull target method (Method 4)
				pull_configs.append((target_method, mod_label))
				# Also pull Method 2 as 'Zero-shot (M2)' if we are in the Real dataset
				if ds_key == "real_fewshot_real_image":
					pull_configs.append(("Method2_+Schema", "Zero-shot (M2)"))

			for m_key_pull, col_label in pull_configs:
				for p_key, p_label in params:
					gts, gens = [], []
					for stem, m_data in raw_map.items():
						if m_key_pull in m_data:
							rec = m_data[m_key_pull]
							gt_v, gen_v = rec.get(f"raw_gt_{p_key}"), rec.get(f"raw_gen_{p_key}")
							if gt_v is not None and gen_v is not None:
								# Ensure scalars for correlation calculation (DINO metrics can be lists)
								gt_s = np.mean(gt_v) if isinstance(gt_v, (list, np.ndarray)) else gt_v
								gen_s = np.mean(gen_v) if isinstance(gen_v, (list, np.ndarray)) else gen_v
								gts.append(gt_s); gens.append(gen_s)
					
					if gts:
						y_gt, y_gen = np.array(gts), np.array(gens)
						from scipy.stats import linregress
						try: pearson_r = linregress(y_gt, y_gen)[2]
						except: pearson_r = 0.0
						mae = np.mean(np.abs(y_gt - y_gen))
						smape = float(np.mean(200.0 * np.abs(y_gt - y_gen) / (np.abs(y_gt) + np.abs(y_gen) + 1e-12)))
						
						data[p_label]["r"][model_id][col_label] = pearson_r
						data[p_label]["MAE"][model_id][col_label] = mae
						data[p_label]["sMAPE"][model_id][col_label] = smape

	if not data: return

	# HTML Table Construction with proper colspan/rowspan headers
	html = [
		"# Curated Few-Shot Performance Matrix\n",
		"This table compares models using a nested layout (Method 4 for LLMs, Baselines for DINO family).\n",
		"<table>",
		"  <tr>",
		"	<th rowspan='2'>Parameter</th>",
		"	<th rowspan='2'>Metric</th>",
		"	<th colspan='3'><em>Gemma 4 31B</em></th>",
		"	<th colspan='3'><em>Qwen3.5 27B</em></th>",
		"	<th colspan='2'><em>DINOv3 (Satellite)</em></th>",
		"  </tr>",
		"  <tr>",
		"	<th>Zero-shot (M2)</th>",
		"	<th>Syn FS (M4)</th>",
		"	<th>Real FS (M4)</th>",
		"	<th>Zero-shot (M2)</th>",
		"	<th>Syn FS (M4)</th>",
		"	<th>Real FS (M4)</th>",
		"	<th>Syn FS (M4)</th>",
		"	<th>Real FS (M4)</th>",
		"  </tr>"
	]

	model_order = ["gemma4_31b", "qwen3.5_27b", "fewshot_dinov3_sat"]
	mod_order = ["Syn FS", "Real FS"]

	for p_key, p_label in params:
		for i, met in enumerate(metrics):
			row_html = "  <tr>"
			# Use rowspan='3' on first metric row to group parameter rows
			if i == 0:
				row_html += f"	<td rowspan='3'><em>{p_label}</em></td>"
			row_html += f"	<td>{met}</td>"
			
			for model_id in model_order:
				# Use custom mod order per model
				current_mod_order = ["Zero-shot (M2)", "Syn FS (M4)", "Real FS (M4)"] if "dino" not in model_id else ["Syn FS (M4)", "Real FS (M4)"]
				for mod_label in current_mod_order:
					val = data[p_label][met].get(model_id, {}).get(mod_label, "N/A")
					if val == "N/A":
						row_html += "	<td>N/A</td>"
					else:
						if met == "r":
							val_display = f"{val:.2f}"
						elif met == "sMAPE":
							val_display = f"{val:.1f}%"
						else:
							val_display = f"{val:.1f}"
						row_html += f"	<td>{val_display}</td>"
			
			row_html += "  </tr>"
			html.append(row_html)

	# Calculate plain averages across all 5 parameters per model/modality
	avg_r       = defaultdict(dict)
	avg_mae     = defaultdict(dict)
	avg_smape   = defaultdict(dict)

	for model_id in model_order:
		current_mod_order = ["Zero-shot (M2)", "Syn FS (M4)", "Real FS (M4)"] if "dino" not in model_id else ["Syn FS (M4)", "Real FS (M4)"]
		for mod_label in current_mod_order:
			r_list, mae_list, smape_list = [], [], []
			for _, p_label in params:
				r_val    = data[p_label]["r"][model_id].get(mod_label)
				mae_val  = data[p_label]["MAE"][model_id].get(mod_label)
				smape_val = data[p_label]["sMAPE"][model_id].get(mod_label)
				if r_val    is not None: r_list.append(r_val)
				if mae_val  is not None: mae_list.append(mae_val)
				if smape_val is not None: smape_list.append(smape_val)

			if r_list:    avg_r[model_id][mod_label]     = np.mean(r_list)
			if mae_list:  avg_mae[model_id][mod_label]   = np.mean(mae_list)
			if smape_list: avg_smape[model_id][mod_label] = np.mean(smape_list)

	# --- Footer rows: Average (r and sMAPE only — Avg. MAE is omitted since
	#     parameters have different units and averaging MAE across them is not meaningful) ---
	for i, (met, avg_dict, fmt) in enumerate([
		("r",     avg_r,     lambda v: f"{v:.2f}"),
		("sMAPE", avg_smape, lambda v: f"{v:.1f}%"),
	]):
		footer = "  <tr>"
		if i == 0:
			footer += "	<td rowspan='2'><em>Average</em></td>"
		footer += f"	<td>{met}</td>"
		for model_id in model_order:
			current_mod_order = ["Zero-shot (M2)", "Syn FS (M4)", "Real FS (M4)"] if "dino" not in model_id else ["Syn FS (M4)", "Real FS (M4)"]
			for mod_label in current_mod_order:
				if mod_label in avg_dict[model_id]:
					footer += f"	<td>{fmt(avg_dict[model_id][mod_label])}</td>"
				else:
					footer += "	<td>–</td>"
		footer += "  </tr>"
		html.append(footer)

	html.append("</table>")
	
	md_path = output_dir / "fewshot_curated_summary.md"
	with open(md_path, 'w') as f:
		f.write("\n".join(html))
	logging.info(f"Nested curated summary exported to {md_path}")


def export_synthetic_finetune_comparison_table(all_summaries: Dict[str, List[Dict[str, Any]]], output_dir: Path):
	"""
	Generates a markdown table comparing fine-tuned vs original models using Method 4.
	Includes directional arrows (↑/↓) for metric changes.
	"""
	pairs = {
		"Gemma4 31B": {
			"ft": "gemma4_31b_finetuned_syn_3epochs",
			"orig": "gemma4_31b"
		},
		"Qwen3.5 27B": {
			"ft": "qwen3.5_27b_finetuned_syn_updated",
			"orig": "qwen3.5_27b"
		}
	}
	
	datasets_map = {
		"syn_fewshot_syn_image": "Synthetic",
		"real_fewshot_real_image": "Real"
	}
	
	params = [
		("dap", "DAP"),
		("plant_count", "Plant Count"),
		("sun_elevation", "Sun Elevation"),
		("sun_azimuth", "Sun Azimuth"),
		("chlorophyll", "Chlorophyll")
	]
	
	metrics = ["r", "MAE", "sMAPE"]
	target_method = "Method4_+FewshotImages"
	
	# Structure: data[param_label][metric_name][model_label][dataset_label] = (ft_val, orig_val)
	data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
	
	for ds_key, ds_label in datasets_map.items():
		summaries = all_summaries.get(ds_key, [])
		for model_label, pair in pairs.items():
			ft_name = pair["ft"]
			orig_name = pair["orig"]
			
			ft_summary = next((s for s in summaries if s["model"].lower() == ft_name.lower()), None)
			orig_summary = next((s for s in summaries if s["model"].lower() == orig_name.lower()), None)
			
			if not ft_summary or not orig_summary:
				continue
				
			for p_key, p_label in params:
				def get_stats(summary):
					stats_res = {}
					
					# Standard metrics (r, MAE, sMAPE)
					m_data_by_stem = summary.get("raw_biophysical_values", {})
					gts, gens = [], []
					for stem, methods in m_data_by_stem.items():
						if target_method in methods:
							rec = methods[target_method]
							gt_v, gen_v = rec.get(f"raw_gt_{p_key}"), rec.get(f"raw_gen_{p_key}")
							if gt_v is not None and gen_v is not None:
								gts.append(gt_v); gens.append(gen_v)
					
					if gts:
						from scipy.stats import linregress
						y_gt, y_gen = np.array(gts), np.array(gens)
						try: 
							slope, intercept, r_val, p_val, std_err = linregress(y_gt, y_gen)
							r = r_val
						except: r = 0.0
						smape = float(np.mean(200.0 * np.abs(y_gt - y_gen) / (np.abs(y_gt) + np.abs(y_gen) + 1e-12)))
						stats_res["r"] = r
						stats_res["MAE"] = np.mean(np.abs(y_gt - y_gen))
						stats_res["sMAPE"] = smape
					return stats_res

				ft_stats = get_stats(ft_summary)
				orig_stats = get_stats(orig_summary)
				
				if ft_stats and orig_stats:
					for m in metrics:
						if m in ft_stats and m in orig_stats:
							data[p_label][m][model_label][ds_label] = (ft_stats[m], orig_stats[m])

	if not data:
		logging.warning("No data found for synthetic finetune comparison table.")
		return

	# Track improvements for summary row
	# Structure: improvements_count[model_label][ds_label] = {improved: X, total: Y}
	improvements_count = defaultdict(lambda: defaultdict(lambda: {'improved': 0, 'total': 0}))
	
	# Generate HTML Table with nested headers - showing DELTA values
	lines = [
		f"# Table 1: Effect of Synthetic Fine-Tuning\n",
		f"Fine-tuned values shown with baseline scores in parentheses.\n",
		"<table>",
		"  <tr>",
		"	<th rowspan='2'>Parameter</th>",
		"	<th rowspan='2'>Metric</th>",
		"	<th colspan='2'><em>Gemma 4 31B</em></th>",
		"	<th colspan='2'><em>Qwen3.5 27B</em></th>",
		"  </tr>",
		"  <tr>",
		"	<th>SynFT→SynDS</th><th>SynFT→RealDS</th>",
		"	<th>SynFT→SynDS</th><th>SynFT→RealDS</th>",
		"  </tr>"
	]
	
	# Order params as requested in params list
	for p_key, p_label in params:
		if p_label not in data: continue
		metrics_data = data[p_label]
		for i, met in enumerate(metrics):
			row_html = "  <tr>"
			if i == 0:
				row_html += f"	<td rowspan='3'><em>{p_label}</em></td>"
			row_html += f"	<td>{met}</td>"
			
			for model_label in pairs.keys():
				for ds_label in datasets_map.values():
					vals = metrics_data[met].get(model_label, {}).get(ds_label)
					if vals:
						ft_v, orig_v = vals
						
						# Calculate delta (positive = improvement)
						if met == "r":
							delta = ft_v - orig_v  # For r: higher is better
							is_improved = delta > 0
						else:
							delta = orig_v - ft_v  # For MAE/sMAPE: lower is better, so orig - ft
							is_improved = delta > 0
						
						# Track improvements
						improvements_count[model_label][ds_label]['total'] += 1
						if is_improved:
							improvements_count[model_label][ds_label]['improved'] += 1
						
						# Format: ft_value (orig_value)
						if met == "r":
							ft_str = f"{ft_v:.2f}"
							orig_str = f"{orig_v:.2f}"
						elif met == "sMAPE":
							ft_str = f"{ft_v:.1f}%"
							orig_str = f"{orig_v:.1f}%"
						else:  # MAE
							ft_str = f"{ft_v:.1f}"
							orig_str = f"{orig_v:.1f}"
						
						row_html += f"	<td>{ft_str} ({orig_str})</td>"
					else:
						row_html += "	<td>N/A</td>"
			row_html += "  </tr>"
			lines.append(row_html)

	# Calculate Average values across all parameters
	avg_raw = defaultdict(lambda: defaultdict(dict))  # [model_label][ds_label][metric] = (avg_ft, avg_orig)
	
	for model_label in pairs.keys():
		for ds_label in datasets_map.values():
			r_ft, r_orig = [], []
			smape_ft, smape_orig = [], []
			for p_key, p_label in params:
				if p_label in data:
					vals = data[p_label].get("r", {}).get(model_label, {}).get(ds_label)
					if vals:
						r_ft.append(vals[0]); r_orig.append(vals[1])
					vals = data[p_label].get("sMAPE", {}).get(model_label, {}).get(ds_label)
					if vals:
						smape_ft.append(vals[0]); smape_orig.append(vals[1])
			
			if r_ft:
				avg_raw[model_label][ds_label]["r"] = (np.mean(r_ft), np.mean(r_orig))
			if smape_ft:
				avg_raw[model_label][ds_label]["sMAPE"] = (np.mean(smape_ft), np.mean(smape_orig))

	# Add Average rows (omitting MAE since averaging across different units is not meaningful)
	avg_metrics = ["r", "sMAPE"]
	for i, met in enumerate(avg_metrics):
		row_html = "  <tr>"
		if i == 0:
			row_html += f"	<td rowspan='2'><em>Average</em></td>"
		row_html += f"	<td>{met}</td>"
		
		for model_label in pairs.keys():
			for ds_label in datasets_map.values():
				vals = avg_raw[model_label][ds_label].get(met)
				if vals:
					ft_avg, orig_avg = vals
					if met == "r":
						row_html += f"	<td>{ft_avg:.2f} ({orig_avg:.2f})</td>"
					elif met == "sMAPE":
						row_html += f"	<td>{ft_avg:.1f}% ({orig_avg:.1f}%)</td>"
				else:
					row_html += "	<td>N/A</td>"
		row_html += "  </tr>"
		lines.append(row_html)


	# Add "Improvements / Total" row
	row_improve = "  <tr style='border-top: 2px solid #000;'>\t<td colspan='2'><b>Improvements / Total</b></td>"
	for model_label in pairs.keys():
		for ds_label in datasets_map.values():
			improved = improvements_count[model_label][ds_label]['improved']
			total = improvements_count[model_label][ds_label]['total']
			if total > 0:
				pct = (improved / total) * 100
				# Highlight in bold if >50% improvements, otherwise normal
				if improved >= total / 2:
					row_improve += f"\t<td><b>{improved}/{total} ({pct:.0f}%)</b></td>"
				else:
					row_improve += f"\t<td>{improved}/{total} ({pct:.0f}%)</td>"
			else:
				row_improve += "\t<td>–</td>"
	row_improve += "  </tr>"
	lines.append(row_improve)
	
	lines.append("</table>")

	out_path = output_dir / "synthetic_finetune_effect_table.md"
	with open(out_path, 'w') as f:
		f.write("\n".join(lines))
	logging.info(f"Synthetic fine-tuning effect table exported to {out_path}")


def export_package_outputs(dataset_key: str, summaries: List[Dict[str, Any]], output_root: Path) -> None:
	package_dir = output_root / dataset_key
	ensure_dir(package_dir)
	write_json(package_dir / "summary.json", {"dataset": dataset_key, "models": summaries})

	for summary in summaries:
		model_dir = package_dir / summary["model"]
		ensure_dir(model_dir)
		write_json(model_dir / "metrics.json", summary)


def run(config: Config) -> int:
	import os
	logging.info(f"HF_TOKEN present in environment: {os.environ.get('HF_TOKEN') is not None}")
	logging.basicConfig(
		level=logging.DEBUG if config.debug else logging.INFO,
		format="%(asctime)s [%(levelname)s] %(message)s",
		datefmt="%Y-%m-%d %H:%M:%S",
	)
	ensure_dir(config.output_dir)
	cache_root = config.output_dir / "cache"
	ensure_dir(cache_root)

	specs = [
		DatasetSpec(
			"syn_fewshot_syn_image",
			config.syn_fewshot_syn_image_dir,
			source_dir=PROJECT_ROOT / "data/raw/2025_Davis/HELIOS_20260327",
			fewshot_golden_set_path=PROJECT_ROOT / "data/raw/2025_Davis/HELIOS_20260327/golden_fewshot_set.json",
		),
		DatasetSpec(
			"syn_fewshot_real_image",
			config.syn_fewshot_real_image_dir,
			source_dir=PROJECT_ROOT / "data/raw/2025_Davis/real_ortho_chl",
			fewshot_golden_set_path=PROJECT_ROOT / "data/raw/2025_Davis/HELIOS_20260327/golden_fewshot_set.json",
		),
		DatasetSpec(
			"real_fewshot_real_image",
			config.real_fewshot_real_image_dir,
			source_dir=PROJECT_ROOT / "data/raw/2025_Davis/real_ortho_chl",
			fewshot_golden_set_path=PROJECT_ROOT / "data/raw/2025_Davis/real_ortho_chl/golden_fewshot_set.json",
		),
		DatasetSpec("real_fewshot_real_image_ablation", config.real_fewshot_real_image_ablation_dir),
	]

	statuses = [resolve_dataset(spec) for spec in specs]
	spec_by_key = {spec.key: spec for spec in specs}
	available = [s for s in statuses if s.available]
	skipped = [s for s in statuses if not s.available]

	for s in skipped:
		warnings.warn(f"[skip] {s.key}: {s.reason}")

	if not available:
		warnings.warn("No datasets available to process. Nothing to do.")
		return 0

	all_summaries: Dict[str, List[Dict[str, Any]]] = {}
	all_baselines: Dict[str, Dict[str, float]] = {}
	
	for s in available:
		assert s.path is not None
		model_dirs = discover_model_dirs(s.path, config.model_filter)
		if not model_dirs:
			warnings.warn(f"[skip] {s.key}: no matching model directories")
			continue

		# Optimization: Load GT and compute baseline ONCE per dataset.
		gt_map = load_dataset_ground_truth(s.path)
		
		# --- Filter out golden stems from evaluation ---
		spec = spec_by_key.get(s.key)
		golden_set_path = spec.fewshot_golden_set_path if spec else None
		golden_stems = set()
		if golden_set_path and golden_set_path.exists():
			try:
				with golden_set_path.open("r", encoding="utf-8") as f:
					golden_data = json.load(f)
				for item in golden_data:
					if "img_path" in item:
						stem = Path(item["img_path"]).stem
						golden_stems.add(stem)
				logging.info(f"Loaded {len(golden_stems)} golden stems from {golden_set_path.name}: {sorted(list(golden_stems))[:5]}...")
			except Exception as e:
				logging.warning(f"Failed to load golden set for {s.key}: {e}")
				
		if golden_stems:
			initial_gt_count = len(gt_map)
			for stem in golden_stems:
				gt_map.pop(stem, None)
			logging.info(f"Filtered {initial_gt_count - len(gt_map)} golden stems from evaluation (out of {len(golden_stems)} specified). Final GT count: {len(gt_map)}")

		all_baselines[s.key] = _compute_all_baselines(gt_map)

		summaries: List[Dict[str, Any]] = []
		for model_dir in tqdm(model_dirs, desc=f"Processing {s.key}"):
			summary = load_or_compute_summary(s.key, model_dir, config, cache_root, gt_map, golden_stems)
			summaries.append(summary)


		all_summaries[s.key] = summaries
		
		# Optional: Add DINOv2 Few-Shot Analysis to target datasets
		spec = spec_by_key.get(s.key)
		if HAS_TORCH:
			if spec and spec.fewshot_golden_set_path:
				golden_set_path = spec.fewshot_golden_set_path
				image_dir = golden_set_path.parent if golden_set_path else None
				
				if not golden_set_path or not image_dir or not golden_set_path.exists():
					logging.warning(f"Skipping DINOv2 for {s.key}: golden set path missing or invalid ({golden_set_path})")
				else:
					# Search in golden set dir and source dir (NOT evaluation output dir)
					search_dirs = [image_dir]
					if spec.source_dir:
						search_dirs.append(spec.source_dir)
					else:
						search_dirs.append(s.path) # Fallback to LLM eval dir if no source_dir

					# --- DINOv2 ---
					logging.info(f"Initiating DINOv2 Few-Shot analysis for {s.key}...")
					evaluator_v2 = FoundationModelFewShotEvaluator(
						"facebookresearch/dinov2", "dinov2_vitb14",
						golden_set_path, image_dir, 
						cache_dir=cache_root / "dinov2",
						display_name="DINOv2"
					)
					if evaluator_v2.train():
						v2_summary = evaluator_v2.evaluate_dataset(gt_map, search_dirs)
						if v2_summary:
							summaries.append(v2_summary)
							n_v2 = v2_summary.get('n_loaded_results', len(v2_summary.get('results', [])))
							logging.info(f"Added FewShot_DINOv2 results to {s.key} (N={n_v2})")

					# --- DINOv3 (Satellite) ---
					logging.info(f"Initiating DINOv3 (Satellite) Few-Shot analysis for {s.key} using official facebook/dinov3 HF repo...")
					evaluator_v3_sat = FoundationModelFewShotEvaluator(
						"hf", "facebook/dinov3-vitl16-pretrain-sat493m",
						golden_set_path, image_dir, 
						cache_dir=cache_root / "dinov3_sat_official",
						display_name="DINOv3_sat"
					)
					if evaluator_v3_sat.train():
						v3_sat_summary = evaluator_v3_sat.evaluate_dataset(gt_map, search_dirs)
						if v3_sat_summary:
							summaries.append(v3_sat_summary)
							n_v3_sat = v3_sat_summary.get('n_loaded_results', len(v3_sat_summary.get('results', [])))
							logging.info(f"Added FewShot_DINOv3 (Satellite) results to {s.key} (N={n_v3_sat})")
			else:
				logging.debug(f"DINOv2: skipping {s.key} (no fewshot golden set specified)")
		else:
			logging.warning("DINOv2: skipping analysis (torch not available)")

		export_package_outputs(s.key, summaries, cache_root)

	# Export the final comparison tables
	export_curated_fewshot_summary(all_summaries, config.output_dir)
	export_synthetic_finetune_comparison_table(all_summaries, config.output_dir)

	# Global Figure Synthesis (Hierarchy: 0_comprehensive, 1_old, 2_new)
	# This creates requested root-level folders and combines figures across datasets.
	export_figure_packages(all_summaries, config.output_dir, all_baselines=all_baselines)

	write_json(
		config.output_dir / "run_metadata.json",
		{
			"debug": config.debug,
			"debug_limit": config.debug_limit,
			"cache_mode": config.cache_mode,
			"run_helios": config.run_helios,
			"model_filter": config.model_filter,
			"datasets_processed": sorted(all_summaries.keys()),
			"datasets_skipped": [{"key": s.key, "reason": s.reason} for s in skipped],
		},
	)
	return 0

def parse_args(argv: Optional[Sequence[str]] = None) -> Config:
	parser = argparse.ArgumentParser(
		description="Calculate evaluation metrics with package-specific outputs.",
		formatter_class=argparse.ArgumentDefaultsHelpFormatter,
	)
	root_2025 = PROJECT_ROOT / "notebooks/evaluation_results/2025_Davis_temperature_0"
	parser.add_argument("--syn-fewshot-syn-image-dir", type=Path, default=root_2025 / "syn_fewshot_syn_image")
	parser.add_argument("--syn-fewshot-real-image-dir", type=Path, default=root_2025 / "syn_fewshot_real_image")
	parser.add_argument("--real-fewshot-real-image-dir", type=Path, default=root_2025 / "real_fewshot_real_image")
	parser.add_argument("--real-fewshot-real-image-ablation-dir", type=Path, default=root_2025 / "real_fewshot_real_image_ablation")
	parser.add_argument(
		"--output-dir",
		type=Path,
		default=root_2025 / "figures",
		help="Root output directory for package tables/figures/cache.",
	)
	parser.add_argument(
		"--model-filter",
		type=str,
		default="",
		help="Comma-separated model names to include. Empty includes all.",
	)
	parser.add_argument("--debug", 		
		type=bool,
		default=False,
		help="Enable debug mode."
	)
	parser.add_argument(
		"--debug-limit",
		type=int,
		default=10,
		help="Image-stem limit used only in debug mode.",
	)
	parser.add_argument(
		"--cache",
		choices=["auto", "refresh", "off"],
		default="auto",
		help="auto=reuse cache, refresh=recompute and overwrite, off=disable cache.",
	)
	parser.add_argument(
		"--run-helios",
		action="store_true",
		help="Reserved toggle for HELIOS validation integration.",
	)

	args = parser.parse_args(argv)
	model_filter = [token.strip() for token in args.model_filter.split(",") if token.strip()]

	return Config(
		syn_fewshot_syn_image_dir=args.syn_fewshot_syn_image_dir,
		syn_fewshot_real_image_dir=args.syn_fewshot_real_image_dir,
		real_fewshot_real_image_dir=args.real_fewshot_real_image_dir,
		real_fewshot_real_image_ablation_dir=args.real_fewshot_real_image_ablation_dir,
		output_dir=args.output_dir,
		model_filter=model_filter,
		debug=bool(args.debug),
		debug_limit=max(1, int(args.debug_limit)),
		cache_mode=str(args.cache),
		run_helios=bool(args.run_helios),
	)


def main(argv: Optional[Sequence[str]] = None) -> int:
	config = parse_args(argv)
	return run(config)


if __name__ == "__main__":
	raise SystemExit(main())