import argparse
import copy
import csv
import json
import os
from pathlib import Path
import subprocess
from itertools import combinations
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Paths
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


BASE_DIR = str(_select_simulator_dir())
EXECUTABLE = os.path.join(BASE_DIR, "build_release/main")
PARAMS = os.path.join(BASE_DIR, "params.json")
OUTPUT_ROOT = str(PROJECT_ROOT / "data/raw/parameter_sweep_output")


def _analysis_paths(output_root):
    analysis_root = os.path.join(output_root, "analysis")
    return {
        "analysis_root": analysis_root,
        "figure": os.path.join(analysis_root, "parameter_effects_comparison.png"),
        "report": os.path.join(analysis_root, "model_parameter_analysis.json"),
        "qwen_attn_dir": os.path.join(analysis_root, "qwen3vl_attention_maps"),
        "dino_attn_dir": os.path.join(analysis_root, "dinov2_attention_maps"),
    }

# Parameters to sweep
# (Internal Name, JSON Path as list of keys)
PARAMETERS = [
    ("DAP", ["metadata", "dap"]),
    ("Sun Elevation", ["environment", "sun", "elevation_degrees"]),
    ("Sun Azimuth", ["environment", "sun", "azimuth_degrees"]),
    ("Chlorophyll", ["plant_properties", "leaf_optics", "chlorophyll_content"]),
    ("Leaf Pitch", ["plant_properties", "architecture", "phytomer_parameters", "leaf_pitch"]),
    #("Leaf Layers", ["plant_properties", "leaf_optics", "number_layers"]),
    # ("Carotenoid", ["plant_properties", "leaf_optics", "carotenoid_content"]),
    # ("Anthocyan", ["plant_properties", "leaf_optics", "anthocyan_content"]),
    # ("Brown Pigments", ["plant_properties", "leaf_optics", "brown_pigments"]),
    # ("Water Mass", ["plant_properties", "leaf_optics", "water_mass"]),
    # ("Dry Mass", ["plant_properties", "leaf_optics", "dry_mass"]),
    # ("Protein", ["plant_properties", "leaf_optics", "protein"]),
    # ("Flower Bud Break", ["plant_properties", "architecture", "flower_bud_break_probability"]),
]


def sanitize_name(name):
    return name.replace(" ", "_")


def _canonicalize_param_value(name, value):
    numeric = float(value)
    if name == "Sun Azimuth":
        wrapped = numeric % 360.0
        return 0.0 if np.isclose(wrapped, 360.0) else float(wrapped)
    return numeric

def get_nested(data, path):
    for key in path:
        data = data[key]
    return data

def set_nested(data, path, value):
    for key in path[:-1]:
        data = data[key]
    data[path[-1]] = value

def get_median(dist):
    if "distribution" not in dist:
        return dist # Already a value?
    d = dist["distribution"]
    if d["type"] == "uniform":
        return (d["params"]["min"] + d["params"]["max"]) / 2
    elif d["type"] == "constant":
        return d["params"]["value"]
    elif d["type"] == "categorical":
        return d["params"]["categories"][0] # Just pick first
    return None

def get_range(dist):
    if "distribution" not in dist:
        return None
    d = dist["distribution"]
    if d["type"] == "uniform":
        return d["params"]["min"], d["params"]["max"]
    elif d["type"] == "constant":
        v = d["params"]["value"]
        return v, v
    return None


def replace_with_medians(obj):
    if isinstance(obj, dict):
        if "distribution" in obj:
            return get_median(obj)
        return {k: replace_with_medians(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [replace_with_medians(v) for v in obj]
    return obj


def extract_param_values_from_config(config):
    """Extract selected parameter values from one task config JSON."""
    values = {}
    for name, path in PARAMETERS:
        try:
            values[name] = _canonicalize_param_value(name, get_nested(config, path))
        except Exception:
            values[name] = None
    return values


def build_results_from_dataset_json(output_root):
    """Load dataset by scanning JSON configs and matching rendered images."""
    root = Path(output_root)
    results = {name: [] for name, _ in PARAMETERS}

    if not root.exists():
        print(f"Dataset directory not found: {output_root}")
        return results

    json_files = sorted(
        p for p in root.glob("task_*.json")
        if not p.name.endswith("_camera.json")
        and not p.name.endswith("_masks.json")
        and not p.name.endswith("_params.json")
    )

    valid_count = 0
    for cfg_path in json_files:
        img_path = root / f"{cfg_path.stem}_0000.jpeg"
        if not img_path.exists():
            continue

        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception:
            continue

        param_values = extract_param_values_from_config(cfg)
        for param_name, _ in PARAMETERS:
            value = param_values.get(param_name)
            if value is not None:
                results[param_name].append((float(value), str(img_path)))
        valid_count += 1

    for param_name in results:
        results[param_name].sort(key=lambda x: x[0])

    print(f"JSON scan complete: {valid_count} tasks loaded from {output_root}")
    return results


def build_dataset_records_from_results(results, output_root):
    """Build unique image/config records with all parameter values for pairwise analysis."""
    root = Path(output_root)
    records = []
    seen_image_paths = set()

    for samples in results.values():
        for _, img_path in samples:
            if img_path in seen_image_paths:
                continue
            image_file = Path(img_path)
            stem = image_file.stem
            if stem.endswith("_0000"):
                config_stem = stem[:-5]
            else:
                config_stem = stem
            cfg_path = root / f"{config_stem}.json"
            if not cfg_path.exists():
                continue

            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
            except Exception:
                continue

            values = extract_param_values_from_config(cfg)
            if not values:
                continue

            seen_image_paths.add(img_path)
            records.append(
                {
                    "image_path": img_path,
                    "config_path": str(cfg_path),
                    "values": values,
                }
            )

    return records


def limit_results_per_parameter(results, max_samples_per_parameter):
    """Evenly subsample each parameter's samples for faster model experiments."""
    if max_samples_per_parameter is None:
        return results

    limited = {}
    for name, samples in results.items():
        if len(samples) <= max_samples_per_parameter:
            limited[name] = samples
            continue

        idx = np.linspace(0, len(samples) - 1, max_samples_per_parameter, dtype=int)
        limited[name] = [samples[i] for i in idx]
    return limited


def collect_or_generate_images(base_config, use_cached):
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    # For completed sweeps, load directly from task JSON + image pairs.
    if use_cached:
        return build_results_from_dataset_json(OUTPUT_ROOT)

    median_config = replace_with_medians(base_config)
    results = {}

    for name, path in PARAMETERS:
        print(f"Sweeping {name}...")
        dist_obj = get_nested(base_config, path)
        value_range = get_range(dist_obj)
        if value_range is None:
            print(f"Skipping {name} (no range found)")
            continue

        low, high = value_range
        values = [low] * 5 if low == high else np.linspace(low, high, 5)
        safe_name = sanitize_name(name)
        results[name] = []

        for i, val in enumerate(values):
            output_name = f"{safe_name}_{i}"
            img_path = os.path.join(OUTPUT_ROOT, f"{output_name}_0000.jpeg")

            if use_cached and os.path.exists(img_path):
                print(f"  Using cached image for value {float(val):.4f}")
                results[name].append((float(val), img_path))
                continue

            if use_cached and not os.path.exists(img_path):
                print(f"  Missing cached image for {output_name}, skipping")
                continue

            current_config = copy.deepcopy(median_config)
            set_nested(current_config, path, float(val))
            current_config["seed"] = 42

            config_name = f"{output_name}.json"
            config_path = os.path.join(OUTPUT_ROOT, config_name)
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(current_config, f, indent=2)

            cmd = [
                EXECUTABLE,
                "-f",
                os.path.abspath(config_path),
                "-o",
                os.path.abspath(OUTPUT_ROOT),
                "-n",
                output_name,
                "-i",
                "1",
                "--radiation",
                "true",
            ]

            print(f"  Rendering value {float(val):.4f}...")
            subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=os.path.dirname(EXECUTABLE),
                check=False,
            )

            if os.path.exists(img_path):
                results[name].append((float(val), img_path))
            else:
                print(f"  Warning: Expected image not found at {img_path}")

    return results


def generate_comparison_figure(results, figure_path):
    if not results:
        print("No images were collected. Skip comparison figure.")
        return

    print("Generating comprehensive figure...")
    num_params = len(results)
    fig, axes = plt.subplots(num_params, 5, figsize=(20, 4 * num_params))
    if num_params == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (name, samples) in enumerate(results.items()):
        for col_idx in range(5):
            ax = axes[row_idx, col_idx]
            if col_idx < len(samples):
                val, img_path = samples[col_idx]
                img = Image.open(img_path)
                ax.imshow(img)
                ax.set_title(f"{name}: {val:.3f}")
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(figure_path)
    print(f"Figure saved to {figure_path}")


def _safe_corrcoef(x, y):
    if len(x) < 2:
        return None
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if np.allclose(x_arr, x_arr[0]) or np.allclose(y_arr, y_arr[0]):
        return None
    return float(np.corrcoef(x_arr, y_arr)[0, 1])


def _safe_r2_baseline(x, y, scatter_plot_path=None, scatter_plot_title=None):
    try:
        from sklearn.dummy import DummyRegressor
        from sklearn.linear_model import Ridge
        from sklearn.model_selection import KFold, cross_validate, cross_val_predict
    except Exception as exc:
        return {"error": f"scikit-learn import failed: {exc}"}

    x_arr = np.asarray(x, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.float32)
    n = len(y_arr)
    if n < 4:
        return {"error": "Need at least 4 samples for cross-validated linear probe."}

    n_splits = max(2, min(5, n // 2))
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    model = Ridge(alpha=1.0)
    dummy = DummyRegressor(strategy="mean")
    scores = cross_validate(model, x_arr, y_arr, cv=cv, scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error"})
    baseline_scores = cross_validate(dummy, x_arr, y_arr, cv=cv, scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error"})
    cv_pred = cross_val_predict(model, x_arr, y_arr, cv=cv)
    model.fit(x_arr, y_arr)
    r2_scores = np.asarray(scores["test_r2"], dtype=np.float64)
    baseline_r2_scores = np.asarray(baseline_scores["test_r2"], dtype=np.float64)
    rmse_scores = -np.asarray(scores["test_rmse"], dtype=np.float64)
    baseline_rmse_scores = -np.asarray(baseline_scores["test_rmse"], dtype=np.float64)

    scatter_saved = None
    if scatter_plot_path:
        y_true = y_arr.astype(np.float64)
        y_hat = np.asarray(cv_pred, dtype=np.float64)
        y_min = float(min(np.min(y_true), np.min(y_hat)))
        y_max = float(max(np.max(y_true), np.max(y_hat)))
        if np.isclose(y_min, y_max):
            y_min -= 1.0
            y_max += 1.0
        fig, ax = plt.subplots(1, 1, figsize=(5.4, 5.2))
        ax.scatter(y_true, y_hat, s=22, alpha=0.75, color="#1f77b4", edgecolors="none")
        ax.plot([y_min, y_max], [y_min, y_max], "--", color="#666", linewidth=1.0)
        ax.set_xlabel("True value")
        ax.set_ylabel("CV predicted value")
        ax.set_title(scatter_plot_title or "Linear probe debug scatter")
        ax.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(scatter_plot_path, dpi=220)
        plt.close(fig)
        scatter_saved = scatter_plot_path

    return {
        "cv_r2_mean": float(np.mean(r2_scores)),
        "cv_r2_std": float(np.std(r2_scores)),
        "baseline_r2_mean": float(np.mean(baseline_r2_scores)),
        "delta_r2_mean": float(np.mean(r2_scores) - np.mean(baseline_r2_scores)),
        "cv_rmse_mean": float(np.mean(rmse_scores)),
        "cv_rmse_std": float(np.std(rmse_scores)),
        "baseline_rmse_mean": float(np.mean(baseline_rmse_scores)),
        "delta_rmse_mean": float(np.mean(rmse_scores) - np.mean(baseline_rmse_scores)),
        "fold_r2": [float(score) for score in r2_scores],
        "fold_rmse": [float(score) for score in rmse_scores],
        "num_samples": int(n),
        "feature_dim": int(x_arr.shape[1]),
        "debug_scatter_plot": scatter_saved,
    }


def _pairwise_distance_vs_delta(values, embeddings):
    deltas = []
    distances = []
    for i, j in combinations(range(len(values)), 2):
        v_i = embeddings[i]
        v_j = embeddings[j]
        denom = np.linalg.norm(v_i) * np.linalg.norm(v_j)
        cos_sim = 0.0 if denom == 0 else float(np.dot(v_i, v_j) / denom)
        cos_dist = 1.0 - cos_sim
        deltas.append(abs(float(values[i]) - float(values[j])))
        distances.append(cos_dist)

    return {
        "num_pairs": len(deltas),
        "pearson_delta_distance": _safe_corrcoef(deltas, distances),
        "deltas": deltas,
        "distances": distances,
    }


def _multioutput_probe(values_matrix, embeddings):
    try:
        from sklearn.dummy import DummyRegressor
        from sklearn.linear_model import Ridge
        from sklearn.model_selection import KFold, cross_validate
    except Exception as exc:
        return {"error": f"scikit-learn import failed: {exc}"}

    x = np.asarray(embeddings, dtype=np.float32)
    y = np.asarray(values_matrix, dtype=np.float32)
    n = len(y)
    if n < 4:
        return {"error": "Need at least 4 samples for cross-validated linear probe."}

    n_splits = max(2, min(5, n // 2))
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    model = Ridge(alpha=1.0)
    dummy = DummyRegressor(strategy="mean")
    scores = cross_validate(model, x, y, cv=cv, scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error"})
    baseline_scores = cross_validate(dummy, x, y, cv=cv, scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error"})
    r2_scores = np.asarray(scores["test_r2"], dtype=np.float64)
    baseline_r2_scores = np.asarray(baseline_scores["test_r2"], dtype=np.float64)
    rmse_scores = -np.asarray(scores["test_rmse"], dtype=np.float64)
    baseline_rmse_scores = -np.asarray(baseline_scores["test_rmse"], dtype=np.float64)
    return {
        "cv_r2_mean": float(np.mean(r2_scores)),
        "cv_r2_std": float(np.std(r2_scores)),
        "baseline_r2_mean": float(np.mean(baseline_r2_scores)),
        "delta_r2_mean": float(np.mean(r2_scores) - np.mean(baseline_r2_scores)),
        "cv_rmse_mean": float(np.mean(rmse_scores)),
        "cv_rmse_std": float(np.std(rmse_scores)),
        "baseline_rmse_mean": float(np.mean(baseline_rmse_scores)),
        "delta_rmse_mean": float(np.mean(rmse_scores) - np.mean(baseline_rmse_scores)),
        "fold_r2": [float(score) for score in r2_scores],
        "fold_rmse": [float(score) for score in rmse_scores],
        "num_samples": int(n),
        "feature_dim": int(x.shape[1]),
    }


def _linear_probe(values, embeddings, scatter_plot_path=None, scatter_plot_title=None):
    return _safe_r2_baseline(
        embeddings,
        values,
        scatter_plot_path=scatter_plot_path,
        scatter_plot_title=scatter_plot_title,
    )


def _is_degree_parameter(param_name):
    return param_name in {"Sun Elevation", "Sun Azimuth"}


def _encode_angle_degrees(values):
    angles = np.asarray(values, dtype=np.float64)
    radians = np.deg2rad(angles)
    return np.column_stack((np.sin(radians), np.cos(radians))).astype(np.float32)
    
def _encode_azimuth_components(values):
    angles = np.asarray(values, dtype=np.float64)
    radians = np.deg2rad(angles)
    return {
        "az_x": np.cos(radians).astype(np.float32),
        "az_y": np.sin(radians).astype(np.float32),
    }


def _save_pairwise_heatmap(matrix, labels, out_path, title):
    if matrix.size == 0:
        return
    abs_max = max(abs(float(matrix.min())), abs(float(matrix.max())), 1e-6)
    fig, ax = plt.subplots(1, 1, figsize=(0.9 * max(6, len(labels)), 0.9 * max(5, len(labels))))
    im = ax.imshow(matrix, cmap="coolwarm", vmin=-abs_max, vmax=abs_max)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", color="black", fontsize=9)
            else:
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def _cosine_distance(vec_a, vec_b):
    denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    cos_sim = 0.0 if denom == 0 else float(np.dot(vec_a, vec_b) / denom)
    return 1.0 - cos_sim


def _find_baseline_record(records, parameter_names):
    if not records:
        return None
    medians = {}
    spans = {}
    for name in parameter_names:
        values = [float(record["values"][name]) for record in records if record["values"].get(name) is not None]
        if not values:
            return None
        medians[name] = float(np.median(values))
        spans[name] = max(values) - min(values)

    best_record = None
    best_score = None
    for record in records:
        score = 0.0
        valid = True
        for name in parameter_names:
            value = record["values"].get(name)
            if value is None:
                valid = False
                break
            span = spans[name]
            if span == 0:
                score += abs(float(value) - medians[name])
            else:
                score += ((float(value) - medians[name]) / span) ** 2
        if not valid:
            continue
        score = float(np.sqrt(score))
        if best_score is None or score < best_score:
            best_score = score
            best_record = record

    return {
        "record": best_record,
        "medians": medians,
        "spans": spans,
        "distance_to_median": best_score,
    }


def _save_distance_grid_heatmap(grid, x_values, y_values, x_name, y_name, out_path, title):
    fig, ax = plt.subplots(1, 1, figsize=(6.2, 5.6))
    masked = np.ma.masked_invalid(grid)
    im = ax.imshow(masked, cmap="viridis", interpolation="nearest")
    ax.set_xticks(range(len(x_values)))
    ax.set_yticks(range(len(y_values)))
    ax.set_xticklabels([f"{v:.2f}" for v in x_values], rotation=45, ha="right")
    ax.set_yticklabels([f"{v:.2f}" for v in y_values])
    ax.set_xlabel(x_name)
    ax.set_ylabel(y_name)
    ax.set_title(title)
    for yi in range(len(y_values)):
        for xi in range(len(x_values)):
            value = grid[yi, xi]
            label = "n/a" if np.isnan(value) else f"{value:.3f}"
            ax.text(xi, yi, label, ha="center", va="center", color="white", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Distance to median-reference embedding")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def _interaction_distance_from_median(
    records,
    embedding_key,
    parameter_names,
    out_dir,
    model_label,
    strict_filter=True,
    strict_target="baseline",
    interpolate_missing=False,
    max_records_per_cell=1,
    nearest_k=3,
):
    if not records:
        return {"baseline": None, "pairs": {}}

    baseline_info = _find_baseline_record(records, parameter_names)
    if baseline_info is None or baseline_info["record"] is None:
        return {"baseline": None, "pairs": {}}

    baseline_record = baseline_info["record"]
    baseline_embedding = baseline_record.get(embedding_key)
    if baseline_embedding is None:
        return {"baseline": None, "pairs": {}}

    max_records_per_cell = max(1, int(max_records_per_cell))
    nearest_k = max(1, int(nearest_k))

    def _is_close(a, b, tol):
        return abs(float(a) - float(b)) <= tol

    def _param_tol(param_name):
        span = float((baseline_info.get("spans") or {}).get(param_name, 0.0))
        return max(1e-6, abs(span) * 1e-6)

    def _matches_fixed_target(record, fixed_names):
        if not strict_filter:
            return True
        for fixed_name in fixed_names:
            record_value = record["values"].get(fixed_name)
            if record_value is None:
                return False
            if strict_target == "median":
                target_value = baseline_info["medians"].get(fixed_name)
            else:
                target_value = baseline_record["values"].get(fixed_name)
            if target_value is None:
                return False
            if not _is_close(record_value, target_value, _param_tol(fixed_name)):
                return False
        return True

    def _nearest_records_for_cell(filtered_records, x_name, y_name, x_value, y_value):
        if not filtered_records:
            return []
        x_all = [float(r["values"][x_name]) for r in filtered_records if r["values"].get(x_name) is not None]
        y_all = [float(r["values"][y_name]) for r in filtered_records if r["values"].get(y_name) is not None]
        if not x_all or not y_all:
            return []
        x_span = max(max(x_all) - min(x_all), 1e-6)
        y_span = max(max(y_all) - min(y_all), 1e-6)

        ranked = []
        for rec in filtered_records:
            rec_x = rec["values"].get(x_name)
            rec_y = rec["values"].get(y_name)
            if rec_x is None or rec_y is None:
                continue
            dx = (float(rec_x) - float(x_value)) / x_span
            dy = (float(rec_y) - float(y_value)) / y_span
            ranked.append((dx * dx + dy * dy, rec.get("image_path", ""), rec))
        ranked.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in ranked[:nearest_k]]

    pair_results = {}
    for i, x_name in enumerate(parameter_names):
        for j, y_name in enumerate(parameter_names):
            if j <= i:
                continue

            fixed_names = [name for name in parameter_names if name not in (x_name, y_name)]
            pair_records = []
            for record in records:
                x_value = record["values"].get(x_name)
                y_value = record["values"].get(y_name)
                embedding = record.get(embedding_key)
                if x_value is None or y_value is None or embedding is None:
                    continue
                if not _matches_fixed_target(record, fixed_names):
                    continue
                pair_records.append(record)

            if not pair_records:
                continue

            x_values = sorted(set(float(record["values"][x_name]) for record in pair_records))
            y_values = sorted(set(float(record["values"][y_name]) for record in pair_records))
            grid = np.full((len(y_values), len(x_values)), np.nan, dtype=np.float32)
            cell_counts = np.zeros((len(y_values), len(x_values)), dtype=np.int32)
            cell_sums = np.zeros((len(y_values), len(x_values)), dtype=np.float64)

            x_index = {value: idx for idx, value in enumerate(x_values)}
            y_index = {value: idx for idx, value in enumerate(y_values)}

            cell_source = [["missing" for _ in x_values] for _ in y_values]

            for y_value in y_values:
                for x_value in x_values:
                    exact = []
                    for record in pair_records:
                        rvx = record["values"].get(x_name)
                        rvy = record["values"].get(y_name)
                        if rvx is None or rvy is None:
                            continue
                        if _is_close(rvx, x_value, _param_tol(x_name)) and _is_close(rvy, y_value, _param_tol(y_name)):
                            exact.append(record)

                    if exact:
                        exact_sorted = sorted(exact, key=lambda rec: rec.get("image_path", ""))
                        selected = exact_sorted[:max_records_per_cell]
                        source = "exact"
                    elif interpolate_missing:
                        selected = _nearest_records_for_cell(pair_records, x_name, y_name, x_value, y_value)
                        source = "nearest" if selected else "missing"
                    else:
                        selected = []
                        source = "missing"

                    if not selected:
                        continue

                    yi = y_index[y_value]
                    xi = x_index[x_value]
                    distances = [_cosine_distance(record[embedding_key], baseline_embedding) for record in selected]
                    cell_sums[yi, xi] = float(np.sum(distances))
                    cell_counts[yi, xi] = int(len(distances))
                    cell_source[yi][xi] = source

            non_zero = cell_counts > 0
            grid[non_zero] = (cell_sums[non_zero] / cell_counts[non_zero]).astype(np.float32)

            baseline_x = baseline_record["values"].get(x_name)
            baseline_y = baseline_record["values"].get(y_name)
            if baseline_x is not None and baseline_y is not None:
                bx = float(baseline_x)
                by = float(baseline_y)
                if bx in x_index and by in y_index:
                    yi = y_index[by]
                    xi = x_index[bx]
                    grid[yi, xi] = 0.0
                    if cell_counts[yi, xi] == 0:
                        cell_counts[yi, xi] = 1
                    if cell_source[yi][xi] == "missing":
                        cell_source[yi][xi] = "baseline"

            pair_key = f"{sanitize_name(x_name)}__{sanitize_name(y_name)}"
            heatmap_path = os.path.join(out_dir, f"{model_label}_distance_from_median_{pair_key}.png")
            _save_distance_grid_heatmap(
                grid,
                x_values,
                y_values,
                x_name,
                y_name,
                heatmap_path,
                f"{model_label}: distance from median-reference",
            )
            pair_results[pair_key] = {
                "parameters": [x_name, y_name],
                "x_values": x_values,
                "y_values": y_values,
                "grid": grid.tolist(),
                "cell_counts": cell_counts.tolist(),
                "cell_source": cell_source,
                "heatmap": heatmap_path,
                "num_samples": int(len(pair_records)),
            }

    return {
        "baseline": {
            "image_path": baseline_record.get("image_path"),
            "values": baseline_record.get("values", {}),
            "distance_to_median": baseline_info.get("distance_to_median"),
        },
        "settings": {
            "strict_filter": bool(strict_filter),
            "strict_target": strict_target,
            "interpolate_missing": bool(interpolate_missing),
            "max_records_per_cell": int(max_records_per_cell),
            "nearest_k": int(nearest_k),
        },
        "pairs": pair_results,
    }


def _collect_linear_probe_rows(analysis):
    rows = []

    def _append_component_rows(model_name, layer_prefix, param_name, component_bundle):
        if not isinstance(component_bundle, dict):
            return
        for component_name, probe in component_bundle.items():
            if component_name == "encoding":
                continue
            if not isinstance(probe, dict) or "error" in probe:
                continue
            rows.append(
                {
                    "model": model_name,
                    "layer": f"{layer_prefix}({component_name})",
                    "parameter": param_name,
                    "num_samples": probe.get("num_samples"),
                    "r2": probe.get("cv_r2_mean"),
                    "rmse": probe.get("cv_rmse_mean"),
                    "baseline_r2": probe.get("baseline_r2_mean"),
                    "baseline_rmse": probe.get("baseline_rmse_mean"),
                }
            )

    dino = analysis.get("dinov2") if isinstance(analysis, dict) else None
    if isinstance(dino, dict):
        for param_name, payload in (dino.get("parameters") or {}).items():
            probe = payload.get("linear_probe") if isinstance(payload, dict) else None
            if not isinstance(probe, dict) or "error" in probe:
                continue
            rows.append(
                {
                    "model": "dinov2",
                    "layer": "embedding",
                    "parameter": param_name,
                    "num_samples": probe.get("num_samples"),
                    "r2": probe.get("cv_r2_mean"),
                    "rmse": probe.get("cv_rmse_mean"),
                    "baseline_r2": probe.get("baseline_r2_mean"),
                    "baseline_rmse": probe.get("baseline_rmse_mean"),
                }
            )

            degree_probe = payload.get("degree_linear_probe") if isinstance(payload, dict) else None
            if isinstance(degree_probe, dict):
                embedding_probe = degree_probe.get("embedding")
                if isinstance(embedding_probe, dict) and "error" not in embedding_probe:
                    rows.append(
                        {
                            "model": "dinov2",
                            "layer": "embedding(degree)",
                            "parameter": param_name,
                            "num_samples": embedding_probe.get("num_samples"),
                            "r2": embedding_probe.get("cv_r2_mean"),
                            "rmse": embedding_probe.get("cv_rmse_mean"),
                            "baseline_r2": embedding_probe.get("baseline_r2_mean"),
                            "baseline_rmse": embedding_probe.get("baseline_rmse_mean"),
                        }
                    )

            component_probe = payload.get("azimuth_component_probe") if isinstance(payload, dict) else None
            if param_name == "Sun Azimuth" and isinstance(component_probe, dict):
                _append_component_rows("dinov2", "embedding", param_name, component_probe.get("embedding"))

    qwen = analysis.get("qwen3vl") if isinstance(analysis, dict) else None
    if isinstance(qwen, dict):
        for param_name, payload in (qwen.get("parameters") or {}).items():
            probe_bundle = payload.get("linear_probe") if isinstance(payload, dict) else None
            if not isinstance(probe_bundle, dict):
                continue
            for layer_name, probe in probe_bundle.items():
                if not isinstance(probe, dict) or "error" in probe:
                    continue
                rows.append(
                    {
                        "model": "qwen3vl",
                        "layer": layer_name,
                        "parameter": param_name,
                        "num_samples": probe.get("num_samples"),
                        "r2": probe.get("cv_r2_mean"),
                        "rmse": probe.get("cv_rmse_mean"),
                        "baseline_r2": probe.get("baseline_r2_mean"),
                        "baseline_rmse": probe.get("baseline_rmse_mean"),
                    }
                )

            degree_bundle = payload.get("degree_linear_probe") if isinstance(payload, dict) else None
            if isinstance(degree_bundle, dict):
                for layer_name, probe in degree_bundle.items():
                    if layer_name == "encoding":
                        continue
                    if not isinstance(probe, dict) or "error" in probe:
                        continue
                    rows.append(
                        {
                            "model": "qwen3vl",
                            "layer": f"{layer_name}(degree)",
                            "parameter": param_name,
                            "num_samples": probe.get("num_samples"),
                            "r2": probe.get("cv_r2_mean"),
                            "rmse": probe.get("cv_rmse_mean"),
                            "baseline_r2": probe.get("baseline_r2_mean"),
                            "baseline_rmse": probe.get("baseline_rmse_mean"),
                        }
                    )

            component_bundle = payload.get("azimuth_component_probe") if isinstance(payload, dict) else None
            if param_name == "Sun Azimuth" and isinstance(component_bundle, dict):
                for layer_name, component_probes in component_bundle.items():
                    if layer_name == "encoding":
                        continue
                    _append_component_rows("qwen3vl", layer_name, param_name, component_probes)

    rows.sort(key=lambda row: (row["model"], row["layer"], row["parameter"]))
    return rows


def _write_linear_probe_artifacts(rows, analysis_root):
    if not rows:
        return {}

    csv_path = os.path.join(analysis_root, "linear_probe_metrics_table.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["model", "layer", "parameter", "num_samples", "r2", "rmse", "baseline_r2", "baseline_rmse"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    labels = [f"{row['model']}:{row['layer']}:{row['parameter']}" for row in rows]
    r2_values = np.asarray([float(row["r2"]) for row in rows], dtype=np.float32)
    rmse_values = np.asarray([float(row["rmse"]) for row in rows], dtype=np.float32)

    r2_png = os.path.join(analysis_root, "linear_probe_r2_barplot.png")
    rmse_png = os.path.join(analysis_root, "linear_probe_rmse_barplot.png")

    fig, ax = plt.subplots(1, 1, figsize=(12, max(4.5, 0.38 * len(labels))))
    y_idx = np.arange(len(labels))
    ax.barh(y_idx, r2_values, color="#2e7d32")
    ax.set_yticks(y_idx)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Cross-validated R^2")
    ax.set_title("Linear Probe R^2 by Parameter/Model")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(r2_png, dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(12, max(4.5, 0.38 * len(labels))))
    y_idx = np.arange(len(labels))
    ax.barh(y_idx, rmse_values, color="#1565c0")
    ax.set_yticks(y_idx)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Cross-validated RMSE")
    ax.set_title("Linear Probe RMSE by Parameter/Model")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(rmse_png, dpi=220)
    plt.close(fig)

    return {
        "linear_probe_table_csv": csv_path,
        "linear_probe_r2_png": r2_png,
        "linear_probe_rmse_png": rmse_png,
        "linear_probe_rows": rows,
    }


def _write_embedding_sidecars(record_entries, output_root, model_label, layer_embeddings):
    analysis_root = os.path.join(output_root, "analysis")
    os.makedirs(analysis_root, exist_ok=True)

    sidecars = {}
    for layer_name, embedding_key in layer_embeddings.items():
        ordered_rows = []
        ordered_embeddings = []
        embedding_dim = None

        for entry in record_entries:
            embedding = entry.get(embedding_key)
            if embedding is None:
                continue

            vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
            if embedding_dim is None:
                embedding_dim = int(vector.shape[0])
            elif vector.shape[0] != embedding_dim:
                continue

            ordered_rows.append(
                {
                    "image_path": entry.get("image_path"),
                    "values": {name: float(value) for name, value in entry.get("values", {}).items()},
                }
            )
            ordered_embeddings.append(vector)

        if not ordered_embeddings:
            continue

        embeddings_array = np.stack(ordered_embeddings, axis=0).astype(np.float32)
        embedding_npy_path = os.path.join(analysis_root, f"{model_label}_{sanitize_name(layer_name)}_embeddings.npy")
        embedding_jsonl_path = os.path.join(analysis_root, f"{model_label}_{sanitize_name(layer_name)}_embeddings.jsonl")

        np.save(embedding_npy_path, embeddings_array)
        with open(embedding_jsonl_path, "w", encoding="utf-8") as handle:
            for row_index, row in enumerate(ordered_rows):
                handle.write(
                    json.dumps(
                        {
                            "row_index": row_index,
                            "image_path": row["image_path"],
                            "values": row["values"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        sidecars[layer_name] = {
            "embedding_npy": embedding_npy_path,
            "embedding_jsonl": embedding_jsonl_path,
            "image_paths": [row["image_path"] for row in ordered_rows],
            "record_count": int(embeddings_array.shape[0]),
            "embedding_dim": int(embeddings_array.shape[1]),
        }

    return sidecars


def _neighbor_embedding_stats(values, embeddings):
    if len(values) < 2:
        return {"neighbor_distance_mean": None, "neighbor_distance_std": None}

    order = np.argsort(np.asarray(values, dtype=np.float64))
    sorted_embeddings = [embeddings[i] for i in order]
    distances = []
    for i in range(len(sorted_embeddings) - 1):
        v_i = sorted_embeddings[i]
        v_j = sorted_embeddings[i + 1]
        denom = np.linalg.norm(v_i) * np.linalg.norm(v_j)
        cos_sim = 0.0 if denom == 0 else float(np.dot(v_i, v_j) / denom)
        distances.append(1.0 - cos_sim)
    if not distances:
        return {"neighbor_distance_mean": None, "neighbor_distance_std": None}
    return {
        "neighbor_distance_mean": float(np.mean(distances)),
        "neighbor_distance_std": float(np.std(distances)),
    }


def _save_attention_overlay(image_path, attn_weights, out_path):
    image = np.array(Image.open(image_path).convert("RGB"))
    side = int(np.sqrt(len(attn_weights)))
    if side * side != len(attn_weights):
        side = int(np.ceil(np.sqrt(len(attn_weights))))
        padded = np.zeros(side * side, dtype=np.float32)
        padded[: len(attn_weights)] = attn_weights
        attn_weights = padded

    heat = attn_weights.reshape(side, side)
    heat = heat - heat.min()
    max_value = heat.max()
    if max_value > 0:
        heat = heat / max_value

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(image)
    ax.imshow(heat, cmap="jet", alpha=0.45, interpolation="bilinear", extent=[0, image.shape[1], image.shape[0], 0])
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def _resolve_runtime_device(requested_device):
    """Return a safe torch runtime device, falling back to CPU when CUDA init fails."""
    device = str(requested_device or "cpu")
    if not device.startswith("cuda"):
        return device

    try:
        import torch
    except Exception:
        print("Torch is unavailable while resolving CUDA device. Falling back to CPU.")
        return "cpu"

    if not torch.cuda.is_available():
        print(f"Requested device '{device}' but CUDA is not available. Falling back to CPU.")
        return "cpu"

    try:
        _ = torch.empty(1, device=device)
        return device
    except Exception as exc:
        print(f"Requested device '{device}' failed CUDA initialization ({exc}). Falling back to CPU.")
        return "cpu"


def _load_qwen_components(model_name, device):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        trust_remote_code=True,
    )
    model.eval()
    runtime_device = _resolve_runtime_device(device)
    try:
        model.to(runtime_device)
    except Exception as exc:
        if runtime_device != "cpu":
            print(f"Qwen move to '{runtime_device}' failed ({exc}). Falling back to CPU.")
            runtime_device = "cpu"
            model.to(runtime_device)
        else:
            raise
    return processor, model, runtime_device


def _build_qwen_inputs(processor, image, prompt):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    if hasattr(processor, "apply_chat_template"):
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    else:
        text = prompt
    return processor(text=[text], images=[image], return_tensors="pt")


def _extract_visual_layers(model, processor, image, device):
    import torch

    inputs = _build_qwen_inputs(processor, image, "Describe the image briefly.")
    inputs = {k: v.to(device) for k, v in inputs.items() if torch.is_tensor(v)}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True, return_dict=True)

    hidden_states = outputs.hidden_states
    if hidden_states is None or len(hidden_states) < 2:
        raise RuntimeError("Vision hidden states are unavailable for this model.")

    input_ids = inputs.get("input_ids", None)
    image_token_id = getattr(model.config, "image_token_id", None)
    image_mask = None
    if input_ids is not None and image_token_id is not None:
        image_mask = (input_ids[0] == image_token_id)
        if not bool(torch.any(image_mask)):
            image_mask = None

    mid_idx = len(hidden_states) // 2
    late_idx = len(hidden_states) - 1
    mid_layer = hidden_states[mid_idx][0]
    late_layer = hidden_states[late_idx][0]
    if image_mask is not None:
        mid_layer = mid_layer[image_mask]
        late_layer = late_layer[image_mask]
    mid_tokens = mid_layer.detach().float().cpu().numpy()
    late_tokens = late_layer.detach().float().cpu().numpy()
    return mid_tokens, late_tokens


def _extract_cross_attention(model, processor, image, prompt, device):
    import torch

    inputs = _build_qwen_inputs(processor, image, prompt)
    inputs = {k: v.to(device) for k, v in inputs.items() if torch.is_tensor(v)}

    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True, return_dict=True)

    attentions = getattr(outputs, "attentions", None)
    input_ids = inputs.get("input_ids", None)

    if attentions is None or input_ids is None:
        return None

    image_token_id = getattr(model.config, "image_token_id", None)
    if image_token_id is None:
        return None

    token_ids = input_ids[0].detach().cpu().numpy()
    img_mask = token_ids == image_token_id
    txt_mask = token_ids != image_token_id
    if img_mask.sum() == 0 or txt_mask.sum() == 0:
        return None

    attn = attentions[-1][0].detach().float().cpu().numpy()
    attn = attn.mean(axis=0)
    txt_to_img = attn[np.ix_(txt_mask, img_mask)]
    return txt_to_img.mean(axis=0)


def run_qwen_analysis(results, model_name, device, qwen_attn_dir, output_root, pairwise_options=None):
    try:
        import torch
    except Exception as exc:
        print(f"Skipping Qwen analysis: torch import failed: {exc}")
        return None

    if not results:
        print("Skipping Qwen analysis: no images available.")
        return None

    os.makedirs(qwen_attn_dir, exist_ok=True)
    runtime_device = _resolve_runtime_device(device)

    try:
        processor, model, runtime_device = _load_qwen_components(model_name, runtime_device)
    except Exception as exc:
        return {
            "model_name": model_name,
            "error": f"Qwen model load failed: {exc}",
            "parameters": {},
        }

    image_cache = {}
    analysis = {"model_name": model_name, "parameters": {}}
    record_entries = []

    print("Extracting Qwen3-VL features...")
    for samples in results.values():
        for _, img_path in tqdm(samples):
            if any(entry["image_path"] == img_path for entry in record_entries):
                continue
            if img_path not in image_cache:
                image_cache[img_path] = Image.open(img_path).convert("RGB")
            image = image_cache[img_path]

            try:
                mid_tokens, late_tokens = _extract_visual_layers(model, processor, image, runtime_device)
                record_entries.append(
                    {
                        "image_path": img_path,
                        "mid": mid_tokens.mean(axis=0),
                        "late": late_tokens.mean(axis=0),
                        "values": {},
                    }
                )
            except Exception as exc:
                print(f"  Warning: Qwen embedding failed for {img_path}: {exc}")

    image_lookup = {entry["image_path"]: entry for entry in record_entries}
    for name, samples in results.items():
        for val, img_path in samples:
            entry = image_lookup.get(img_path)
            if entry is not None:
                entry["values"][name] = float(val)

    for name in sorted(results.keys()):
        values = []
        mids = []
        lates = []
        for entry in record_entries:
            value = entry["values"].get(name)
            if value is None:
                continue
            values.append(float(value))
            mids.append(entry["mid"])
            lates.append(entry["late"])

        if not values:
            continue

        mid_probe = _linear_probe(
            values,
            mids,
            scatter_plot_path=os.path.join(output_root, "analysis", f"linear_probe_scatter_qwen3vl_middle_{sanitize_name(name)}.png"),
            scatter_plot_title=f"qwen3vl middle: {name}",
        )
        late_probe = _linear_probe(
            values,
            lates,
            scatter_plot_path=os.path.join(output_root, "analysis", f"linear_probe_scatter_qwen3vl_late_{sanitize_name(name)}.png"),
            scatter_plot_title=f"qwen3vl late: {name}",
        )
        mid_corr = _pairwise_distance_vs_delta(values, mids)
        late_corr = _pairwise_distance_vs_delta(values, lates)
        mid_neighbor = _neighbor_embedding_stats(values, mids)
        late_neighbor = _neighbor_embedding_stats(values, lates)

        analysis["parameters"][name] = {
            "num_samples": len(values),
            "linear_probe": {
                "middle_layer": mid_probe,
                "late_layer": late_probe,
            },
            "distance_vs_abs_delta": {
                "middle_layer": {
                    "num_pairs": mid_corr["num_pairs"],
                    "pearson_delta_distance": mid_corr["pearson_delta_distance"],
                },
                "late_layer": {
                    "num_pairs": late_corr["num_pairs"],
                    "pearson_delta_distance": late_corr["pearson_delta_distance"],
                },
            },
            "neighbor_embedding_distance": {
                "middle_layer": mid_neighbor,
                "late_layer": late_neighbor,
            },
        }

        if _is_degree_parameter(name):
            degree_targets = _encode_angle_degrees(values)
            analysis["parameters"][name]["degree_linear_probe"] = {
                "encoding": "sin_cos_degrees",
                "middle_layer": _multioutput_probe(degree_targets, mids),
                "late_layer": _multioutput_probe(degree_targets, lates),
            }
        
        if name == "Sun Azimuth":
            azimuth_targets = _encode_azimuth_components(values)
            analysis["parameters"][name]["azimuth_component_probe"] = {
                "encoding": "cos_sin_degrees",
                "middle_layer": {
                    "az_x": _linear_probe(
                        azimuth_targets["az_x"],
                        mids,
                        scatter_plot_path=os.path.join(output_root, "analysis", f"linear_probe_scatter_qwen3vl_middle_{sanitize_name(name)}_az_x.png"),
                        scatter_plot_title=f"qwen3vl middle: {name} az_x",
                    ),
                    "az_y": _linear_probe(
                        azimuth_targets["az_y"],
                        mids,
                        scatter_plot_path=os.path.join(output_root, "analysis", f"linear_probe_scatter_qwen3vl_middle_{sanitize_name(name)}_az_y.png"),
                        scatter_plot_title=f"qwen3vl middle: {name} az_y",
                    ),
                },
                "late_layer": {
                    "az_x": _linear_probe(
                        azimuth_targets["az_x"],
                        lates,
                        scatter_plot_path=os.path.join(output_root, "analysis", f"linear_probe_scatter_qwen3vl_late_{sanitize_name(name)}_az_x.png"),
                        scatter_plot_title=f"qwen3vl late: {name} az_x",
                    ),
                    "az_y": _linear_probe(
                        azimuth_targets["az_y"],
                        lates,
                        scatter_plot_path=os.path.join(output_root, "analysis", f"linear_probe_scatter_qwen3vl_late_{sanitize_name(name)}_az_y.png"),
                        scatter_plot_title=f"qwen3vl late: {name} az_y",
                    ),
                },
            }

    param_names = list(results.keys())
    pairwise_kwargs = pairwise_options or {}
    analysis["interaction_effect"] = {
        "middle_layer": _interaction_distance_from_median(
            record_entries,
            "mid",
            param_names,
            os.path.join(output_root, "analysis"),
            "qwen3vl_middle",
            **pairwise_kwargs,
        ),
        "late_layer": _interaction_distance_from_median(
            record_entries,
            "late",
            param_names,
            os.path.join(output_root, "analysis"),
            "qwen3vl_late",
            **pairwise_kwargs,
        ),
    }

    analysis["embeddings"] = _write_embedding_sidecars(
        record_entries,
        output_root,
        "qwen3vl",
        {
            "middle_layer": "mid",
            "late_layer": "late",
        },
    )

    print("Generating cross-attention interpretability maps...")
    for name, samples in results.items():
        if not samples:
            continue
        prompt = f"Focus on visual cues that change with {name}."
        try:
            val, img_path = samples[len(samples) // 2]
            image = image_cache.get(img_path, Image.open(img_path).convert("RGB"))
            attn = _extract_cross_attention(model, processor, image, prompt, runtime_device)
            if attn is not None:
                out_file = os.path.join(qwen_attn_dir, f"{sanitize_name(name)}_attention.png")
                _save_attention_overlay(img_path, attn, out_file)
                analysis["parameters"].setdefault(name, {})["attention_map"] = out_file
        except Exception as exc:
            analysis["parameters"].setdefault(name, {})["attention_map_error"] = str(exc)

    return analysis


def _load_dino_components(model_name, device):
    import torch

    # Try transformers first.
    try:
        from transformers import AutoModel
        try:
            from transformers import AutoImageProcessor
            processor_cls = AutoImageProcessor
        except Exception:
            from transformers import AutoFeatureExtractor
            processor_cls = AutoFeatureExtractor

        processor = processor_cls.from_pretrained(model_name)
        model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        )
        model.eval()
        runtime_device = _resolve_runtime_device(device)
        try:
            model.to(runtime_device)
        except Exception as exc:
            if runtime_device != "cpu":
                print(f"Transformers DINO move to '{runtime_device}' failed ({exc}). Falling back to CPU.")
                runtime_device = "cpu"
                model.to(runtime_device)
            else:
                raise
        return {"backend": "transformers", "processor": processor, "model": model, "device": runtime_device}
    except Exception as exc:
        print(f"Transformers DINO loader failed ({exc}), falling back to torch.hub DinoV2.")

    # Fallback: torch.hub DinoV2 with torchvision preprocessing.
    import torchvision.transforms as T
    hub_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
    hub_model.eval()
    runtime_device = _resolve_runtime_device(device)
    try:
        hub_model.to(runtime_device)
    except Exception as exc:
        if runtime_device != "cpu":
            print(f"TorchHub DINO move to '{runtime_device}' failed ({exc}). Falling back to CPU.")
            runtime_device = "cpu"
            hub_model.to(runtime_device)
        else:
            raise
    transform = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    return {"backend": "torchhub", "transform": transform, "model": hub_model, "device": runtime_device}


def _extract_dino_embedding(dino_bundle, image, device):
    import torch

    backend = dino_bundle["backend"]
    model = dino_bundle["model"]
    runtime_device = dino_bundle.get("device", device)

    if backend == "transformers":
        processor = dino_bundle["processor"]
        inputs = processor(images=image, return_tensors="pt")
        inputs = {k: v.to(runtime_device) for k, v in inputs.items() if torch.is_tensor(v)}
        with torch.no_grad():
            outputs = model(**inputs)

        # DINOv2 exposes cls token via pooler_output or first token of last_hidden_state.
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output[0].detach().float().cpu().numpy()
        return outputs.last_hidden_state[0, 0].detach().float().cpu().numpy()

    transform = dino_bundle["transform"]
    x = transform(image).unsqueeze(0).to(runtime_device)
    with torch.no_grad():
        feats = model.forward_features(x)
    return feats["x_norm_clstoken"][0].detach().float().cpu().numpy()


def _save_dino_token_heatmap(image_path, dino_bundle, device, out_path):
    import torch

    image = Image.open(image_path).convert("RGB")
    backend = dino_bundle["backend"]
    model = dino_bundle["model"]
    runtime_device = dino_bundle.get("device", device)

    if backend == "transformers":
        processor = dino_bundle["processor"]
        inputs = processor(images=image, return_tensors="pt")
        inputs = {k: v.to(runtime_device) for k, v in inputs.items() if torch.is_tensor(v)}
        with torch.no_grad():
            outputs = model(**inputs)
        tokens = outputs.last_hidden_state[0].detach().float().cpu().numpy()
        if tokens.shape[0] < 2:
            return
        cls = tokens[0]
        patch_tokens = tokens[1:]
    else:
        transform = dino_bundle["transform"]
        x = transform(image).unsqueeze(0).to(runtime_device)
        with torch.no_grad():
            feats = model.forward_features(x)
        cls = feats["x_norm_clstoken"][0].detach().float().cpu().numpy()
        patch_tokens = feats["x_norm_patchtokens"][0].detach().float().cpu().numpy()

    sims = patch_tokens @ cls / (np.linalg.norm(patch_tokens, axis=1) * np.linalg.norm(cls) + 1e-8)
    sims = np.asarray(sims, dtype=np.float32)

    side = int(np.sqrt(len(sims)))
    if side * side != len(sims):
        side = int(np.ceil(np.sqrt(len(sims))))
        padded = np.zeros(side * side, dtype=np.float32)
        padded[: len(sims)] = sims
        sims = padded

    heat = sims.reshape(side, side)
    heat = heat - heat.min()
    max_value = heat.max()
    if max_value > 0:
        heat = heat / max_value

    image_np = np.array(image)
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(image_np)
    ax.imshow(heat, cmap="magma", alpha=0.45, interpolation="bilinear", extent=[0, image_np.shape[1], image_np.shape[0], 0])
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def run_dino_analysis(results, model_name, device, dino_attn_dir, output_root, pairwise_options=None):
    try:
        import torch  # noqa: F401
    except Exception as exc:
        print(f"Skipping DINOv2 analysis: torch import failed: {exc}")
        return None

    if not results:
        print("Skipping DINOv2 analysis: no images available.")
        return None

    os.makedirs(dino_attn_dir, exist_ok=True)
    runtime_device = _resolve_runtime_device(device)
    dino_bundle = _load_dino_components(model_name, runtime_device)

    image_cache = {}
    analysis = {"model_name": model_name, "parameters": {}}
    record_entries = []

    print("Extracting DINOv2 features...")
    for samples in results.values():
        for _, img_path in samples:
            if any(entry["image_path"] == img_path for entry in record_entries):
                continue
            if img_path not in image_cache:
                image_cache[img_path] = Image.open(img_path).convert("RGB")
            image = image_cache[img_path]
            try:
                emb = _extract_dino_embedding(dino_bundle, image, device)
                record_entries.append(
                    {
                        "image_path": img_path,
                        "embedding": emb,
                        "values": {},
                    }
                )
            except Exception as exc:
                print(f"  Warning: DINO embedding failed for {img_path}: {exc}")

    image_lookup = {entry["image_path"]: entry for entry in record_entries}
    for name, samples in results.items():
        for val, img_path in samples:
            entry = image_lookup.get(img_path)
            if entry is not None:
                entry["values"][name] = float(val)

    for name in sorted(results.keys()):
        values = []
        embeddings = []
        for entry in record_entries:
            value = entry["values"].get(name)
            if value is None:
                continue
            values.append(float(value))
            embeddings.append(entry["embedding"])

        if not values:
            continue

        probe = _linear_probe(
            values,
            embeddings,
            scatter_plot_path=os.path.join(output_root, "analysis", f"linear_probe_scatter_dinov2_embedding_{sanitize_name(name)}.png"),
            scatter_plot_title=f"dinov2 embedding: {name}",
        )
        corr = _pairwise_distance_vs_delta(values, embeddings)
        neighbor = _neighbor_embedding_stats(values, embeddings)
        analysis["parameters"][name] = {
            "num_samples": len(values),
            "linear_probe": probe,
            "distance_vs_abs_delta": {
                "num_pairs": corr["num_pairs"],
                "pearson_delta_distance": corr["pearson_delta_distance"],
            },
            "neighbor_embedding_distance": neighbor,
        }

        if _is_degree_parameter(name):
            degree_targets = _encode_angle_degrees(values)
            analysis["parameters"][name]["degree_linear_probe"] = {
                "encoding": "sin_cos_degrees",
                "embedding": _multioutput_probe(degree_targets, embeddings),
            }
        
        if name == "Sun Azimuth":
            azimuth_targets = _encode_azimuth_components(values)
            analysis["parameters"][name]["azimuth_component_probe"] = {
                "encoding": "cos_sin_degrees",
                "embedding": {
                    "az_x": _linear_probe(
                        azimuth_targets["az_x"],
                        embeddings,
                        scatter_plot_path=os.path.join(output_root, "analysis", f"linear_probe_scatter_dinov2_embedding_{sanitize_name(name)}_az_x.png"),
                        scatter_plot_title=f"dinov2 embedding: {name} az_x",
                    ),
                    "az_y": _linear_probe(
                        azimuth_targets["az_y"],
                        embeddings,
                        scatter_plot_path=os.path.join(output_root, "analysis", f"linear_probe_scatter_dinov2_embedding_{sanitize_name(name)}_az_y.png"),
                        scatter_plot_title=f"dinov2 embedding: {name} az_y",
                    ),
                },
            }

    param_names = list(results.keys())
    pairwise_kwargs = pairwise_options or {}
    analysis["interaction_effect"] = {
        "embedding": _interaction_distance_from_median(
            record_entries,
            "embedding",
            param_names,
            os.path.join(output_root, "analysis"),
            "dinov2",
            **pairwise_kwargs,
        )
    }

    analysis["embeddings"] = _write_embedding_sidecars(
        record_entries,
        output_root,
        "dinov2",
        {
            "embedding": "embedding",
        },
    )

    print("Generating DINOv2 token saliency maps...")
    for name, samples in results.items():
        if not samples:
            continue
        try:
            _, img_path = samples[len(samples) // 2]
            out_file = os.path.join(dino_attn_dir, f"{sanitize_name(name)}_token_saliency.png")
            _save_dino_token_heatmap(img_path, dino_bundle, device, out_file)
            analysis["parameters"].setdefault(name, {})["token_saliency_map"] = out_file
        except Exception as exc:
            analysis["parameters"].setdefault(name, {})["token_saliency_error"] = str(exc)

    return analysis


def parse_args():
    parser = argparse.ArgumentParser(description="Sweep synthetic parameters and analyze Qwen3-VL detectability.")
    parser.add_argument(
        "--use-cached",
        action="store_true",
        default=True,
        help="Use pre-generated images in OUTPUT_ROOT and skip rendering.",
    )
    parser.set_defaults(run_qwen_analysis=True)
    parser.add_argument(
        "--enable-qwen-analysis",
        dest="run_qwen_analysis",
        action="store_true",
        help="Enable Qwen3-VL feature extraction and analysis (default: enabled).",
    )
    parser.add_argument(
        "--skip-qwen-analysis",
        dest="run_qwen_analysis",
        action="store_false",
        help="Skip Qwen3-VL feature extraction and analysis.",
    )
    parser.add_argument(
        "--skip-dino-analysis",
        action="store_true",
        help="Skip DINOv2 baseline feature extraction and analysis.",
    )
    parser.add_argument(
        "--qwen-model",
        type=str,
        default="Qwen/Qwen3-VL-8B-Instruct",
        help="Hugging Face model id for Qwen VL analysis.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device for model inference, for example cuda or cpu. Defaults to cuda.",
    )
    parser.add_argument(
        "--dino-model",
        type=str,
        default="facebook/dinov2-base",
        help="Hugging Face model id for DINOv2 baseline embeddings.",
    )
    parser.add_argument(
        "--max-samples-per-parameter",
        type=int,
        default=-1,
        help="Cap samples per parameter for analysis speed (<=0 disables cap and uses full dataset).",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=OUTPUT_ROOT,
        help="Dataset root with task JSON/images. Analysis artifacts are saved under <output-root>/analysis.",
    )
    parser.add_argument(
        "--pairwise-strict-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When enabled, keep only records where non-X/Y parameters match baseline or median target values.",
    )
    parser.add_argument(
        "--pairwise-fixed-target",
        type=str,
        choices=["baseline", "median"],
        default="baseline",
        help="Target used for strict non-X/Y filtering.",
    )
    parser.add_argument(
        "--pairwise-interpolate-missing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable nearest-neighbor interpolation when a strict grid cell has no exact record.",
    )
    parser.add_argument(
        "--pairwise-max-records-per-cell",
        type=int,
        default=1,
        help="Maximum exact-match records to aggregate per grid cell.",
    )
    parser.add_argument(
        "--pairwise-nearest-k",
        type=int,
        default=3,
        help="Number of nearest records used for interpolation when enabled.",
    )
    return parser.parse_args()

def main():
    args = parse_args()

    paths = _analysis_paths(args.output_root)
    os.makedirs(paths["analysis_root"], exist_ok=True)

    with open(PARAMS, "r", encoding="utf-8") as f:
        base_config = json.load(f)

    global OUTPUT_ROOT
    OUTPUT_ROOT = args.output_root

    results = collect_or_generate_images(base_config, use_cached=args.use_cached)
    if args.max_samples_per_parameter <= 0:
        max_samples = None
    else:
        max_samples = args.max_samples_per_parameter
    results = limit_results_per_parameter(results, max_samples)

    for name, samples in results.items():
        print(f"{name}: {len(samples)} samples")

    generate_comparison_figure(results, paths["figure"])

    analysis = {
        "qwen3vl": None,
        "dinov2": None,
    }

    pairwise_options = {
        "strict_filter": args.pairwise_strict_filter,
        "strict_target": args.pairwise_fixed_target,
        "interpolate_missing": args.pairwise_interpolate_missing,
        "max_records_per_cell": args.pairwise_max_records_per_cell,
        "nearest_k": args.pairwise_nearest_k,
    }

    if not args.run_qwen_analysis:
        print("Qwen analysis disabled by flag.")
    else:
        analysis["qwen3vl"] = run_qwen_analysis(
            results,
            model_name=args.qwen_model,
            device=args.device,
            qwen_attn_dir=paths["qwen_attn_dir"],
            output_root=args.output_root,
            pairwise_options=pairwise_options,
        )

    if args.skip_dino_analysis:
        print("DINOv2 analysis disabled by flag.")
    else:
        analysis["dinov2"] = run_dino_analysis(
            results,
            model_name=args.dino_model,
            device=args.device,
            dino_attn_dir=paths["dino_attn_dir"],
            output_root=args.output_root,
            pairwise_options=pairwise_options,
        )

    if analysis["qwen3vl"] is None and analysis["dinov2"] is None:
        print("No model analyses were produced.")
        return

    analysis["artifacts"] = _write_linear_probe_artifacts(
        _collect_linear_probe_rows(analysis),
        paths["analysis_root"],
    )

    with open(paths["report"], "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)
    print(f"Analysis report saved to {paths['report']}")

if __name__ == "__main__":
    main()
