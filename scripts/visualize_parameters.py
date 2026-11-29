#!/usr/bin/env python3
"""Web UI for exploring Helios parameter effects.

This app provides two workflows:
1. Browse cached sweep outputs from OUTPUT_ROOT.
2. Manually render a new image with the current slider values by invoking Helios.

Run:
  python scripts/visualize_parameters.py --host 0.0.0.0 --port 7071
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import time
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from flask import Flask, jsonify, render_template_string, request, send_file
from PIL import Image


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
DEFAULT_EXECUTABLE = BASE_DIR / "build_release/main"
DEFAULT_PARAMS_DEBUG = BASE_DIR / "params.json"
#DEFAULT_OUTPUT_ROOT = BASE_DIR / "debug_sweep_output"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data/raw/parameter_sweep_output"

PARAMETERS = [
  ("DAP", ["metadata", "dap"]),
  ("Sun Elevation", ["environment", "sun", "elevation_degrees"]),
  ("Sun Azimuth", ["environment", "sun", "azimuth_degrees"]),
  ("Leaf Layers", ["plant_properties", "leaf_optics", "number_layers"]),
  ("Chlorophyll", ["plant_properties", "leaf_optics", "chlorophyll_content"]),
  ("Leaf Pitch", ["plant_properties", "architecture", "phytomer_parameters", "leaf_pitch"]),
  ("Carotenoid", ["plant_properties", "leaf_optics", "carotenoid_content"]),
  ("Anthocyan", ["plant_properties", "leaf_optics", "anthocyan_content"]),
  ("Brown Pigments", ["plant_properties", "leaf_optics", "brown_pigments"]),
  ("Water Mass", ["plant_properties", "leaf_optics", "water_mass"]),
  ("Dry Mass", ["plant_properties", "leaf_optics", "dry_mass"]),
  ("Protein", ["plant_properties", "leaf_optics", "protein"]),
  ("Flower Bud Break", ["plant_properties", "architecture", "flower_bud_break_probability"]),
]

DEFAULT_ACTIVE_PARAMETER_NAMES = [
  "DAP",
  "Sun Elevation",
  "Sun Azimuth",
  "Leaf Layers",
  "Chlorophyll",
  "Leaf Pitch",
]

app = Flask(__name__)

APP_STATE: Dict[str, Any] = {
    "config_path": None,
    "base_config": None,
    "median_config": None,
    "all_parameter_specs": [],
    "parameter_specs": [],
    "active_parameter_names": [],
    "render_jobs": {},
    "state_lock": threading.RLock(),
    "cache_records": [],
    "cache_by_id": {},
    "analysis": {"qwen": {}, "dino": {}, "interaction_effect": {}, "embeddings": {}, "artifacts": {}, "report_path": None},
    "analysis_image_paths": {"qwen": {}, "dino": {}},
    "analysis_interaction_paths": {},
    "analysis_artifact_paths": {},
    "analysis_embedding_paths": {},
    "embedding_runtime_cache": {},
    "web_image_cache_root": None,
    "output_root": None,
    "manual_render_root": None,
    "executable": None,
}

def _parse_positive_int_arg(name: str) -> Optional[int]:
    value = request.args.get(name)
    if value is None:
        return None
    try:
        parsed = int(value)
    except Exception:
        return None
    return parsed if parsed > 0 else None


def _parse_quality_arg(default_quality: int = 68) -> int:
    value = request.args.get("q")
    if value is None:
        return default_quality
    try:
        parsed = int(value)
    except Exception:
        return default_quality
    return max(40, min(95, parsed))


def _default_mime_for_path(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".png":
        return "image/png"
    if suffix == ".jpg":
        return "image/jpg"
    if suffix == ".jpeg":
        return "image/jpeg"
    if suffix == ".webp":
        return "image/webp"
    return "application/octet-stream"


def _resolve_image_format(path: Path) -> str:
    requested = (request.args.get("fmt") or "auto").lower()
    accept_header = request.headers.get("Accept", "")

    if requested in {"webp", "jpeg", "jpg", "png"}:
        if requested == "jpg":
            return "jpeg"
        return requested

    if requested == "orig":
        suffix = path.suffix.lower().lstrip(".")
        if suffix in {"jpg", "jpeg", "png", "webp"}:
            return "jpeg" if suffix == "jpg" else suffix
        return "jpeg"

    if "image/webp" in accept_header.lower():
        return "webp"

    suffix = path.suffix.lower().lstrip(".")
    if suffix in {"jpg", "jpeg", "png"}:
        return "jpeg" if suffix == "jpg" else suffix
    return "jpeg"


def _ensure_web_image_cache_root() -> Path:
    configured = APP_STATE.get("web_image_cache_root")
    if isinstance(configured, Path):
        configured.mkdir(parents=True, exist_ok=True)
        return configured

    output_root = APP_STATE.get("output_root")
    if isinstance(output_root, Path):
        cache_root = output_root / "compressed"
    else:
        cache_root = Path("/tmp") / "image2plant_compressed"

    cache_root.mkdir(parents=True, exist_ok=True)
    APP_STATE["web_image_cache_root"] = cache_root
    return cache_root


def _with_image_cache_headers(response, source_path: Path, output_path: Path):
    response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    try:
        src_stat = source_path.stat()
        out_stat = output_path.stat()
        src_bytes = int(src_stat.st_size)
        out_bytes = int(out_stat.st_size)
        response.headers["X-Source-Bytes"] = str(src_bytes)
        response.headers["X-Output-Bytes"] = str(out_bytes)
        if src_bytes > 0:
            ratio = out_bytes / float(src_bytes)
            response.headers["X-Compression-Ratio"] = f"{ratio:.4f}"
            response.headers["X-Savings-Percent"] = f"{(1.0 - ratio) * 100.0:.2f}"
    except Exception:
        pass
    return response


def _optimized_image_response(path: Path):
    if not path.exists():
        return jsonify({"error": "Image file missing."}), 404

    width = _parse_positive_int_arg("w")
    height = _parse_positive_int_arg("h")
    quality = _parse_quality_arg()
    output_format = _resolve_image_format(path)

    if width is None and height is None and output_format in {"jpeg", "png"}:
      suffix = path.suffix.lower().lstrip(".")
      if suffix == "jpg":
        suffix = "jpeg"
      if suffix == output_format:
        response = send_file(str(path), mimetype=_default_mime_for_path(path), conditional=True, max_age=31536000)
        return _with_image_cache_headers(response, path, path)

    try:
        source_stat = path.stat()
    except Exception:
        return jsonify({"error": "Image stat failed."}), 404

    cache_key = "|".join(
        [
            str(path.resolve()),
            str(source_stat.st_mtime_ns),
            str(width or 0),
            str(height or 0),
            str(quality),
            output_format,
        ]
    )
    cache_hash = hashlib.sha1(cache_key.encode("utf-8")).hexdigest()
    cache_root = _ensure_web_image_cache_root()
    cache_suffix = ".webp" if output_format == "webp" else (".png" if output_format == "png" else ".jpg")
    cached_path = cache_root / f"{cache_hash}{cache_suffix}"

    if not cached_path.exists():
        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
                if width is not None or height is not None:
                    src_w, src_h = img.size
                    if width is None and height is not None:
                        width = max(1, int(round(src_w * (height / max(1, src_h)))))
                    if height is None and width is not None:
                        height = max(1, int(round(src_h * (width / max(1, src_w)))))
                    target_size = (max(1, int(width or src_w)), max(1, int(height or src_h)))
                    # Use a faster resampling filter to reduce first-load transform latency.
                    img.thumbnail(target_size, Image.Resampling.BILINEAR)

                save_kwargs = {}
                pil_format = "JPEG"
                if output_format == "webp":
                    pil_format = "WEBP"
                    save_kwargs = {"quality": quality, "method": 6}
                elif output_format == "png":
                    pil_format = "PNG"
                    save_kwargs = {"optimize": True}
                else:
                    pil_format = "JPEG"
                    save_kwargs = {"quality": quality, "optimize": True, "progressive": True}

                img.save(cached_path, format=pil_format, **save_kwargs)
        except Exception:
            response = send_file(str(path), mimetype=_default_mime_for_path(path), conditional=True, max_age=31536000)
            return _with_image_cache_headers(response, path, path)

    response = send_file(str(cached_path), mimetype=_default_mime_for_path(cached_path), conditional=True, max_age=31536000)
    return _with_image_cache_headers(response, path, cached_path)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Helios Parameter Visualizer</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=Outfit:wght@400;700;800&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #f8f6f2;
      --panel: rgba(255, 255, 255, 0.85);
      --panel-strong: #ffffff;
      --text: #1a1f1b;
      --muted: #626e67;
      --accent: #2e5c43;
      --accent-2: #a67c52;
      --accent-soft: rgba(46, 92, 67, 0.08);
      --border: rgba(26, 31, 27, 0.08);
      --shadow-sm: 0 4px 12px rgba(0, 0, 0, 0.03);
      --shadow-md: 0 12px 34px rgba(0, 0, 0, 0.06);
      --shadow-lg: 0 24px 64px rgba(0, 0, 0, 0.10);
      --radius-sm: 12px;
      --radius-md: 20px;
      --radius-lg: 28px;
    }

    * { box-sizing: border-box; -webkit-font-smoothing: antialiased; }

    body {
      margin: 0;
      color: var(--text);
      background: 
        radial-gradient(circle at 0% 0%, rgba(46, 92, 67, 0.08) 0%, transparent 40%),
        radial-gradient(circle at 100% 0%, rgba(166, 124, 82, 0.06) 0%, transparent 35%),
        #f8f6f2;
      font-family: "Inter", -apple-system, sans-serif;
      line-height: 1.5;
      min-height: 100vh;
    }

    h1, h2, h3, .panel-title, .eyebrow {
      font-family: "Outfit", sans-serif;
    }

    .shell {
      max-width: 1800px;
      margin: 0 auto;
      padding: 32px;
    }

    .hero {
      display: grid;
      grid-template-columns: 1.1fr 0.9fr;
      gap: 20px;
      margin-bottom: 24px;
    }

    @media (max-width: 1024px) { .hero { grid-template-columns: 1fr; } }

    .title-card, .meta-card, .panel, .cache-card, .parameter-overlay {
      background: var(--panel);
      backdrop-filter: blur(20px);
      -webkit-backdrop-filter: blur(20px);
      border: 1px solid var(--border);
      box-shadow: var(--shadow-md);
      transition: box-shadow 0.3s ease, border-color 0.3s ease;
    }

    .title-card { padding: 32px 34px; border-radius: var(--radius-lg); }
    .meta-card { padding: 24px 28px; border-radius: var(--radius-lg); }

    .eyebrow {
      display: inline-flex;
      align-items: center;
      gap: 10px;
      font-size: 0.8rem;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      font-weight: 800;
      color: var(--accent-2);
      margin-bottom: 16px;
    }

    .eyebrow::before {
      content: "";
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--accent);
      box-shadow: 0 0 0 5px var(--accent-soft);
    }

    .linear-probe-table {
      overflow: auto;
      border-radius: 14px;
      border: 1px solid rgba(22, 32, 24, 0.08);
      background: rgba(255, 255, 255, 0.84);
    }

    .linear-probe-table table {
      width: 100%;
      border-collapse: collapse;
      min-width: 860px;
    }

    .linear-probe-table th,
    .linear-probe-table td {
      border-bottom: 1px solid rgba(22, 32, 24, 0.08);
      padding: 8px 10px;
      text-align: right;
      font-size: 0.86rem;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }

    .linear-probe-table th:first-child,
    .linear-probe-table td:first-child,
    .linear-probe-table th:nth-child(2),
    .linear-probe-table td:nth-child(2),
    .linear-probe-table th:nth-child(3),
    .linear-probe-table td:nth-child(3) {
      text-align: left;
    }

    .linear-probe-table thead th {
      background: rgba(233, 243, 236, 0.72);
      position: sticky;
      top: 0;
      z-index: 1;
    }

    .linear-probe-plots {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 12px;
    }

    @media (max-width: 640px) {
      .linear-probe-plots {
        grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      }
    }

    @media (max-width: 480px) {
      .linear-probe-plots {
        grid-template-columns: 1fr;
      }
    }

    .linear-probe-plots img {
      width: 100%;
      border-radius: 14px;
      border: 1px solid rgba(22, 32, 24, 0.1);
      background: #fff;
    }
    h1 {
      margin: 0;
      font-size: clamp(2rem, 3.8vw, 3.5rem);
      line-height: 1.02;
      letter-spacing: -0.04em;
    }

    .subtitle {
      margin: 10px 0 0;
      color: var(--muted);
      max-width: 68ch;
      font-size: 0.98rem;
      line-height: 1.55;
    }

    .meta-card {
      padding: 20px 22px;
    }

    .meta-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
    }

    @media (max-width: 640px) {
      .meta-grid {
        grid-template-columns: 1fr;
      }
    }

    .meta-item {
      padding: 12px 14px;
      border-radius: 16px;
      background: rgba(255, 255, 255, 0.7);
      border: 1px solid rgba(22, 32, 24, 0.08);
    }

    .meta-label {
      font-size: 0.74rem;
      text-transform: uppercase;
      letter-spacing: 0.12em;
      color: var(--muted);
      margin-bottom: 5px;
    }

    .meta-value {
      font-size: 0.95rem;
      font-weight: 600;
      word-break: break-word;
    }

    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin: 18px 0;
      align-items: center;
    }

    .actions select {
      appearance: none;
      border-radius: 999px;
      border: 1px solid var(--border);
      padding: 10px 38px 10px 18px;
      background: #fff url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='%23626e67' stroke-width='2.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E") no-repeat right 14px center;
      background-size: 14px;
      color: var(--text);
      font: inherit;
      font-size: 0.88rem;
      font-weight: 600;
      cursor: pointer;
      box-shadow: var(--shadow-sm);
      transition: border-color 0.2s, box-shadow 0.2s;
    }

    .actions select:hover {
      border-color: var(--accent);
      box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }

    #saliencyParamSelect {
      min-width: 200px;
    }

    @media (max-width: 480px) {
      .actions {
        gap: 8px;
      }

      .actions button {
        padding: 9px 12px;
        font-size: 0.9rem;
      }

      #saliencyParamSelect {
        margin-left: 0;
        width: 100%;
      }
    }

    button {
      appearance: none;
      border: 0;
      border-radius: 999px;
      padding: 12px 22px;
      font: inherit;
      font-size: 0.9rem;
      font-weight: 700;
      cursor: pointer;
      transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
    }

    button:hover {
      transform: translateY(-2px);
      box-shadow: var(--shadow-md);
    }

    button:active {
      transform: translateY(0);
    }

    .primary {
      background: linear-gradient(135deg, var(--accent), #1a3d2c);
      color: white;
      box-shadow: 0 8px 20px rgba(46, 92, 67, 0.25);
    }

    .primary:hover {
      box-shadow: 0 12px 28px rgba(46, 92, 67, 0.35);
    }

    .secondary {
      background: #fff;
      color: var(--text);
      border: 1px solid var(--border);
      box-shadow: var(--shadow-sm);
    }

    .secondary:hover {
      border-color: var(--accent);
      background: #fafafa;
    }

    .secondary.attention {
      background: linear-gradient(135deg, #c96a29, #9b3f14);
      color: #fff;
      border-color: rgba(123, 43, 12, 0.55);
      box-shadow: 0 14px 28px rgba(155, 63, 20, 0.28);
      animation: renderPulse 1.2s ease-in-out infinite;
    }

    @keyframes renderPulse {
      0%, 100% { transform: translateY(0); }
      50% { transform: translateY(-1px); }
    }

    .ghost {
      background: transparent;
      color: var(--muted);
      border: 1px dashed rgba(22, 32, 24, 0.16);
    }

    .layout {
      display: grid;
      grid-template-columns: 1fr;
      gap: 20px;
      align-items: start;
    }

    .bottom-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 20px;
      align-items: start;
    }

    #imageGridPanel {
      padding: 24px;
      border-radius: var(--radius-lg);
    }

    .panel {
      padding: 18px;
    }

    .panel-header {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 16px;
      flex-wrap: wrap;
    }

    .panel-title {
      font-size: 1.05rem;
      margin: 0;
    }

    .panel-note {
      color: var(--muted);
      font-size: 0.88rem;
    }

    .section-heading {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 12px;
      flex-wrap: wrap;
    }

    .panel-tools {
      display: inline-flex;
      align-items: center;
      gap: 8px;
    }

    .collapse-toggle {
      padding: 8px 12px;
      border-radius: 999px;
      border: 1px solid rgba(22, 32, 24, 0.12);
      background: rgba(255, 255, 255, 0.82);
      color: var(--text);
      font-weight: 700;
      font-size: 0.82rem;
    }

    .collapsible-body.collapsed {
      display: none;
    }

    .collapsed .collapse-toggle {
      opacity: 0.82;
    }

    .filter-summary {
      margin-left: auto;
      color: var(--muted);
      font-size: 0.86rem;
      font-weight: 700;
    }

    .mini-toggle {
      padding: 8px 12px;
      border-radius: 999px;
      border: 1px solid rgba(22, 32, 24, 0.12);
      background: rgba(255, 255, 255, 0.82);
      color: var(--text);
      font-weight: 700;
      font-size: 0.82rem;
    }

    .candidate-grid {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      padding: 8px 0 4px;
      align-items: flex-start;
    }

    .candidate-card {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 10px 12px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.78);
      border: 1px solid rgba(22, 32, 24, 0.10);
      color: var(--text);
      font-size: 0.88rem;
      font-weight: 700;
      cursor: grab;
      user-select: none;
    }

    .candidate-card.disabled {
      opacity: 0.45;
      cursor: not-allowed;
    }

    .candidate-card .hint {
      color: var(--muted);
      font-size: 0.75rem;
      font-weight: 600;
    }

    .candidate-card.dragging,
    .param-card.dragging {
      opacity: 0.55;
    }

    .drop-zone-active {
      border-radius: 18px;
      border: 1px dashed rgba(47, 107, 72, 0.25);
      padding: 6px;
      background: rgba(255, 255, 255, 0.38);
    }

    .drop-zone-active.drag-over {
      border-color: rgba(47, 107, 72, 0.55);
      background: rgba(233, 243, 236, 0.72);
    }

    .param-list {
      display: grid;
      gap: 14px;
      max-height: none;
      overflow: visible;
      padding-right: 4px;
    }

    .param-card {
      padding: 14px;
      border-radius: 18px;
      background: rgba(255, 255, 255, 0.78);
      border: 1px solid rgba(22, 32, 24, 0.09);
    }

    .param-top {
      display: flex;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 8px;
      align-items: center;
      flex-wrap: wrap;
    }

    .param-name {
      font-weight: 800;
      font-size: 0.98rem;
    }

    .param-value {
      font-variant-numeric: tabular-nums;
      color: var(--accent);
      font-weight: 800;
    }

    .param-help {
      color: var(--muted);
      font-size: 0.84rem;
      margin-bottom: 10px;
      line-height: 1.4;
    }

    .lock-row {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 10px;
      color: var(--muted);
      font-size: 0.84rem;
      user-select: none;
    }

    .lock-row input[type="checkbox"] {
      width: 16px;
      height: 16px;
      accent-color: var(--accent);
    }

    .param-card.locked {
      border-color: rgba(47, 107, 72, 0.34);
      background: rgba(233, 243, 236, 0.82);
    }

    .range-row {
      display: grid;
      grid-template-columns: 1fr 92px;
      gap: 10px;
      align-items: center;
    }

    @media (max-width: 480px) {
      .range-row {
        grid-template-columns: 1fr 80px;
        gap: 8px;
      }
    }

    .slider-wrap {
      display: grid;
      gap: 8px;
    }

    .tick-strip {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
      color: var(--muted);
      font-size: 0.74rem;
      line-height: 1.1;
      font-variant-numeric: tabular-nums;
      user-select: none;
    }

    .tick-strip span {
      position: relative;
      white-space: nowrap;
    }

    .tick-strip span::before {
      content: "";
      position: absolute;
      top: -8px;
      left: 50%;
      transform: translateX(-50%);
      width: 1px;
      height: 6px;
      background: rgba(22, 32, 24, 0.25);
    }

    .tick-strip .tick-empty {
      color: rgba(91, 106, 98, 0.65);
      font-style: italic;
    }

    input[type="range"] {
      width: 100%;
      accent-color: var(--accent);
    }

    input[type="number"] {
      width: 100%;
      padding: 9px 10px;
      border-radius: 12px;
      border: 1px solid rgba(22, 32, 24, 0.14);
      background: white;
      font: inherit;
      font-variant-numeric: tabular-nums;
    }

    input[type="number"]:focus, input[type="range"]:focus {
      outline: 2px solid rgba(47, 107, 72, 0.22);
      outline-offset: 2px;
    }

    .preview-panel {
      display: grid;
      gap: 14px;
    }

    .analysis-grid-layout {
      display: grid;
      grid-template-columns: 1fr;
      gap: 20px;
      align-items: start;
    }

    @media (max-width: 1200px) {
      .analysis-grid-layout { grid-template-columns: 1fr; }
    }

    .analysis-grid-layout .section {
      margin-top: 0;
      height: 100%;
    }

    /* Hover preview card */
    .hover-preview-card {
      position: fixed;
      z-index: 500;
      width: 420px;
      background: rgba(255, 255, 255, 0.96);
      backdrop-filter: blur(24px);
      -webkit-backdrop-filter: blur(24px);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-lg);
      pointer-events: none;
      opacity: 0;
      transform: scale(0.97) translateY(6px);
      transition: opacity 0.18s ease, transform 0.18s ease;
      overflow: hidden;
    }

    .hover-preview-card.visible {
      opacity: 1;
      transform: scale(1) translateY(0);
      pointer-events: auto;
    }

    .hover-preview-toolbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 12px 16px 10px;
      border-bottom: 1px solid var(--border);
      flex-wrap: wrap;
    }

    .hover-preview-name {
      font-size: 0.8rem;
      font-weight: 700;
      color: var(--muted);
      max-width: 160px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .hover-preview-mode-btns {
      display: flex;
      gap: 6px;
      align-items: center;
      flex-wrap: wrap;
    }

    .hover-mode-btn {
      padding: 6px 14px !important;
      font-size: 0.78rem !important;
      font-weight: 700;
      border-radius: 999px;
      border: 1px solid var(--border) !important;
      background: #fff !important;
      color: var(--muted) !important;
      cursor: pointer;
      transition: all 0.18s ease;
      box-shadow: none !important;
    }

    .hover-mode-btn.active {
      background: var(--accent) !important;
      color: #fff !important;
      border-color: var(--accent) !important;
    }

    .hover-saliency-select {
      appearance: none;
      padding: 5px 28px 5px 10px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: #fff url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%23626e67' stroke-width='2.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E") no-repeat right 10px center;
      background-size: 12px;
      font-size: 0.76rem;
      font-weight: 600;
      color: var(--text);
      cursor: pointer;
    }

    .hover-preview-img-wrap {
      width: 100%;
      aspect-ratio: 1;
      overflow: hidden;
      background: #f4f2ee;
      display: flex;
      align-items: center;
      justify-content: center;
    }

    .hover-preview-img-wrap img {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }

    .hover-preview-dist {
      padding: 10px 16px;
      font-size: 0.8rem;
      color: var(--muted);
      font-weight: 600;
      font-variant-numeric: tabular-nums;
    }

    .overlay-eye-btn {
      position: fixed;
      right: 18px;
      bottom: 18px;
      min-height: 38px;
      padding: 8px 12px;
      border-radius: 999px;
      border: 1px solid rgba(22, 32, 24, 0.16);
      background: rgba(255, 255, 255, 0.92);
      color: var(--text);
      font-size: 0.9rem;
      font-weight: 700;
      line-height: 1;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      z-index: 45;
      box-shadow: 0 8px 22px rgba(20, 28, 21, 0.15);
    }

    .overlay-eye-icon {
      font-size: 1.05rem;
      line-height: 1;
    }

    .overlay-eye-label {
      white-space: nowrap;
      font-size: 0.84rem;
      letter-spacing: 0.01em;
    }

    .parameter-overlay {
      position: fixed;
      right: 24px;
      bottom: 74px;
      top: auto;
      width: min(400px, calc(100% - 48px));
      max-height: calc(100vh - 160px);
      overflow: auto;
      z-index: 100;
      padding: 22px;
      border-radius: var(--radius-lg);
      background: rgba(255, 255, 255, 0.92);
      backdrop-filter: blur(24px);
      box-shadow: var(--shadow-lg);
    }
    
    .parameter-overlay .section-heading {
      margin-top: 24px;
    }
    
    .parameter-overlay .section-heading:first-child {
      margin-top: 0;
    }

    .parameter-overlay.hidden {
      display: none;
    }

    .parameter-overlay .param-list {
      max-height: none;
      overflow: visible;
      padding-right: 0;
    }

    .parameter-overlay .candidate-grid {
      padding-top: 4px;
    }

    .parameter-overlay .section-heading {
      margin-bottom: 10px;
    }

    @media (max-width: 860px) {
      .parameter-overlay {
        width: min(420px, calc(100% - 24px));
        right: 12px;
        top: 12px;
        max-height: calc(100vh - 74px);
      }

      .overlay-eye-btn {
        bottom: 12px;
        right: 12px;
        left: auto;
      }
    }

    .preview-frame {
      border-radius: 22px;
      border: 1px solid rgba(22, 32, 24, 0.10);
      background: linear-gradient(180deg, rgba(255,255,255,0.95), rgba(246,240,231,0.95));
      overflow: hidden;
      min-height: 520px;
      display: grid;
      place-items: center;
    }

    .preview-frame img {
      display: block;
      max-width: 100%;
      max-height: 820px;
      object-fit: contain;
    }

    .placeholder {
      text-align: center;
      color: var(--muted);
      padding: 34px;
      line-height: 1.6;
    }

    .status-bar {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }

    @media (max-width: 768px) {
      .status-bar {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
    }

    @media (max-width: 480px) {
      .status-bar {
        grid-template-columns: 1fr;
      }
    }

    .status-item {
      padding: 16px;
      border-radius: var(--radius-md);
      background: rgba(255, 255, 255, 0.6);
      border: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      gap: 4px;
    }

    .status-label {
      font-size: 0.68rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      font-weight: 800;
      color: var(--muted);
    }

    .status-value {
      font-size: 1rem;
      font-weight: 700;
      color: var(--accent);
      word-break: break-all;
    }

    .cache-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
      gap: 12px;
    }

    @media (max-width: 640px) {
      .cache-grid {
        grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
      }
    }

    @media (max-width: 480px) {
      .cache-grid {
        grid-template-columns: repeat(auto-fill, minmax(140px, 1fr));
      }
    }

    .cache-card {
      padding: 18px;
      cursor: pointer;
      background: var(--panel);
      border-radius: var(--radius-md);
      border: 1px solid var(--border);
      transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }

    .cache-card:hover {
      transform: translateY(-4px);
      box-shadow: var(--shadow-lg);
      border-color: var(--accent);
    }

    .cache-card.active {
      border-color: var(--accent);
      background: var(--panel-strong);
      box-shadow: 0 0 0 2px var(--accent-soft);
    }
    
    .cache-card .thumb {
      width: 100%;
      aspect-ratio: 1;
      border-radius: var(--radius-sm);
      overflow: hidden;
      margin-bottom: 14px;
      background: var(--accent-soft);
    }

    .cache-card img {
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
    }

    .cache-title {
      font-weight: 800;
      margin-bottom: 4px;
    }

    .cache-meta {
      color: var(--muted);
      font-size: 0.84rem;
      line-height: 1.35;
      word-break: break-word;
    }

    .bivar-controls {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      margin-bottom: 8px;
      justify-content: flex-start;
    }

    .bivar-control-group {
      margin-bottom: 8px;
    }

    .bivar-control-label {
      color: var(--muted);
      font-size: 0.78rem;
      font-weight: 700;
      letter-spacing: 0.02em;
      margin: 2px 0 6px;
      text-transform: none;
    }

    .bivar-controls select {
      border-radius: 999px;
      border: 1px solid rgba(22, 32, 24, 0.12);
      padding: 8px 12px;
      background: #fff;
      color: var(--text);
      font: inherit;
    }

    #pairwisePairSelect {
      min-width: 240px;
    }

    .bivar-meta {
      color: var(--muted);
      font-size: 0.85rem;
      margin-bottom: 10px;
    }

    .bivar-wrap {
      overflow: auto;
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      background: rgba(255,255,255,0.6);
      max-height: 800px;
      width: 100%;
    }

    .bivar-grid-shell {
      display: grid;
      gap: 10px;
      padding: 10px;
    }

    .bivar-axis-top {
      font-size: 0.82rem;
      color: var(--muted);
      font-weight: 700;
      text-align: center;
    }

    .bivar-table-shell {
      display: grid;
      grid-template-columns: 28px 1fr;
      gap: 8px;
      align-items: stretch;
    }

    .bivar-axis-left {
      display: flex;
      align-items: center;
      justify-content: center;
      color: var(--muted);
      font-size: 0.78rem;
      font-weight: 700;
      transform: rotate(-90deg);
      white-space: nowrap;
    }

    .pairwise-table {
      display: grid;
      gap: 8px;
      max-height: 380px;
      overflow: auto;
      padding-right: 4px;
    }

    .pairwise-row {
      display: grid;
      grid-template-columns: minmax(0, 1.1fr) minmax(0, 0.6fr) minmax(0, 0.6fr) minmax(0, 0.6fr);
      gap: 8px;
      align-items: center;
      padding: 10px 12px;
      min-width: 540px;
      border-radius: 14px;
      background: rgba(255, 255, 255, 0.82);
      border: 1px solid rgba(22, 32, 24, 0.08);
      cursor: pointer;
    }

    .pairwise-row:hover {
      border-color: rgba(47, 107, 72, 0.22);
      background: rgba(233, 243, 236, 0.82);
    }

    .pairwise-row.is-selected {
      border-color: rgba(47, 107, 72, 0.38);
      background: rgba(225, 238, 230, 0.95);
    }

    .pairwise-row-head {
      display: grid;
      grid-template-columns: minmax(0, 1.1fr) minmax(0, 0.6fr) minmax(0, 0.6fr) minmax(0, 0.6fr);
      gap: 8px;
      min-width: 540px;
      padding: 0 12px 4px;
      color: var(--muted);
      font-size: 0.76rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }

    .pairwise-row .pair-name { font-weight: 800; }
    .pairwise-row .pair-value {
      font-variant-numeric: tabular-nums;
      text-align: right;
    }

    .pairwise-grid-panel {
      margin-top: 14px;
      padding: 12px;
      border-radius: 16px;
      background: rgba(248, 245, 239, 0.7);
      border: 1px solid rgba(22, 32, 24, 0.08);
      overflow-x: auto;
    }

    .pairwise-grid-title {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 10px;
      font-size: 0.82rem;
      color: var(--muted);
      font-weight: 700;
    }

    .pairwise-grid-title strong {
      color: var(--text);
      font-size: 0.92rem;
    }

    .pairwise-grid-table {
      border-collapse: collapse;
      width: max-content;
      min-width: 100%;
    }

    .pairwise-grid-table th,
    .pairwise-grid-table td {
      border: 1px solid rgba(22, 32, 24, 0.08);
      padding: 7px 8px;
      text-align: center;
      vertical-align: middle;
      font-size: 0.76rem;
      white-space: nowrap;
    }

    .pairwise-grid-table thead th {
      position: sticky;
      top: 0;
      background: #f8f5ef;
      z-index: 1;
    }

    .pairwise-grid-row-label {
      position: sticky;
      left: 0;
      background: #f8f5ef;
      z-index: 1;
      font-weight: 700;
    }

    .pairwise-grid-cell {
      font-variant-numeric: tabular-nums;
      min-width: 68px;
      transition: background-color 0.15s ease, color 0.15s ease;
    }

    .bivar-grid-shell {
      display: grid;
      gap: 16px;
      width: max-content;
      min-width: 100%;
    }

    .bivar-grid-head {
      display: grid;
      grid-template-columns: 84px repeat(var(--bivar-cols, 1), 120px);
      gap: 16px;
      align-items: center;
      position: sticky;
      top: 0;
      z-index: 1;
      background: #f8f5ef;
      padding-bottom: 4px;
    }

    .bivar-grid-head-spacer {
      height: 1px;
    }

    .bivar-grid-head-label,
    .bivar-row-label {
      color: var(--muted);
      font-size: 0.76rem;
      font-weight: 700;
      text-align: center;
      white-space: nowrap;
    }

    .bivar-grid-row {
      display: grid;
      grid-template-columns: 84px repeat(var(--bivar-cols, 1), 120px);
      gap: 16px;
      align-items: center;
    }

    .bivar-row-label {
      position: sticky;
      left: 0;
      z-index: 1;
      background: #f8f5ef;
      padding: 8px 6px;
    }

    .bivar-cell {
      width: 120px;
      height: 120px;
      border-radius: 16px;
      overflow: hidden;
      border: 1px solid var(--border);
      background: rgba(255, 255, 255, 0.9);
      display: grid;
      place-items: center;
      position: relative;
      transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    .bivar-cell:hover {
      transform: scale(1.04);
      z-index: 2;
      box-shadow: var(--shadow-md);
      border-color: var(--accent);
    }

    .bivar-cell-image {
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
      cursor: pointer;
    }

    .bivar-cell-distance {
      position: absolute;
      left: 0;
      right: 0;
      bottom: 0;
      font-size: 0.65rem;
      font-weight: 800;
      line-height: 1;
      text-align: center;
      padding: 4px 3px;
      background: linear-gradient(180deg, rgba(16, 22, 17, 0.0), rgba(16, 22, 17, 0.72));
      text-shadow: 0 1px 2px rgba(0, 0, 0, 0.55);
      pointer-events: none;
    }

    .bivar-cell-empty {
      color: var(--muted);
      font-size: 0.72rem;
      line-height: 1.1;
      text-align: center;
      padding: 8px;
    }

    .section {
      margin-top: 18px;
    }

    .section h2 {
      margin: 0 0 10px;
      font-size: 1.05rem;
    }

    .footer-note {
      margin-top: 18px;
      color: var(--muted);
      font-size: 0.87rem;
      line-height: 1.5;
    }

    .render-overlay {
      position: fixed;
      inset: 0;
      display: none;
      align-items: center;
      justify-content: center;
      padding: 24px;
      background: rgba(8, 12, 9, 0.52);
      backdrop-filter: blur(8px);
      z-index: 50;
    }

    .render-overlay.visible {
      display: flex;
    }

    .render-overlay-card {
      width: min(760px, 100%);
      border-radius: 24px;
      background: rgba(255, 255, 255, 0.96);
      box-shadow: 0 24px 70px rgba(0, 0, 0, 0.28);
      border: 1px solid rgba(22, 32, 24, 0.10);
      padding: 20px;
    }

    .render-overlay-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 12px;
    }

    .render-title {
      margin: 0;
      font-size: 1.1rem;
    }

    .render-status {
      color: var(--muted);
      font-size: 0.9rem;
      margin-bottom: 12px;
    }

    .progress-shell {
      width: 100%;
      height: 12px;
      border-radius: 999px;
      background: rgba(22, 32, 24, 0.08);
      overflow: hidden;
    }

    .progress-bar {
      height: 100%;
      width: 0%;
      border-radius: inherit;
      background: linear-gradient(90deg, var(--accent), #6f9f79);
      transition: width 120ms linear;
    }

    .render-log {
      margin: 14px 0 0;
      padding: 14px;
      border-radius: 16px;
      background: rgba(22, 32, 24, 0.04);
      max-height: 220px;
      overflow: auto;
      font-size: 0.82rem;
      line-height: 1.5;
      white-space: pre-wrap;
    }

    @media (max-width: 1100px) {
      .hero, .layout { grid-template-columns: 1fr; }
      .analysis-grid-layout { grid-template-columns: 1fr; }
      .status-bar { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .param-list { max-height: none; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <div class="hero">
      <div class="title-card">
        <div class="eyebrow">Helios parameter explorer</div>
        <h1>Visualize how each parameter shifts the rendered plant scene.</h1>
        <p class="subtitle">
          Move sliders to inspect the parameter space, load the closest cached sample from
          OUTPUT_ROOT, or render a fresh image directly with Helios when you need a new combination.
        </p>
      </div>
      <div class="meta-card">
        <div class="meta-grid">
          <div class="meta-item">
            <div class="meta-label">Config source</div>
            <div class="meta-value" id="configSource">{{ initial_state.config_path }}</div>
          </div>
          <div class="meta-item">
            <div class="meta-label">Output root</div>
            <div class="meta-value" id="outputRoot">{{ initial_state.output_root }}</div>
          </div>
          <div class="meta-item">
            <div class="meta-label">Helios executable</div>
            <div class="meta-value" id="heliosExe">{{ initial_state.executable }}</div>
          </div>
          <div class="meta-item">
            <div class="meta-label">Cache records</div>
            <div class="meta-value" id="cacheCount">{{ initial_state.cache_count }}</div>
          </div>
        </div>
      </div>
    </div>

    <button class="overlay-eye-btn" id="toggleOverlayBtn" type="button" title="Show or hide slider overlay" aria-label="Show or hide slider overlay" aria-pressed="true"><span class="overlay-eye-icon">&#128065;</span><span class="overlay-eye-label">Show parameters</span></button>

    <div class="parameter-overlay" id="parametersOverlay">
      <div class="section-heading">
        <div>
          <h2 class="panel-title">Controls</h2>
          <div class="panel-note">Global and view actions.</div>
        </div>
      </div>
      <div class="actions" style="margin: 4px 0 16px;">
        <button class="primary" id="previewBtn">Load cached preview</button>
        <button class="secondary" id="resetBtn">Reset to medians</button>
        <button class="ghost" id="refreshBtn">Refresh cache index</button>
      </div>

      <!-- Hidden elements kept for JS compatibility -->
      <select id="previewResolutionSelect" aria-label="Preview resolution" style="display:none"></select>
      <select id="saliencyParamSelect" style="display:none"></select>
      <button id="viewOriginalBtn" type="button" style="display:none">Original</button>
      <button id="viewDinoBtn" type="button" style="display:none">DINO Saliency</button>
      <button id="viewQwenBtn" type="button" style="display:none">Qwen Saliency</button>

      <div class="section-heading">
        <div>
          <h2 class="panel-title">Parameters</h2>
          <div class="panel-note">Compact slider panel over preview.</div>
        </div>
        <div class="panel-tools">
          <button class="secondary" id="renderBtn" type="button">Render with Helios</button>
        </div>
      </div>
      <div>
        <div class="section-heading" style="margin-top: 6px;">
          <div>
            <h2 class="panel-title" style="font-size: 0.95rem;">Candidates</h2>
            <div class="panel-note">All numeric parameters discovered from the debug config.</div>
          </div>
        </div>
        <div class="candidate-grid" id="candidateList">
          {% for spec in initial_inactive_specs %}
          <div class="candidate-card" data-param-name="{{ spec.name }}">
            <span>{{ spec.name }}</span>
            <span class="hint">click to enable</span>
          </div>
          {% endfor %}
          {% if not initial_inactive_specs %}
          <div class="placeholder" style="padding: 16px 0">All parameters are currently enabled.</div>
          {% endif %}
        </div>
        <div class="section-heading" style="margin-top: 18px;">
          <div>
            <h2 class="panel-title" style="font-size: 0.95rem;">Enabled parameters</h2>
            <div class="panel-note">Enabled parameters. Each parameter can be fixed to its median.</div>
          </div>
        </div>
        <div class="param-list" id="paramList">
          {% for spec in initial_active_specs %}
          <div class="param-card" data-param-name="{{ spec.name }}">
            <div class="param-top">
              <div class="param-name">{{ spec.name }}</div>
              <div class="param-value">{{ '%.4f'|format(spec.default) }}</div>
            </div>
            <div class="param-help">{{ spec.min }} to {{ spec.max }} • step {{ spec.step }}</div>
          </div>
          {% endfor %}
          {% if not initial_active_specs %}
          <div class="placeholder" style="padding: 16px 0">Click a candidate above to enable it.</div>
          {% endif %}
        </div>
      </div>
    </div>

    <div class="layout">
      <!-- Image Grid at the top -->
      <div class="panel section" id="imageGridPanel">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">Image Grid</h2>
            <div class="panel-note">Hover over any cell to preview. X/Y grid uses cached renders, and text color encodes embedding distance magnitude.</div>
          </div>
          <div class="panel-tools">
            <button class="collapse-toggle" id="toggleHoverPreviewBtn" type="button" title="Toggle hover preview">👁 Hover: ON</button>
          </div>
        </div>
        <div class="bivar-control-group">
          <div class="bivar-control-label">X | Y | X * Y</div>
          <div class="bivar-controls">
            <select id="bivarXSelect" aria-label="X axis parameter"></select>
            <select id="bivarYSelect" aria-label="Y axis parameter"></select>
            <select id="pairwisePairSelect" aria-label="Pair selection"></select>
          </div>
        </div>
        <div class="bivar-control-group">
          <div class="bivar-control-label">embedding model | type</div>
          <div class="bivar-controls">
            <select id="pairwiseModelSelect" aria-label="Interaction model"></select>
            <select id="pairwiseLayerSelect" aria-label="Interaction layer"></select>
          </div>
        </div>
        <div class="panel-note" id="bivarLoadHint" style="margin-top: 6px;"></div>
        <div class="bivar-meta" id="pairwiseMeta">dinov2 / embedding • 0 pairs</div>
        <div class="bivar-meta" id="bivarMeta">Select X/Y parameters and load the image grid.</div>
        <div class="bivar-wrap">
          <div id="bivarGrid" class="placeholder" style="padding: 18px;">No grid loaded yet.</div>
        </div>
      </div>

      <!-- Status + Dataset + Linear Probe -->
      <div class="bottom-grid">
        <div class="panel">
          <div class="panel-header">
            <div>
              <h2 class="panel-title">Current status</h2>
              <div class="panel-note">Nearest cached record and render details.</div>
            </div>
          </div>
          <div class="status-bar">
            <div class="status-item">
              <div class="status-label">Mode</div>
              <div class="status-value" id="statusMode">idle</div>
            </div>
            <div class="status-item">
              <div class="status-label">Best match</div>
              <div class="status-value" id="statusMatch">none</div>
            </div>
            <div class="status-item">
              <div class="status-label">Distance</div>
              <div class="status-value" id="statusDistance">n/a</div>
            </div>
            <div class="status-item">
              <div class="status-label">Render output</div>
              <div class="status-value" id="statusRender">n/a</div>
            </div>
          </div>
          <div class="footer-note" id="statusSummary"></div>
        </div>

        <div class="panel section">
          <div class="panel-header">
            <div>
              <h2 class="panel-title">Linear Probe Metrics (R² / RMSE)</h2>
              <div class="panel-note">Cross-validated summary table and publication-ready plots from analysis artifacts.</div>
            </div>
          </div>
          <div class="bivar-meta" id="linearProbeMeta">Load analysis to see linear probe metrics.</div>
          <div id="linearProbeTable" class="linear-probe-table" style="margin-top: 10px;"></div>
          <div id="linearProbePlots" class="linear-probe-plots" style="margin-top: 12px;"></div>
          <div id="embeddingSidecarList" style="margin-top: 12px;"></div>
        </div>

        <div class="panel section">
          <div class="panel-header">
            <div>
              <h2 class="panel-title">Dataset</h2>
              <div class="panel-note">Click any record to restore its exact values and preview its image.</div>
            </div>
            <div class="panel-tools">
              <div class="filter-summary" id="cacheFilterSummary">0 / 0 visible</div>
              <button class="collapse-toggle" id="toggleCacheBtn" type="button">Collapse</button>
            </div>
          </div>
          <div class="collapsible-body" id="cacheBody">
            <div class="cache-grid" id="cacheGrid"></div>
          </div>
        </div>
      </div>
    </div>

    <!-- Hidden previewFrame kept for JS compatibility -->
    <div id="previewFrame" style="display:none"></div>
    <div id="previewNote" style="display:none"></div>

  </div><!-- /.shell -->

  <div class="render-overlay" id="renderOverlay" aria-hidden="true">
    <div class="render-overlay-card">
      <div class="render-overlay-top">
        <h2 class="render-title">Rendering with Helios</h2>
        <div class="meta-value" id="renderPercent">0%</div>
      </div>
      <div class="render-status" id="renderStatus">Waiting to start.</div>
      <div class="progress-shell"><div class="progress-bar" id="renderProgressBar"></div></div>
      <pre class="render-log" id="renderLog">No output yet.</pre>
    </div>
  </div>

  <!-- Hover preview card -->
  <div id="hoverPreviewCard" class="hover-preview-card" aria-hidden="true">
    <div class="hover-preview-toolbar">
      <div class="hover-preview-name" id="hoverPreviewName"></div>
      <div class="hover-preview-mode-btns">
        <button class="hover-mode-btn active" data-mode="original" id="hoverBtnOriginal">Original</button>
        <button class="hover-mode-btn" data-mode="dino" id="hoverBtnDino">DINO</button>
        <button class="hover-mode-btn" data-mode="qwen" id="hoverBtnQwen">Qwen</button>
        <select id="hoverSaliencyParamSelect" class="hover-saliency-select"></select>
      </div>
    </div>
    <div class="hover-preview-img-wrap">
      <img id="hoverPreviewImg" src="" alt="hover preview" />
    </div>
    <div class="hover-preview-dist" id="hoverPreviewDist"></div>
  </div>

  <script>
    window.__INITIAL_STATE__ = {{ initial_state | tojson }};
  </script>

  <script>
    const INITIAL_STATE = window.__INITIAL_STATE__ || {};

    const DEFAULT_ACTIVE_PARAMETER_NAMES = [
      'DAP',
      'Sun Elevation',
      'Sun Azimuth',
      'Leaf Layers',
      'Chlorophyll',
      'Leaf Pitch',
    ];

    const PREVIEW_RESOLUTION_PRESETS = {
      fast: { label: 'Preview 640', maxWidth: 640, quality: 52 },
      balanced: { label: 'Preview 896', maxWidth: 896, quality: 62 },
      detail: { label: 'Preview 1280', maxWidth: 1280, quality: 74 },
      original: { label: 'Original size', maxWidth: 4096, quality: 82 },
    };

    const appState = {
      allSpecs: [],
      specs: [],
      values: {},
      lastManualValues: {},
      fixed: {},
      cachedTicksByParam: {},
      allowedTicksByParam: {},
      activeParamNames: [],
      renderJobId: null,
      renderPollTimer: null,
      cacheRecords: [],
      cacheCardById: {},
      cacheIndexBySpecValue: {},
      activeRecordId: null,
      analysis: { qwen: {}, dino: {}, interaction_effect: {}, embeddings: {}, artifacts: {}, report_path: null },
      previewMode: 'original',
      selectedSaliencyParam: null,
      selectedInteractionModel: null,
      selectedInteractionLayer: null,
      selectedPairKey: null,
      bivarXParam: null,
      bivarYParam: null,
      bivarReferenceRecordId: null,
      previewBaseUrl: null,
      previewBaseAlt: null,
      previewTimer: null,
      previewResolution: 'balanced',
      bivarTimer: null,
      currentPreviewUrl: null,
      filterTimer: null,
      overlayVisible: true,
      collapsedSections: { cache: true },
    };

    const elements = {
      configSource: document.getElementById('configSource'),
      outputRoot: document.getElementById('outputRoot'),
      heliosExe: document.getElementById('heliosExe'),
      cacheCount: document.getElementById('cacheCount'),
      paramList: document.getElementById('paramList'),
      previewFrame: document.getElementById('previewFrame'),
      previewNote: document.getElementById('previewNote'),
      statusMode: document.getElementById('statusMode'),
      statusMatch: document.getElementById('statusMatch'),
      statusDistance: document.getElementById('statusDistance'),
      statusRender: document.getElementById('statusRender'),
      statusSummary: document.getElementById('statusSummary'),
      cacheGrid: document.getElementById('cacheGrid'),
      viewOriginalBtn: document.getElementById('viewOriginalBtn'),
      viewDinoBtn: document.getElementById('viewDinoBtn'),
      viewQwenBtn: document.getElementById('viewQwenBtn'),
      previewResolutionSelect: document.getElementById('previewResolutionSelect'),
      saliencyParamSelect: document.getElementById('saliencyParamSelect'),
      pairwiseModelSelect: document.getElementById('pairwiseModelSelect'),
      pairwiseLayerSelect: document.getElementById('pairwiseLayerSelect'),
      pairwisePairSelect: document.getElementById('pairwisePairSelect'),
      pairwiseMeta: document.getElementById('pairwiseMeta'),
      linearProbeMeta: document.getElementById('linearProbeMeta'),
      linearProbeTable: document.getElementById('linearProbeTable'),
      linearProbePlots: document.getElementById('linearProbePlots'),
      embeddingSidecarList: document.getElementById('embeddingSidecarList'),
      bivarXSelect: document.getElementById('bivarXSelect'),
      bivarYSelect: document.getElementById('bivarYSelect'),
      bivarLoadHint: document.getElementById('bivarLoadHint'),
      bivarGrid: document.getElementById('bivarGrid'),
      bivarMeta: document.getElementById('bivarMeta'),
      cacheFilterSummary: document.getElementById('cacheFilterSummary'),
      candidateList: document.getElementById('candidateList'),
      parametersOverlay: document.getElementById('parametersOverlay'),
      cacheBody: document.getElementById('cacheBody'),
      toggleOverlayBtn: document.getElementById('toggleOverlayBtn'),
      toggleCacheBtn: document.getElementById('toggleCacheBtn'),
      previewBtn: document.getElementById('previewBtn'),
      renderBtn: document.getElementById('renderBtn'),
      resetBtn: document.getElementById('resetBtn'),
      refreshBtn: document.getElementById('refreshBtn'),
      renderOverlay: document.getElementById('renderOverlay'),
      renderPercent: document.getElementById('renderPercent'),
      renderStatus: document.getElementById('renderStatus'),
      renderProgressBar: document.getElementById('renderProgressBar'),
      renderLog: document.getElementById('renderLog'),
    };

    function formatValue(value, precision) {
      if (Number.isInteger(value)) {
        return String(value);
      }
      return Number(value).toFixed(Math.min(precision, 5));
    }

    function toDomId(value) {
      return String(value).replace(/[^a-zA-Z0-9_-]+/g, '_');
    }

    const UI_STATE_KEY = 'visualize_parameters_ui_state_v3';

    function loadUiState() {
      try {
        const raw = window.localStorage.getItem(UI_STATE_KEY);
        return raw ? JSON.parse(raw) : {};
      } catch (error) {
        return {};
      }
    }

    function saveUiState() {
      try {
        window.localStorage.setItem(UI_STATE_KEY, JSON.stringify({
          activeParamNames: appState.activeParamNames,
          fixed: appState.fixed,
          lastManualValues: appState.lastManualValues,
          previewResolution: appState.previewResolution,
          overlayVisible: appState.overlayVisible,
          collapsedSections: appState.collapsedSections,
        }));
      } catch (error) {
        // Ignore storage failures in private or restricted browsing modes.
      }
    }

    function isPlainObject(value) {
      return value !== null && typeof value === 'object' && !Array.isArray(value);
    }

    function escapeHtml(value) {
      return String(value)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
    }

    function optimizedImageUrl(url, options = {}) {
      if (!url) {
        return url;
      }
      const params = new URLSearchParams();
      if (Number.isFinite(options.w) && options.w > 0) {
        params.set('w', String(Math.round(options.w)));
      }
      if (Number.isFinite(options.h) && options.h > 0) {
        params.set('h', String(Math.round(options.h)));
      }
      if (options.fmt) {
        params.set('fmt', String(options.fmt));
      }
      if (Number.isFinite(options.q) && options.q > 0) {
        params.set('q', String(Math.round(options.q)));
      }
      const query = params.toString();
      if (!query) {
        return url;
      }
      return url.includes('?') ? `${url}&${query}` : `${url}?${query}`;
    }

    function previewRequestWidth() {
      const frameWidth = elements.previewFrame ? Number(elements.previewFrame.clientWidth || 0) : 0;
      const viewportWidth = Number(window.innerWidth || 0);
      const baseWidth = frameWidth > 0 ? frameWidth : Math.max(640, Math.min(960, viewportWidth - 380));
      const dpr = Math.max(1, Math.min(2, Number(window.devicePixelRatio || 1)));
      return Math.max(640, Math.min(1280, Math.round(baseWidth * dpr)));
    }

    function loadPreviewResolution() {
      const savedState = loadUiState();
      const selected = savedState.previewResolution;
      if (selected && PREVIEW_RESOLUTION_PRESETS[selected]) {
        return selected;
      }
      return 'balanced';
    }

    function setupPreviewResolutionSelect() {
      if (!elements.previewResolutionSelect) {
        return;
      }
      elements.previewResolutionSelect.innerHTML = '';
      for (const [key, preset] of Object.entries(PREVIEW_RESOLUTION_PRESETS)) {
        const option = document.createElement('option');
        option.value = key;
        option.textContent = preset.label;
        elements.previewResolutionSelect.appendChild(option);
      }
      if (!PREVIEW_RESOLUTION_PRESETS[appState.previewResolution]) {
        appState.previewResolution = 'balanced';
      }
      elements.previewResolutionSelect.value = appState.previewResolution;
    }

    function previewRenderOptions() {
      const selected = PREVIEW_RESOLUTION_PRESETS[appState.previewResolution] || PREVIEW_RESOLUTION_PRESETS.balanced;
      const requestedWidth = previewRequestWidth();
      const width = Math.max(360, Math.min(selected.maxWidth, requestedWidth));
      return { w: width, fmt: 'webp', q: selected.quality };
    }

    function setPreviewSingleImage(baseUrl, altText) {
      elements.previewFrame.innerHTML = '';
      const image = document.createElement('img');
      image.alt = altText || 'Preview image';
      image.loading = 'eager';
      image.decoding = 'async';
      image.src = optimizedImageUrl(baseUrl, previewRenderOptions());

      elements.previewFrame.appendChild(image);
    }

    function loadCollapsedSections() {
      const savedState = loadUiState();
      const collapsed = isPlainObject(savedState.collapsedSections) ? savedState.collapsedSections : {};
      return {
        cache: collapsed.cache === undefined ? true : Boolean(collapsed.cache),
      };
    }

    function loadOverlayVisible() {
      const savedState = loadUiState();
      return savedState.overlayVisible === undefined ? true : Boolean(savedState.overlayVisible);
    }

    function setOverlayVisible(visible) {
      appState.overlayVisible = Boolean(visible);
      if (elements.parametersOverlay) {
        elements.parametersOverlay.classList.toggle('hidden', !appState.overlayVisible);
      }
      if (elements.toggleOverlayBtn) {
        elements.toggleOverlayBtn.setAttribute('aria-pressed', String(appState.overlayVisible));
        const label = appState.overlayVisible ? 'Hide parameters' : 'Show parameters';
        elements.toggleOverlayBtn.title = label;
        elements.toggleOverlayBtn.setAttribute('aria-label', label);
        elements.toggleOverlayBtn.innerHTML = `<span class="overlay-eye-icon">&#128065;</span><span class="overlay-eye-label">${label}</span>`;
      }
      saveUiState();
    }

    function setSectionCollapsed(sectionName, collapsed) {
      if (!appState.collapsedSections) {
        appState.collapsedSections = { cache: true };
      }
      appState.collapsedSections[sectionName] = Boolean(collapsed);
      if (sectionName === 'cache') {
        elements.cacheBody.classList.toggle('collapsed', collapsed);
        elements.toggleCacheBtn.textContent = collapsed ? 'Expand' : 'Collapse';
      }
      saveUiState();
    }

    function updateBivarLoadAvailability() {
      const enabledCount = getActiveSpecs().length;
      const canLoad = enabledCount >= 2 && Boolean(appState.bivarXParam) && Boolean(appState.bivarYParam) && appState.bivarXParam !== appState.bivarYParam;
      if (enabledCount < 2) {
        elements.bivarLoadHint.textContent = 'Enable at least 2 parameters to auto-load a 2D grid.';
      } else {
        elements.bivarLoadHint.textContent = '';
      }
      return canLoad;
    }

    function getActiveSpecs() {
      const activeNames = new Set(appState.activeParamNames);
      return appState.allSpecs.filter(spec => activeNames.has(spec.name));
    }

    function getInactiveSpecs() {
      const activeNames = new Set(appState.activeParamNames);
      return appState.allSpecs.filter(spec => !activeNames.has(spec.name));
    }

    function getFixedSpecs() {
      return appState.allSpecs.filter(spec => Boolean(appState.fixed[spec.name]));
    }

    function getSpecByName(name) {
      return appState.allSpecs.find(spec => spec.name === name) || null;
    }

    function getDefaultActiveNames(allSpecs) {
      const active = allSpecs
        .map(spec => spec.name)
        .filter(name => DEFAULT_ACTIVE_PARAMETER_NAMES.includes(name));
      if (active.length) {
        return active;
      }
      return allSpecs.slice(0, Math.min(6, allSpecs.length)).map(spec => spec.name);
    }

    function syncActiveSpecs() {
      appState.specs = getActiveSpecs();
    }

    function addActiveParameter(name) {
      if (!appState.activeParamNames.includes(name)) {
        appState.activeParamNames.push(name);
        syncActiveSpecs();
        appState.fixed[name] = false;
        renderParameterPanels();
        syncControls(currentValuesPayload().values);
        refreshBivarParamOptions();
        saveUiState();
      }
    }

    function removeActiveParameter(name) {
      const index = appState.activeParamNames.indexOf(name);
      if (index === -1) {
        return;
      }
      appState.activeParamNames.splice(index, 1);
      syncActiveSpecs();
      appState.fixed[name] = true;
      renderParameterPanels();
      syncControls(currentValuesPayload().values);
      refreshBivarParamOptions();
      saveUiState();
    }

    function getTicksForParam(paramName) {
      const allowed = appState.allowedTicksByParam[paramName];
      if (Array.isArray(allowed) && allowed.length) {
        return allowed;
      }
      return appState.cachedTicksByParam[paramName] || [];
    }

    function hasExactCachedMatch(values) {
      const fixedSpecs = getFixedSpecs();
      for (const record of appState.cacheRecords) {
        let matched = true;
        for (const spec of fixedSpecs) {
          const current = values[spec.name];
          const cached = record.values ? record.values[spec.name] : undefined;
          if (!approximatelyEqualForSpec(spec, current, cached)) {
            matched = false;
            break;
          }
        }
        if (matched) {
          return true;
        }
      }
      return false;
    }

    function updateRenderButtonAttention(values) {
      const hasActiveSpecs = appState.specs.length > 0;
      const needsRender = hasActiveSpecs && !hasExactCachedMatch(values);
      elements.renderBtn.classList.toggle('attention', needsRender);
      if (needsRender) {
        elements.renderBtn.textContent = 'Render with Helios (recommended)';
      } else {
        elements.renderBtn.textContent = 'Render with Helios';
      }
    }

    function approximatelyEqualForSpec(spec, leftValue, rightValue) {
      const left = Number(leftValue);
      const right = Number(rightValue);
      if (!Number.isFinite(left) || !Number.isFinite(right)) {
        return false;
      }
      const precisionEps = Math.pow(10, -Math.min(spec.precision + 1, 6));
      const stepEps = Number.isFinite(spec.step) ? Math.abs(spec.step) * 0.55 : 0;
      const tolerance = Math.max(precisionEps, stepEps, 1e-6);
      return Math.abs(left - right) <= tolerance;
    }

    function refreshAllowedTicks(referenceValues) {
      const allowedByParam = {};
      const specByName = {};
      for (const spec of appState.allSpecs) {
        specByName[spec.name] = spec;
      }

      for (const spec of appState.specs) {
        const candidates = [];
        for (const record of appState.cacheRecords) {
          let matchesOtherParams = true;
          for (const otherSpec of appState.specs) {
            if (otherSpec.name === spec.name) {
              continue;
            }
            const current = referenceValues[otherSpec.name];
            const cached = record.values ? record.values[otherSpec.name] : undefined;
            if (!approximatelyEqualForSpec(otherSpec, current, cached)) {
              matchesOtherParams = false;
              break;
            }
          }
          if (matchesOtherParams && record.values && Number.isFinite(record.values[spec.name])) {
            candidates.push(Number(record.values[spec.name]));
          }
        }

        const roundedUnique = [...new Set(candidates.map(v => Number(v).toFixed(spec.precision)))]
          .map(v => Number(v))
          .sort((a, b) => a - b);

        allowedByParam[spec.name] = roundedUnique;
      }

      appState.allowedTicksByParam = allowedByParam;

      for (const spec of appState.specs) {
        const allowed = allowedByParam[spec.name] || [];
        const slider = document.querySelector(`input[type="range"][data-param-name="${spec.name}"]`);
        const numeric = document.querySelector(`input[type="number"][data-param-name="${spec.name}"]`);
        const tickList = document.getElementById(`ticks-${toDomId(spec.name)}`);
        const tickStrip = document.querySelector(`[data-tick-for="${spec.name}"]`);

        if (tickList) {
          tickList.innerHTML = '';
          for (const value of allowed) {
            const option = document.createElement('option');
            option.value = String(value);
            tickList.appendChild(option);
          }
        }

        if (tickStrip) {
          tickStrip.innerHTML = '';
          if (allowed.length === 0) {
            const empty = document.createElement('span');
            empty.className = 'tick-empty';
            empty.textContent = 'no cached value for this combination';
            tickStrip.appendChild(empty);
          } else {
            for (const value of allowed.slice(0, 12)) {
              const label = document.createElement('span');
              label.textContent = formatValue(value, spec.precision);
              tickStrip.appendChild(label);
            }
            if (allowed.length > 12) {
              const more = document.createElement('span');
              more.className = 'tick-empty';
              more.textContent = `+${allowed.length - 12} more`;
              tickStrip.appendChild(more);
            }
          }
        }

        const locked = Boolean(appState.fixed[spec.name]);
        const hasChoices = allowed.length > 0;
        if (slider) {
          slider.disabled = locked || !hasChoices;
        }
        if (numeric) {
          numeric.disabled = locked || !hasChoices;
        }
      }
    }

    function snapToCachedTick(paramName, rawValue) {
      const ticks = getTicksForParam(paramName);
      const numericValue = Number(rawValue);
      if (!Number.isFinite(numericValue) || !ticks.length) {
        return numericValue;
      }

      let bestValue = ticks[0];
      let bestDistance = Math.abs(numericValue - bestValue);
      for (const tick of ticks.slice(1)) {
        const distance = Math.abs(numericValue - tick);
        if (distance < bestDistance) {
          bestDistance = distance;
          bestValue = tick;
        }
      }
      return bestValue;
    }

    function getAdjacentCachedTick(paramName, currentValue, direction, jump = 1) {
      const ticks = getTicksForParam(paramName);
      if (!ticks.length) {
        return Number(currentValue);
      }

      const sortedTicks = [...ticks].sort((left, right) => left - right);
      const currentIndex = sortedTicks.findIndex(tick => tick >= Number(currentValue));
      const safeIndex = currentIndex === -1 ? sortedTicks.length - 1 : currentIndex;
      const offset = direction * Math.max(1, jump);
      const nextIndex = Math.min(sortedTicks.length - 1, Math.max(0, safeIndex + offset));
      return sortedTicks[nextIndex];
    }

    function setParamFixed(spec, locked) {
      const slider = document.querySelector(`input[type="range"][data-param-name="${spec.name}"]`);
      const numeric = document.querySelector(`input[type="number"][data-param-name="${spec.name}"]`);
      const label = document.querySelector(`[data-value-for="${spec.name}"]`);
      const card = document.querySelector(`[data-param-name="${spec.name}"]`);
      const toggle = document.querySelector(`input[type="checkbox"][data-lock-for="${spec.name}"]`);

      appState.fixed[spec.name] = Boolean(locked);

      if (slider) {
        slider.disabled = locked;
      }
      if (numeric) {
        numeric.disabled = locked;
        numeric.value = locked ? spec.default : appState.values[spec.name];
      }
      if (label) {
        label.textContent = formatValue(locked ? spec.default : Number(appState.values[spec.name]), spec.precision);
      }
      if (card) {
        card.classList.toggle('locked', locked);
      }
      if (toggle) {
        toggle.checked = locked;
      }

      if (locked) {
        appState.lastManualValues[spec.name] = Number(appState.values[spec.name]);
        appState.values[spec.name] = spec.default;
      } else {
        const restoredValue = Number.isFinite(appState.lastManualValues[spec.name])
          ? appState.lastManualValues[spec.name]
          : Number(appState.values[spec.name]);
        appState.values[spec.name] = restoredValue;
      }
      saveUiState();
      refreshAllowedTicks(appState.values);
      updateRenderButtonAttention(appState.values);
      scheduleCacheFilter();
      debouncePreview();
      debounceBivariateGrid();
    }

    function setParamValue(spec, rawValue, source) {
      const locked = Boolean(appState.fixed[spec.name]);
      const slider = document.querySelector(`input[type="range"][data-param-name="${spec.name}"]`);
      const numeric = document.querySelector(`input[type="number"][data-param-name="${spec.name}"]`);
      const label = document.querySelector(`[data-value-for="${spec.name}"]`);
      const currentValue = Number(rawValue);
      const snappedValue = source === 'slider' ? snapToCachedTick(spec.name, currentValue) : currentValue;
      const nextValue = locked ? spec.default : snappedValue;

      if (!locked) {
        appState.lastManualValues[spec.name] = nextValue;
      }
      appState.values[spec.name] = nextValue;

      if (label) {
        label.textContent = formatValue(nextValue, spec.precision);
      }
      if (numeric && !locked) {
        numeric.value = nextValue;
      }
      if (slider) {
        slider.value = locked ? spec.default : snapToCachedTick(spec.name, currentValue);
      }

      saveUiState();
      refreshAllowedTicks(appState.values);
      updateRenderButtonAttention(appState.values);
      debouncePreview();
      debounceBivariateGrid();
    }

    function debouncePreview() {
      clearTimeout(appState.previewTimer);
      appState.previewTimer = setTimeout(() => loadPreview(false), 220);
    }

    function debounceBivariateGrid() {
      clearTimeout(appState.bivarTimer);
      appState.bivarTimer = setTimeout(() => {
        if (!appState.bivarXParam || !appState.bivarYParam || appState.bivarXParam === appState.bivarYParam) {
          return;
        }
        loadBivariateGrid();
      }, 180);
    }

    function setStatus(data) {
      elements.statusMode.textContent = data.mode || 'idle';
      elements.statusMatch.textContent = data.best_record ? data.best_record.name : 'none';
      const distance = data.best_record ? data.best_record.distance : null;
      elements.statusDistance.textContent = typeof distance === 'number' && Number.isFinite(distance)
        ? distance.toFixed(4)
        : 'n/a';
      elements.statusRender.textContent = data.render_path || 'n/a';
      elements.statusSummary.textContent = data.message || '';
      elements.previewNote.textContent = data.message || 'Preview updated.';
    }

    function analysisMapFor(mode, paramName) {
      if (!paramName || !appState.analysis || !appState.analysis[mode]) {
        return null;
      }
      return appState.analysis[mode][paramName] || null;
    }

    function updatePreviewModeButtons() {
      const originalActive = appState.previewMode === 'original';
      const dinoActive = appState.previewMode === 'dino';
      const qwenActive = appState.previewMode === 'qwen';
      elements.viewOriginalBtn.classList.toggle('primary', originalActive);
      elements.viewOriginalBtn.classList.toggle('secondary', !originalActive);
      elements.viewDinoBtn.classList.toggle('primary', dinoActive);
      elements.viewDinoBtn.classList.toggle('secondary', !dinoActive);
      elements.viewQwenBtn.classList.toggle('primary', qwenActive);
      elements.viewQwenBtn.classList.toggle('secondary', !qwenActive);
    }

    function refreshSaliencyParamOptions() {
      const options = appState.allSpecs.map(spec => spec.name);
      elements.saliencyParamSelect.innerHTML = '';
      for (const name of options) {
        const opt = document.createElement('option');
        opt.value = name;
        opt.textContent = name;
        elements.saliencyParamSelect.appendChild(opt);
      }
      if (!appState.selectedSaliencyParam || !options.includes(appState.selectedSaliencyParam)) {
        appState.selectedSaliencyParam = options.length ? options[0] : null;
      }
      if (appState.selectedSaliencyParam) {
        elements.saliencyParamSelect.value = appState.selectedSaliencyParam;
      }
    }

    function refreshBivarParamOptions() {
      const options = getActiveSpecs().map(spec => spec.name);
      elements.bivarXSelect.innerHTML = '';
      elements.bivarYSelect.innerHTML = '';
      for (const name of options) {
        const xOpt = document.createElement('option');
        xOpt.value = name;
        xOpt.textContent = name;
        elements.bivarXSelect.appendChild(xOpt);

        const yOpt = document.createElement('option');
        yOpt.value = name;
        yOpt.textContent = name;
        elements.bivarYSelect.appendChild(yOpt);
      }

      if (!appState.bivarXParam || !options.includes(appState.bivarXParam)) {
        appState.bivarXParam = options[0] || null;
      }
      if (!appState.bivarYParam || !options.includes(appState.bivarYParam) || appState.bivarYParam === appState.bivarXParam) {
        appState.bivarYParam = options.find(name => name !== appState.bivarXParam) || appState.bivarXParam;
      }

      if (appState.bivarXParam) {
        elements.bivarXSelect.value = appState.bivarXParam;
      }
      if (appState.bivarYParam) {
        elements.bivarYSelect.value = appState.bivarYParam;
      }
      updateBivarLoadAvailability();
      syncPairwiseSelectionFromBivar();
    }

    function renderLinearProbeArtifacts() {
      const artifacts = appState.analysis && appState.analysis.artifacts ? appState.analysis.artifacts : {};
      const rows = Array.isArray(artifacts.linear_probe_rows) ? artifacts.linear_probe_rows : [];
      const plotUrls = artifacts.linear_probe_plot_urls && typeof artifacts.linear_probe_plot_urls === 'object'
        ? artifacts.linear_probe_plot_urls
        : {};

      if (!rows.length) {
        elements.linearProbeMeta.textContent = 'No linear probe artifact table found in the analysis report.';
        elements.linearProbeTable.innerHTML = '<div class="placeholder" style="padding: 12px;">Run analysis to generate linear probe R²/RMSE rows.</div>';
      } else {
        elements.linearProbeMeta.textContent = `${rows.length} probe rows loaded`;
        const sortedRows = [...rows].sort((a, b) => {
          const ka = `${a.model || ''}|${a.layer || ''}|${a.parameter || ''}`;
          const kb = `${b.model || ''}|${b.layer || ''}|${b.parameter || ''}`;
          return ka.localeCompare(kb);
        });
        let tableHtml = '<table><thead><tr><th>Model</th><th>Layer</th><th>Target</th><th>CV R²</th><th>CV RMSE</th><th>Baseline R²</th><th>Baseline RMSE</th><th>ΔR²</th><th>ΔRMSE</th></tr></thead><tbody>';
        for (const row of sortedRows) {
          const cvR2Raw = Number.isFinite(row.cv_r2_mean) ? row.cv_r2_mean : row.r2;
          const cvRmseRaw = Number.isFinite(row.cv_rmse_mean) ? row.cv_rmse_mean : row.rmse;
          const baseR2Raw = Number.isFinite(row.baseline_r2_mean) ? row.baseline_r2_mean : row.baseline_r2;
          const baseRmseRaw = Number.isFinite(row.baseline_rmse_mean) ? row.baseline_rmse_mean : row.baseline_rmse;
          const dR2Raw = Number.isFinite(row.delta_r2_vs_baseline)
            ? row.delta_r2_vs_baseline
            : (Number.isFinite(cvR2Raw) && Number.isFinite(baseR2Raw) ? (cvR2Raw - baseR2Raw) : null);
          const dRmseRaw = Number.isFinite(row.delta_rmse_vs_baseline)
            ? row.delta_rmse_vs_baseline
            : (Number.isFinite(cvRmseRaw) && Number.isFinite(baseRmseRaw) ? (cvRmseRaw - baseRmseRaw) : null);

          const cvR2 = Number.isFinite(cvR2Raw) ? Number(cvR2Raw).toFixed(4) : 'n/a';
          const cvRmse = Number.isFinite(cvRmseRaw) ? Number(cvRmseRaw).toFixed(4) : 'n/a';
          const baseR2 = Number.isFinite(baseR2Raw) ? Number(baseR2Raw).toFixed(4) : 'n/a';
          const baseRmse = Number.isFinite(baseRmseRaw) ? Number(baseRmseRaw).toFixed(4) : 'n/a';
          const dR2 = Number.isFinite(dR2Raw) ? Number(dR2Raw).toFixed(4) : 'n/a';
          const dRmse = Number.isFinite(dRmseRaw) ? Number(dRmseRaw).toFixed(4) : 'n/a';
          tableHtml += `<tr><td>${escapeHtml(row.model || '')}</td><td>${escapeHtml(row.layer || '')}</td><td>${escapeHtml(row.parameter || '')}</td><td>${cvR2}</td><td>${cvRmse}</td><td>${baseR2}</td><td>${baseRmse}</td><td>${dR2}</td><td>${dRmse}</td></tr>`;
        }
        tableHtml += '</tbody></table>';
        elements.linearProbeTable.innerHTML = tableHtml;
      }

      const plots = Object.entries(plotUrls);
      if (!plots.length) {
        elements.linearProbePlots.innerHTML = '<div class="placeholder" style="padding: 12px;">No linear probe plot images were indexed.</div>';
        return;
      }
      let plotsHtml = '';
      for (const [plotName, plotUrl] of plots) {
        plotsHtml += `<div><div class="panel-note" style="margin-bottom: 6px;">${escapeHtml(plotName)}</div><img src="${escapeHtml(plotUrl)}" alt="${escapeHtml(plotName)}" /></div>`;
      }
      elements.linearProbePlots.innerHTML = plotsHtml;

      const embeddings = appState.analysis && appState.analysis.embeddings && typeof appState.analysis.embeddings === 'object'
        ? appState.analysis.embeddings
        : {};
      const embeddingEntries = [];
      for (const [modelKey, layerMap] of Object.entries(embeddings)) {
        if (!layerMap || typeof layerMap !== 'object') continue;
        for (const [layerKey, payload] of Object.entries(layerMap)) {
          if (!payload || typeof payload !== 'object') continue;
          embeddingEntries.push({ modelKey, layerKey, payload });
        }
      }

      if (!embeddingEntries.length) {
        elements.embeddingSidecarList.innerHTML = '<div class="placeholder" style="padding: 12px;">No embedding sidecars were indexed.</div>';
        return;
      }

      let sidecarHtml = '<div class="panel-note" style="margin-bottom: 6px;">Raw embedding sidecars</div>';
      sidecarHtml += '<div style="display:grid; gap:10px;">';
      for (const entry of embeddingEntries) {
        const payload = entry.payload;
        const npyUrl = payload.embedding_url || '#';
        const jsonlUrl = payload.embedding_jsonl_url || '#';
        const imageCount = Array.isArray(payload.image_paths) ? payload.image_paths.length : Number(payload.record_count || 0);
        sidecarHtml += `
          <div style="padding: 10px 12px; border: 1px solid rgba(22, 32, 24, 0.08); border-radius: 14px; background: rgba(255,255,255,0.78);">
            <div style="font-weight: 800; margin-bottom: 4px;">${escapeHtml(entry.modelKey)} / ${escapeHtml(entry.layerKey)}</div>
            <div class="panel-note" style="margin-bottom: 6px;">${imageCount} rows • ${escapeHtml(String(payload.embedding_dim ?? '?'))}-D embeddings</div>
            <div style="display:flex; gap:8px; flex-wrap:wrap;">
              <a href="${escapeHtml(npyUrl)}" target="_blank" rel="noreferrer">npy</a>
              <a href="${escapeHtml(jsonlUrl)}" target="_blank" rel="noreferrer">jsonl</a>
            </div>
          </div>`;
      }
      sidecarHtml += '</div>';
      elements.embeddingSidecarList.innerHTML = sidecarHtml;
    }

    function refreshPairwiseInteractionOptions() {
      const blob = appState.analysis && appState.analysis.interaction_effect ? appState.analysis.interaction_effect : {};
      const modelOptions = Object.keys(blob);
      elements.pairwiseModelSelect.innerHTML = '';
      for (const modelKey of modelOptions) {
        const opt = document.createElement('option');
        opt.value = modelKey;
        opt.textContent = modelKey;
        elements.pairwiseModelSelect.appendChild(opt);
      }

      if (!appState.selectedInteractionModel || !modelOptions.includes(appState.selectedInteractionModel)) {
        appState.selectedInteractionModel = modelOptions.length ? modelOptions[0] : null;
      }
      if (appState.selectedInteractionModel) {
        elements.pairwiseModelSelect.value = appState.selectedInteractionModel;
      }

      const layerBlob = appState.selectedInteractionModel ? (blob[appState.selectedInteractionModel] || {}) : {};
      const layerOptions = Object.keys(layerBlob);
      elements.pairwiseLayerSelect.innerHTML = '';
      for (const layerKey of layerOptions) {
        const opt = document.createElement('option');
        opt.value = layerKey;
        opt.textContent = layerKey;
        elements.pairwiseLayerSelect.appendChild(opt);
      }
      if (!appState.selectedInteractionLayer || !layerOptions.includes(appState.selectedInteractionLayer)) {
        appState.selectedInteractionLayer = layerOptions.length ? layerOptions[0] : null;
      }
      if (appState.selectedInteractionLayer) {
        elements.pairwiseLayerSelect.value = appState.selectedInteractionLayer;
      }

      const rows = getCurrentPairwiseRows();
      elements.pairwisePairSelect.innerHTML = '';
      for (const row of rows) {
        const params = Array.isArray(row.payload.parameters) ? row.payload.parameters : row.pairKey.split('__').map(x => x.replace(/_/g, ' '));
        const option = document.createElement('option');
        option.value = row.pairKey;
        option.textContent = `${params[0] || 'X'} × ${params[1] || 'Y'}`;
        elements.pairwisePairSelect.appendChild(option);
      }

      if (!appState.selectedPairKey || !rows.some(row => row.pairKey === appState.selectedPairKey)) {
        appState.selectedPairKey = rows.length ? rows[0].pairKey : null;
      }
      if (appState.selectedPairKey) {
        elements.pairwisePairSelect.value = appState.selectedPairKey;
      }

      elements.pairwiseMeta.textContent = modelOptions.length && appState.selectedInteractionLayer
        ? `${appState.selectedInteractionModel} / ${appState.selectedInteractionLayer} • ${rows.length} pairs`
        : 'No pairwise interaction data found.';
    }

    function _pairStatsFromGrid(grid) {
      let minValue = Number.POSITIVE_INFINITY;
      let maxValue = Number.NEGATIVE_INFINITY;
      let sumValue = 0;
      let count = 0;
      for (const row of grid) {
        if (!Array.isArray(row)) continue;
        for (const value of row) {
          const numeric = Number(value);
          if (!Number.isFinite(numeric)) continue;
          minValue = Math.min(minValue, numeric);
          maxValue = Math.max(maxValue, numeric);
          sumValue += numeric;
          count += 1;
        }
      }
      if (count === 0) {
        return { mean: null, spread: null };
      }
      return {
        mean: sumValue / count,
        spread: maxValue - minValue,
      };
    }

    function _formatPairAxisValue(value) {
      const numeric = Number(value);
      if (Number.isFinite(numeric)) {
        return numeric.toFixed(3);
      }
      return String(value ?? '');
    }

    function getCurrentPairwiseRows() {
      const blob = appState.analysis && appState.analysis.interaction_effect ? appState.analysis.interaction_effect : {};
      const modelKey = appState.selectedInteractionModel;
      const layerKey = appState.selectedInteractionLayer;
      const sourceBlob = modelKey && layerKey && blob[modelKey] ? blob[modelKey][layerKey] : null;
      const pairs = sourceBlob && sourceBlob.pairs ? sourceBlob.pairs : {};
      const pairEntries = Object.entries(pairs);

      return pairEntries.map(([pairKey, payload]) => {
        const stats = _pairStatsFromGrid(payload.grid || []);
        return {
          pairKey,
          payload,
          mean: stats.mean,
          spread: stats.spread,
          samples: payload.num_samples || 0,
        };
      }).sort((a, b) => {
        const left = Number.isFinite(a.spread) ? a.spread : -1;
        const right = Number.isFinite(b.spread) ? b.spread : -1;
        return right - left;
      });
    }

    function findPairwiseRowForSelection(xParam, yParam) {
      const rows = getCurrentPairwiseRows();
      if (!xParam || !yParam) {
        return rows[0] || null;
      }
      const normalized = new Set([xParam, yParam]);
      return rows.find((row) => {
        const params = Array.isArray(row.payload.parameters) ? row.payload.parameters : [];
        return params.length >= 2 && normalized.has(params[0]) && normalized.has(params[1]);
      }) || rows[0] || null;
    }

    function syncPairwiseSelectionFromBivar() {
      const selectedRow = findPairwiseRowForSelection(appState.bivarXParam, appState.bivarYParam);
      if (!selectedRow) {
        return;
      }
      if (selectedRow.pairKey !== appState.selectedPairKey) {
        appState.selectedPairKey = selectedRow.pairKey;
        if (elements.pairwisePairSelect) {
          elements.pairwisePairSelect.value = selectedRow.pairKey;
        }
      }
      elements.pairwiseMeta.textContent = `${appState.selectedInteractionModel || '-'} / ${appState.selectedInteractionLayer || '-'} • ${getCurrentPairwiseRows().length} pairs`;
    }

    function getSelectedPairRow() {
      const rows = getCurrentPairwiseRows();
      return rows.find(row => row.pairKey === appState.selectedPairKey) || rows[0] || null;
    }

    function renderBivariateGrid(data) {
      const xValues = Array.isArray(data.x_values) ? data.x_values : [];
      const yValues = Array.isArray(data.y_values) ? data.y_values : [];
      const rows = Array.isArray(data.rows) ? data.rows : [];
      const xLabel = data.x_param || 'X';
      const yLabel = data.y_param || 'Y';

      const selectedPair = getSelectedPairRow();
      const pairPayload = selectedPair && selectedPair.payload ? selectedPair.payload : null;
      const pairX = pairPayload && Array.isArray(pairPayload.x_values) ? pairPayload.x_values : [];
      const pairY = pairPayload && Array.isArray(pairPayload.y_values) ? pairPayload.y_values : [];
      const pairGrid = pairPayload && Array.isArray(pairPayload.grid) ? pairPayload.grid : [];

      const pairValues = [];
      for (const prow of pairGrid) {
        if (!Array.isArray(prow)) continue;
        for (const value of prow) {
          const n = Number(value);
          if (Number.isFinite(n)) pairValues.push(n);
        }
      }
      const pairMin = pairValues.length ? Math.min(...pairValues) : 0;
      const pairMax = pairValues.length ? Math.max(...pairValues) : 1;
      const pairSpan = Math.max(pairMax - pairMin, 1e-9);

      const dynamicValues = [];
      for (const row of rows) {
        const cells = Array.isArray(row && row.cells) ? row.cells : [];
        for (const cell of cells) {
          if (!cell) continue;
          const value = Number(cell.embedding_distance_dynamic);
          if (Number.isFinite(value)) {
            dynamicValues.push(value);
          }
        }
      }
      const dynamicMin = dynamicValues.length ? Math.min(...dynamicValues) : 0;
      const dynamicMax = dynamicValues.length ? Math.max(...dynamicValues) : 1;
      const dynamicSpan = Math.max(dynamicMax - dynamicMin, 1e-9);

      function _pairDistanceForCell(xValue, yValue) {
        if (!pairPayload || !pairX.length || !pairY.length || !pairGrid.length) return null;
        const xIndex = pairX.findIndex(v => Math.abs(Number(v) - Number(xValue)) <= 1e-6);
        const yIndex = pairY.findIndex(v => Math.abs(Number(v) - Number(yValue)) <= 1e-6);
        if (xIndex < 0 || yIndex < 0) return null;
        const prow = Array.isArray(pairGrid[yIndex]) ? pairGrid[yIndex] : [];
        const value = Number(prow[xIndex]);
        return Number.isFinite(value) ? value : null;
      }

      function _distanceTextColor(distance, useDynamicScale) {
        const minValue = useDynamicScale ? dynamicMin : pairMin;
        const spanValue = useDynamicScale ? dynamicSpan : pairSpan;
        const normalized = Math.max(0, Math.min(1, (distance - minValue) / spanValue));
        const hue = 140 - normalized * 140;
        return `hsl(${hue.toFixed(0)} 78% 64%)`;
      }

      const baselineName = data && data.dynamic_baseline && data.dynamic_baseline.name
        ? String(data.dynamic_baseline.name)
        : null;
      const baselineId = data && data.dynamic_baseline && data.dynamic_baseline.id
        ? String(data.dynamic_baseline.id)
        : null;
      const baselineSource = data && data.dynamic_baseline_source
        ? String(data.dynamic_baseline_source)
        : 'median';
      elements.bivarMeta.textContent = baselineName
        ? `X: ${xLabel} (${xValues.length}) • Y: ${yLabel} (${yValues.length}) • baseline(${baselineSource}): ${baselineName}`
        : `X: ${xLabel} (${xValues.length}) • Y: ${yLabel} (${yValues.length})`;
      if (!xValues.length || !yValues.length || !rows.length) {
        elements.bivarGrid.innerHTML = '<div class="placeholder" style="padding: 18px;">No matching grid cells found for current constraints.</div>';
        return;
      }

      const grid = document.createElement('div');
      grid.className = 'bivar-grid-shell';
      grid.style.setProperty('--bivar-cols', String(xValues.length));

      const head = document.createElement('div');
      head.className = 'bivar-grid-head';

      const spacer = document.createElement('div');
      spacer.className = 'bivar-grid-head-label';
      spacer.innerHTML = `Y: ${escapeHtml(yLabel)}<br><span style="font-weight: 600; opacity: 0.8;">row values</span>`;
      head.appendChild(spacer);

      const xAxisTitle = document.createElement('div');
      xAxisTitle.className = 'bivar-grid-head-label';
      xAxisTitle.style.gridColumn = '2 / -1';
      xAxisTitle.textContent = `X: ${xLabel}`;
      head.appendChild(xAxisTitle);

      const headerSpacer = document.createElement('div');
      headerSpacer.className = 'bivar-grid-head-spacer';
      headerSpacer.style.gridColumn = '1 / 2';
      head.appendChild(headerSpacer);

      for (const x of xValues) {
        const label = document.createElement('div');
        label.className = 'bivar-grid-head-label';
        label.textContent = Number(x).toFixed(3);
        head.appendChild(label);
      }

      grid.appendChild(head);

      for (const row of rows) {
        const rowEl = document.createElement('div');
        rowEl.className = 'bivar-grid-row';

        const rowLabel = document.createElement('div');
        rowLabel.className = 'bivar-row-label';
        rowLabel.innerHTML = `<span style="opacity: 0.6; font-size: 0.7rem;">${escapeHtml(yLabel)}</span><br>${escapeHtml(Number(row.y).toFixed(3))}`;
        rowEl.appendChild(rowLabel);

        for (let colIndex = 0; colIndex < row.cells.length; colIndex += 1) {
          const cell = row.cells[colIndex];
          const xValue = xValues[colIndex];
          const cellEl = document.createElement('div');
          cellEl.className = 'bivar-cell';
          if (cell && cell.image_url) {
            const image = document.createElement('img');
            image.className = 'bivar-cell-image';
            image.dataset.recordId = cell.record_id || '';
            image.src = optimizedImageUrl(cell.image_url, { w: 128, fmt: 'webp', q: 56 });
            image.alt = cell.name || 'cell';
            image.title = cell.name || '';
            image.loading = 'lazy';
            image.decoding = 'async';
            image.addEventListener('click', () => {
              const recordId = image.dataset.recordId;
              if (recordId) {
                appState.bivarReferenceRecordId = recordId;
                loadRecord(recordId);
                loadBivariateGrid();
              }
            });
            if (baselineId && String(cell.record_id || '') === baselineId) {
              image.style.outline = '4px solid rgba(58, 170, 105, 0.95)';
              image.style.outlineOffset = '-3px';
              image.title = `${cell.name || ''} (distance baseline)`;
            }
            cellEl.appendChild(image);

            // Attach data for hover card
            cellEl._imageUrl = cell.image_url;
            cellEl._analysisMaps = cell.analysis_maps || {};
            cellEl._recordName = cell.name || '';
            cellEl._recordId = cell.record_id || '';

            const dynamicDistance = Number(cell.embedding_distance_dynamic);
            const pairDistance = _pairDistanceForCell(xValue, row.y);
            const chosenDistance = Number.isFinite(dynamicDistance) ? dynamicDistance : pairDistance;
            const isDynamicDistance = Number.isFinite(dynamicDistance);
            if (Number.isFinite(chosenDistance)) {
              const distanceLabel = document.createElement('div');
              distanceLabel.className = 'bivar-cell-distance';
              distanceLabel.style.color = _distanceTextColor(chosenDistance, isDynamicDistance);
              distanceLabel.textContent = chosenDistance.toFixed(4);
              cellEl.appendChild(distanceLabel);
            }
          } else {
            const empty = document.createElement('div');
            empty.className = 'bivar-cell-empty';
            empty.textContent = 'no match';
            cellEl.appendChild(empty);
          }
          rowEl.appendChild(cellEl);
        }

        grid.appendChild(rowEl);
      }

      elements.bivarGrid.innerHTML = '';
      elements.bivarGrid.appendChild(grid);
      syncPairwiseSelectionFromBivar();

      // Wire hover preview card to cells via event delegation
      grid.addEventListener('mousemove', (e) => {
        const cellEl = e.target.closest('.bivar-cell');
        if (!cellEl || !cellEl._imageUrl) return;
        const distLabel = cellEl.querySelector('.bivar-cell-distance');
        const distText = distLabel ? distLabel.textContent : '';
        if (window._hoverPreview) {
          window._hoverPreview.showCard(cellEl, cellEl._recordName, distText, e.clientX, e.clientY);
        }
      });
      grid.addEventListener('mouseleave', () => {
        if (window._hoverPreview) window._hoverPreview.hideCard();
      });
    }

    async function loadBivariateGrid() {
      if (!updateBivarLoadAvailability()) {
        return;
      }
      if (!appState.bivarXParam || !appState.bivarYParam) {
        return;
      }
      if (appState.bivarXParam === appState.bivarYParam) {
        elements.bivarMeta.textContent = 'X and Y parameters must be different.';
        return;
      }

      try {
        const payload = {
          ...currentValuesPayload(),
          x_param: appState.bivarXParam,
          y_param: appState.bivarYParam,
          interaction_model: appState.selectedInteractionModel,
          interaction_layer: appState.selectedInteractionLayer,
          baseline_record_id: appState.bivarReferenceRecordId,
        };
        const response = await fetch('/api/bivariate-grid', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.error || 'Failed to load bivariate grid.');
        }
        renderBivariateGrid(data);
      } catch (error) {
        elements.bivarGrid.innerHTML = `<div class="placeholder" style="padding: 18px;">${escapeHtml(error.message || String(error))}</div>`;
      } finally {
        updateBivarLoadAvailability();
      }
    }

    function renderPreviewByMode() {
      updatePreviewModeButtons();
      if (!appState.previewBaseUrl) {
        clearPreview('Load a cached sample or render a new one to see the image here.');
        return;
      }

      if (appState.previewMode === 'original') {
        setPreviewSingleImage(appState.previewBaseUrl, appState.previewBaseAlt || 'Preview image');
        appState.currentPreviewUrl = appState.previewBaseUrl;
        return;
      }

      const mapUrl = analysisMapFor(appState.previewMode, appState.selectedSaliencyParam);
      if (!mapUrl) {
        clearPreview(`No ${appState.previewMode.toUpperCase()} saliency map for ${appState.selectedSaliencyParam || 'selected parameter'}.`);
        return;
      }

      setPreviewSingleImage(mapUrl, `${appState.previewMode} saliency ${appState.selectedSaliencyParam || ''}`);
      appState.currentPreviewUrl = mapUrl;
    }

    function setPreviewImage(url, altText) {
      appState.previewBaseUrl = url;
      appState.previewBaseAlt = altText || 'Preview image';
      renderPreviewByMode();
    }

    function clearPreview(message) {
      elements.previewFrame.innerHTML = `<div class="placeholder">${message}</div>`;
      appState.previewBaseUrl = null;
      appState.previewBaseAlt = null;
      appState.currentPreviewUrl = null;
    }

    function setActiveRecord(recordId) {
      appState.activeRecordId = recordId;
      document.querySelectorAll('[data-record-id]').forEach(card => {
        card.classList.toggle('active', card.dataset.recordId === recordId);
      });
    }

    function showRenderOverlay(message) {
      elements.renderOverlay.classList.add('visible');
      elements.renderOverlay.setAttribute('aria-hidden', 'false');
      elements.renderStatus.textContent = message || 'Starting render...';
      elements.renderPercent.textContent = '0%';
      elements.renderProgressBar.style.width = '0%';
      elements.renderLog.textContent = 'Waiting for Helios output...';
    }

    function updateRenderOverlay(job) {
      const percent = typeof job.percent === 'number' && Number.isFinite(job.percent) ? job.percent : 0;
      elements.renderPercent.textContent = `${Math.round(percent)}%`;
      elements.renderProgressBar.style.width = `${Math.max(0, Math.min(100, percent))}%`;
      elements.renderStatus.textContent = job.message || 'Rendering...';
      if (Array.isArray(job.logs) && job.logs.length) {
        elements.renderLog.textContent = job.logs.slice(-30).join('\\n');
      }
    }

    function hideRenderOverlay() {
      elements.renderOverlay.classList.remove('visible');
      elements.renderOverlay.setAttribute('aria-hidden', 'true');
    }

    async function pollRenderJob(jobId) {
      while (true) {
        const response = await fetch(`/api/render/${encodeURIComponent(jobId)}`);
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.error || 'Render job lookup failed');
        }

        updateRenderOverlay(data);

        if (data.status === 'completed') {
          hideRenderOverlay();
          if (data.image_url) {
            setPreviewImage(data.image_url, data.record ? data.record.name : 'Rendered preview');
          }
          await loadCache();
          if (data.record_id) {
            setActiveRecord(data.record_id);
          }
          setStatus({
            mode: 'rendered',
            best_record: data.record || null,
            message: data.message || 'Helios render completed.',
            render_path: data.image_path,
          });
          renderTopInfo({ best_record: data.record || null, message: data.message || 'Helios render completed.' });
          return;
        }

        if (data.status === 'failed') {
          hideRenderOverlay();
          throw new Error(data.message || 'Helios render failed');
        }

        await new Promise(resolve => setTimeout(resolve, 750));
      }
    }

    function buildParamCard(spec) {
      const card = document.createElement('div');
      card.className = 'param-card';
      card.dataset.paramName = spec.name;

      const top = document.createElement('div');
      top.className = 'param-top';

      const name = document.createElement('div');
      name.className = 'param-name';
      name.textContent = spec.name;

      const value = document.createElement('div');
      value.className = 'param-value';
      value.dataset.valueFor = spec.name;
      value.textContent = formatValue(spec.default, spec.precision);

      top.appendChild(name);
      top.appendChild(value);

      const help = document.createElement('div');
      help.className = 'param-help';
      help.textContent = `${spec.min} to ${spec.max} • step ${spec.step}`;

      const lockRow = document.createElement('label');
      lockRow.className = 'lock-row';

      const lockToggle = document.createElement('input');
      lockToggle.type = 'checkbox';
      lockToggle.dataset.lockFor = spec.name;

      const lockText = document.createElement('span');
      lockText.textContent = 'Fix to median';

      const removeButton = document.createElement('button');
      removeButton.type = 'button';
      removeButton.className = 'ghost';
      removeButton.textContent = 'Remove';
      removeButton.style.padding = '8px 12px';
      removeButton.style.fontSize = '0.78rem';
      removeButton.addEventListener('click', () => removeActiveParameter(spec.name));

      lockRow.appendChild(lockToggle);
      lockRow.appendChild(lockText);
      lockRow.appendChild(removeButton);

      const row = document.createElement('div');
      row.className = 'range-row';

      const sliderWrap = document.createElement('div');
      sliderWrap.className = 'slider-wrap';

      const tickStrip = document.createElement('div');
      tickStrip.className = 'tick-strip';
      tickStrip.dataset.tickFor = spec.name;

      const tickList = document.createElement('datalist');
      tickList.id = `ticks-${toDomId(spec.name)}`;

      const slider = document.createElement('input');
      slider.type = 'range';
      slider.min = spec.min;
      slider.max = spec.max;
      slider.step = 'any';
      slider.value = spec.default;
      slider.dataset.paramName = spec.name;
      slider.setAttribute('list', tickList.id);

      const numeric = document.createElement('input');
      numeric.type = 'number';
      numeric.min = spec.min;
      numeric.max = spec.max;
      numeric.step = spec.step;
      numeric.value = spec.default;
      numeric.dataset.paramName = spec.name;

      slider.addEventListener('input', () => {
        const snappedValue = snapToCachedTick(spec.name, slider.value);
        slider.value = snappedValue;
        if (numeric) {
          numeric.value = snappedValue;
        }
        setParamValue(spec, snappedValue, 'slider');
      });

      slider.addEventListener('keydown', event => {
        if (appState.fixed[spec.name]) {
          return;
        }

        let direction = 0;
        let jump = 1;
        if (event.key === 'ArrowLeft' || event.key === 'ArrowDown') {
          direction = -1;
        } else if (event.key === 'ArrowRight' || event.key === 'ArrowUp') {
          direction = 1;
        } else if (event.key === 'PageDown') {
          direction = -1;
          jump = 5;
        } else if (event.key === 'PageUp') {
          direction = 1;
          jump = 5;
        } else if (event.key === 'Home') {
          event.preventDefault();
          const nextValue = getTicksForParam(spec.name).length ? getTicksForParam(spec.name)[0] : spec.min;
          slider.value = nextValue;
          if (numeric) {
            numeric.value = nextValue;
          }
          setParamValue(spec, nextValue, 'slider');
          return;
        } else if (event.key === 'End') {
          event.preventDefault();
          const ticks = getTicksForParam(spec.name);
          const nextValue = ticks.length ? ticks[ticks.length - 1] : spec.max;
          slider.value = nextValue;
          if (numeric) {
            numeric.value = nextValue;
          }
          setParamValue(spec, nextValue, 'slider');
          return;
        } else {
          return;
        }

        event.preventDefault();
        const nextValue = getAdjacentCachedTick(spec.name, slider.value, direction, jump);
        slider.value = nextValue;
        if (numeric) {
          numeric.value = nextValue;
        }
        setParamValue(spec, nextValue, 'slider');
      });

      numeric.addEventListener('input', () => {
        setParamValue(spec, numeric.value, 'number');
      });

      lockToggle.addEventListener('change', () => {
        setParamFixed(spec, lockToggle.checked);
        if (lockToggle.checked) {
          slider.value = spec.default;
          numeric.value = spec.default;
        } else {
          slider.value = snapToCachedTick(spec.name, appState.values[spec.name]);
          numeric.value = appState.values[spec.name];
        }
      });

      sliderWrap.appendChild(slider);
      sliderWrap.appendChild(tickStrip);
      sliderWrap.appendChild(tickList);
      card.appendChild(lockRow);
      row.appendChild(sliderWrap);
      row.appendChild(numeric);
      card.appendChild(top);
      card.appendChild(help);
      card.appendChild(row);

      return card;
    }

    function buildCandidateCard(spec) {
      const card = document.createElement('div');
      card.className = 'candidate-card';
      card.dataset.paramName = spec.name;

      const name = document.createElement('span');
      name.textContent = spec.name;

      const hint = document.createElement('span');
      hint.className = 'hint';
      hint.textContent = 'click to enable';

      card.appendChild(name);
      card.appendChild(hint);
      return card;
    }

    function renderParameterPanels() {
      elements.paramList.innerHTML = '';
      elements.candidateList.innerHTML = '';

      const activeSpecs = getActiveSpecs();
      const inactiveSpecs = getInactiveSpecs();

      for (const spec of inactiveSpecs) {
        const candidateCard = buildCandidateCard(spec);
        candidateCard.addEventListener('click', () => addActiveParameter(spec.name));
        elements.candidateList.appendChild(candidateCard);
      }

      if (!inactiveSpecs.length) {
        const empty = document.createElement('div');
        empty.className = 'placeholder';
        empty.style.padding = '16px 0';
        empty.textContent = 'All parameters are currently enabled.';
        elements.candidateList.appendChild(empty);
      }

      if (!activeSpecs.length) {
        const empty = document.createElement('div');
        empty.className = 'placeholder';
        empty.style.padding = '16px 0';
        empty.textContent = 'Click a candidate above to enable it.';
        elements.paramList.appendChild(empty);
      }

      for (const spec of activeSpecs) {
        elements.paramList.appendChild(buildParamCard(spec));
      }
    }

    function buildCachedTicks() {
      const ticksByParam = {};
      for (const spec of appState.allSpecs) {
        ticksByParam[spec.name] = [];
      }

      for (const record of appState.cacheRecords) {
        for (const spec of appState.allSpecs) {
          const value = record.values ? record.values[spec.name] : null;
          if (typeof value === 'number' && Number.isFinite(value)) {
            ticksByParam[spec.name].push(value);
          }
        }
      }

      for (const spec of appState.allSpecs) {
        const uniqueValues = [...new Set((ticksByParam[spec.name] || []).map(v => Number(v).toFixed(spec.precision)))]
          .map(v => Number(v))
          .sort((a, b) => a - b);

        appState.cachedTicksByParam[spec.name] = uniqueValues;
      }

      refreshAllowedTicks(appState.values);
      updateRenderButtonAttention(appState.values);
    }

    function buildCacheIndex(records) {
      const indexBySpecValue = {};
      for (const spec of appState.allSpecs) {
        indexBySpecValue[spec.name] = new Map();
      }

      for (const record of records) {
        for (const spec of appState.allSpecs) {
          const value = record.values ? record.values[spec.name] : undefined;
          if (!Number.isFinite(Number(value))) {
            continue;
          }
          const key = Number(value).toFixed(spec.precision);
          const bucket = indexBySpecValue[spec.name].get(key) || new Set();
          bucket.add(record.id);
          indexBySpecValue[spec.name].set(key, bucket);
        }
      }

      appState.cacheIndexBySpecValue = indexBySpecValue;
    }

    function scheduleCacheFilter() {
      clearTimeout(appState.filterTimer);
      appState.filterTimer = setTimeout(() => filterCacheGrid(appState.values), 24);
    }

    function filterCacheGrid(values) {
      if (!appState.cacheRecords.length || !appState.cacheIndexBySpecValue) {
        if (elements.cacheFilterSummary) {
          elements.cacheFilterSummary.textContent = '0 / 0 visible';
        }
        return;
      }

      const records = appState.cacheRecords;
      const allRecordIds = new Set(records.map(record => record.id));
      const fixedSpecs = getFixedSpecs();
      let visibleIds = new Set(allRecordIds);

      for (const spec of fixedSpecs) {
        const value = values[spec.name];
        const key = Number(value).toFixed(spec.precision);
        const bucket = appState.cacheIndexBySpecValue[spec.name]
          ? appState.cacheIndexBySpecValue[spec.name].get(key)
          : null;
        if (!bucket) {
          visibleIds = new Set();
          break;
        }
        visibleIds = new Set([...visibleIds].filter(id => bucket.has(id)));
        if (!visibleIds.size) {
          break;
        }
      }

      let visibleCount = 0;
      for (const record of appState.cacheRecords) {
        const card = appState.cacheCardById[record.id];
        if (!card) {
          continue;
        }
        const isVisible = visibleIds.has(record.id);
        card.classList.toggle('hidden', !isVisible);
        if (isVisible) {
          visibleCount += 1;
        }
      }

      if (elements.cacheFilterSummary) {
        const suffix = fixedSpecs.length ? `fixed: ${fixedSpecs.map(spec => spec.name).join(', ')}` : 'no fixed parameters';
        elements.cacheFilterSummary.textContent = `${visibleCount} / ${records.length} visible • ${suffix}`;
      }

      if (visibleCount === 0 && records.length) {
        if (!elements.cacheGrid.querySelector('.cache-empty')) {
          const empty = document.createElement('div');
          empty.className = 'cache-empty';
          empty.textContent = 'No records match the current parameter combination.';
          elements.cacheGrid.appendChild(empty);
        }
      } else {
        const empty = elements.cacheGrid.querySelector('.cache-empty');
        if (empty) {
          empty.remove();
        }
      }
    }

    function syncControls(values) {
      appState.specs.forEach(spec => {
        const slider = document.querySelector(`input[type="range"][data-param-name="${spec.name}"]`);
        const numeric = document.querySelector(`input[type="number"][data-param-name="${spec.name}"]`);
        const label = document.querySelector(`[data-value-for="${spec.name}"]`);
        const toggle = document.querySelector(`input[type="checkbox"][data-lock-for="${spec.name}"]`);
        const nextValue = values[spec.name];
        if (slider && numeric) {
          const locked = Boolean(appState.fixed[spec.name]);
          slider.value = locked ? spec.default : snapToCachedTick(spec.name, nextValue);
          numeric.value = locked ? spec.default : nextValue;
          slider.disabled = locked;
          numeric.disabled = locked;
          if (toggle) {
            toggle.checked = locked;
          }
        }
        if (label) {
          label.textContent = formatValue(Number(appState.fixed[spec.name] ? spec.default : nextValue), spec.precision);
        }
      });
      appState.values = { ...values };
      refreshAllowedTicks(appState.values);
      updateRenderButtonAttention(appState.values);
      scheduleCacheFilter();
    }

    function renderCacheGrid(records) {
      elements.cacheGrid.innerHTML = '';
      appState.cacheCardById = {};
      if (!records.length) {
        elements.cacheGrid.innerHTML = '<div class="placeholder">No outputs were found under OUTPUT_ROOT yet.</div>';
        return;
      }

      for (const record of records) {
        const card = document.createElement('div');
        card.className = 'cache-card';
        card.dataset.recordId = record.id;
        card.addEventListener('click', () => loadRecord(record.id));

        const thumb = document.createElement('div');
        thumb.className = 'thumb';
        const image = document.createElement('img');
        image.src = optimizedImageUrl(record.image_url, { w: 224, fmt: 'webp', q: 58 });
        image.alt = record.name;
        image.loading = 'lazy';
        image.decoding = 'async';
        thumb.appendChild(image);

        const title = document.createElement('div');
        title.className = 'cache-title';
        title.textContent = record.name;

        const meta = document.createElement('div');
        meta.className = 'cache-meta';
        meta.textContent = record.summary;

        card.appendChild(thumb);
        card.appendChild(title);
        card.appendChild(meta);
        elements.cacheGrid.appendChild(card);
        appState.cacheCardById[record.id] = card;
      }

      filterCacheGrid(appState.values);
    }

    function renderTopInfo(data) {
      if (data.best_record) {
        const summary = Object.entries(data.best_record.values)
          .map(([name, value]) => `${name}: ${value}`)
          .join(' • ');
        elements.statusSummary.textContent = summary;
      } else {
        elements.statusSummary.textContent = data.message || '';
      }
    }

    async function loadSpecs() {
      let data = INITIAL_STATE;

      try {
        const response = await fetch('/api/specs', { cache: 'no-store' });
        if (response.ok) {
          data = await response.json();
        }
      } catch (error) {
        if (!Array.isArray(data.parameter_specs) || !data.parameter_specs.length) {
          throw error;
        }
      }

      if (!Array.isArray(data.parameter_specs) || !data.parameter_specs.length) {
        throw new Error('No parameter specs are available.');
      }

      appState.allSpecs = data.parameter_specs;
      const savedState = loadUiState();
      const savedFixed = isPlainObject(savedState.fixed) ? savedState.fixed : {};
      const savedManualValues = isPlainObject(savedState.lastManualValues) ? savedState.lastManualValues : {};
      const restoredActiveNames = Array.isArray(savedState.activeParamNames) && savedState.activeParamNames.length
        ? savedState.activeParamNames.filter(name => data.parameter_specs.some(spec => spec.name === name))
        : [];
      appState.activeParamNames = restoredActiveNames.length ? restoredActiveNames : getDefaultActiveNames(data.parameter_specs);
      appState.lastManualValues = savedManualValues;
      appState.fixed = savedFixed;
      appState.cachedTicksByParam = {};
      appState.specs = getActiveSpecs();
      appState.analysis = data.analysis || { qwen: {}, dino: {}, interaction_effect: {}, embeddings: {}, artifacts: {}, report_path: null };
      elements.configSource.textContent = data.config_path;
      elements.outputRoot.textContent = data.output_root;
      elements.heliosExe.textContent = data.executable;
      elements.cacheCount.textContent = String(data.cache_count);

      for (const spec of appState.allSpecs) {
        const isActive = appState.activeParamNames.includes(spec.name);
        if (!(spec.name in appState.fixed)) {
          appState.fixed[spec.name] = !isActive;
        } else if (!isActive) {
          appState.fixed[spec.name] = true;
        }
        if (!(spec.name in appState.lastManualValues)) {
          appState.lastManualValues[spec.name] = spec.default;
        }
      }

      const values = {};
      for (const spec of appState.allSpecs) {
        const savedValue = appState.lastManualValues[spec.name];
        values[spec.name] = appState.fixed[spec.name]
          ? spec.default
          : (savedValue === undefined || savedValue === null ? spec.default : savedValue);
      }

      renderParameterPanels();
      syncControls(values);
      refreshSaliencyParamOptions();
      refreshBivarParamOptions();
      refreshPairwiseInteractionOptions();
      renderLinearProbeArtifacts();
      renderPreviewByMode();
      saveUiState();
    }

    async function loadAnalysis() {
      try {
        const response = await fetch('/api/analysis', { cache: 'no-store' });
        if (!response.ok) {
          return;
        }
        const data = await response.json();
        appState.analysis = data || { qwen: {}, dino: {}, interaction_effect: {}, embeddings: {}, artifacts: {}, report_path: null };
      } catch (error) {
        // keep existing analysis state
      }
      refreshSaliencyParamOptions();
      refreshPairwiseInteractionOptions();
      renderLinearProbeArtifacts();
      renderPreviewByMode();
    }

    async function loadCache() {
      let data = INITIAL_STATE;

      try {
        const response = await fetch('/api/cache', { cache: 'no-store' });
        if (response.ok) {
          data = await response.json();
        }
      } catch (error) {
        if (!Array.isArray(data.records)) {
          throw error;
        }
      }

      if (!Array.isArray(data.records)) {
        throw new Error('No cached records are available.');
      }

      appState.cacheRecords = data.records;
      elements.cacheCount.textContent = String(data.records.length);
      buildCachedTicks();
      buildCacheIndex(data.records);
      renderCacheGrid(data.records);
      if (data.records.length) {
        setActiveRecord(data.records[0].id);
      }
    }

    function currentValuesPayload() {
      const values = {};
      for (const spec of appState.allSpecs) {
        if (appState.activeParamNames.includes(spec.name)) {
          values[spec.name] = appState.fixed[spec.name] ? spec.default : appState.values[spec.name];
        }
      }
      return { values };
    }

    async function loadPreview(shouldForceCacheRefresh) {
      const response = await fetch('/api/preview', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...currentValuesPayload(), refresh_cache: Boolean(shouldForceCacheRefresh) }),
      });
      const data = await response.json();
      if (!response.ok) {
        clearPreview(data.error || 'Preview failed.');
        setStatus({ mode: 'error', message: data.error || 'Preview failed.' });
        return;
      }

      if (data.image_url) {
        setPreviewImage(data.image_url, data.best_record ? data.best_record.name : 'Cached preview');
      } else {
        clearPreview(data.message || 'No cached match found for the current values.');
      }
      if (data.best_record) {
        setActiveRecord(data.best_record.id);
      }
      setStatus(data);
      renderTopInfo(data);
      updateRenderButtonAttention(appState.values);
    }

    async function loadRecord(recordId) {
      const response = await fetch(`/api/cache/${encodeURIComponent(recordId)}`);
      const data = await response.json();
      if (!response.ok) {
        return;
      }
      syncControls(data.values);
      if (data.image_url) {
        setPreviewImage(data.image_url, data.name);
      }
      setActiveRecord(data.id);
      setStatus({
        mode: 'cached',
        best_record: data,
        message: `Loaded cached sample ${data.name}.`,
        render_path: data.image_path,
      });
      renderTopInfo({ best_record: data, message: `Loaded cached sample ${data.name}.` });
      filterCacheGrid(appState.values);
      debounceBivariateGrid();
    }

    async function renderHelios() {
      elements.renderBtn.disabled = true;
      elements.renderBtn.textContent = 'Rendering...';
      try {
        showRenderOverlay('Submitting render job to Helios...');
        const response = await fetch('/api/render', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(currentValuesPayload()),
        });
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.error || 'Render failed');
        }
        if (!data.job_id) {
          throw new Error('Render job did not start');
        }
        appState.renderJobId = data.job_id;
        updateRenderOverlay(data);
        await pollRenderJob(data.job_id);
      } catch (error) {
        clearPreview(error.message);
        hideRenderOverlay();
        setStatus({ mode: 'error', message: error.message });
      } finally {
        elements.renderBtn.disabled = false;
        updateRenderButtonAttention(appState.values);
      }
    }

    async function resetControls() {
      const resetValues = {};
      for (const spec of appState.allSpecs) {
        resetValues[spec.name] = spec.default;
        appState.fixed[spec.name] = true;
      }
      syncControls(resetValues);
      saveUiState();
      try {
        await loadPreview(false);
      } catch (error) {
        clearPreview('Failed to load median preview after reset.');
        setStatus({ mode: 'error', message: error.message || 'Reset preview failed.' });
      }
      filterCacheGrid(appState.values);
    }

    async function refreshCache() {
      elements.refreshBtn.disabled = true;
      elements.refreshBtn.textContent = 'Refreshing...';
      try {
        await loadPreview(true);
        await loadCache();
      } finally {
        elements.refreshBtn.disabled = false;
        elements.refreshBtn.textContent = 'Refresh cache index';
      }
      await loadAnalysis();
    }

    elements.previewBtn.addEventListener('click', () => loadPreview(false));
    elements.renderBtn.addEventListener('click', renderHelios);
    elements.resetBtn.addEventListener('click', resetControls);
    elements.refreshBtn.addEventListener('click', refreshCache);

    elements.toggleOverlayBtn.addEventListener('click', () => {
      setOverlayVisible(!appState.overlayVisible);
    });
    elements.toggleCacheBtn.addEventListener('click', () => {
      const nextCollapsed = !appState.collapsedSections.cache;
      setSectionCollapsed('cache', nextCollapsed);
    });
    elements.viewOriginalBtn.addEventListener('click', () => {
      appState.previewMode = 'original';
      renderPreviewByMode();
    });
    elements.viewDinoBtn.addEventListener('click', () => {
      appState.previewMode = 'dino';
      renderPreviewByMode();
    });
    elements.viewQwenBtn.addEventListener('click', () => {
      appState.previewMode = 'qwen';
      renderPreviewByMode();
    });
    elements.previewResolutionSelect.addEventListener('change', (event) => {
      const selected = String(event.target.value || 'balanced');
      appState.previewResolution = PREVIEW_RESOLUTION_PRESETS[selected] ? selected : 'balanced';
      saveUiState();
      renderPreviewByMode();
    });
    elements.saliencyParamSelect.addEventListener('change', (event) => {
      appState.selectedSaliencyParam = event.target.value;
      renderPreviewByMode();
    });

    // ── Hover Preview Card ──────────────────────────────────────────────────
    (function setupHoverPreview() {
      const card = document.getElementById('hoverPreviewCard');
      const img = document.getElementById('hoverPreviewImg');
      const nameEl = document.getElementById('hoverPreviewName');
      const distEl = document.getElementById('hoverPreviewDist');
      const btnOriginal = document.getElementById('hoverBtnOriginal');
      const btnDino = document.getElementById('hoverBtnDino');
      const btnQwen = document.getElementById('hoverBtnQwen');
      const saliencySelect = document.getElementById('hoverSaliencyParamSelect');
      if (!card || !img) return;

      let hoverMode = 'original';
      let hoverSaliencyParam = '';
      let hoverCell = null;
      let hideTimer = null;

      function positionCard(mouseX, mouseY) {
        const pad = 18;
        const cardW = card.offsetWidth || 420;
        const cardH = card.offsetHeight || 480;
        const vw = window.innerWidth;
        const vh = window.innerHeight;
        let x = mouseX + pad;
        let y = mouseY - cardH / 2;
        if (x + cardW > vw - pad) x = mouseX - cardW - pad;
        if (y < pad) y = pad;
        if (y + cardH > vh - pad) y = vh - cardH - pad;
        card.style.left = x + 'px';
        card.style.top = y + 'px';
      }

      function getModeUrl(cell) {
        if (!cell) return null;
        if (hoverMode === 'original') return cell._imageUrl || null;
        const maps = (cell._analysisMaps && cell._analysisMaps[hoverMode]) || {};
        const param = hoverSaliencyParam || Object.keys(maps)[0] || '';
        return maps[param] || null;
      }

      function updateHoverImage() {
        if (!hoverCell) return;
        const url = getModeUrl(hoverCell);
        if (url) {
          img.src = optimizedImageUrl(url, { w: 640, fmt: 'webp', q: 80 });
        } else {
          img.src = '';
        }
        [btnOriginal, btnDino, btnQwen].forEach(b => b.classList.toggle('active', b.dataset.mode === hoverMode));
        const needSaliency = hoverMode !== 'original';
        saliencySelect.style.display = needSaliency ? '' : 'none';
      }

      function populateSaliencySelect(cell) {
        saliencySelect.innerHTML = '';
        const maps = (cell && cell._analysisMaps && cell._analysisMaps[hoverMode]) || {};
        const params = Object.keys(maps);
        if (!params.length) return;
        params.forEach(p => {
          const opt = document.createElement('option');
          opt.value = p;
          opt.textContent = p;
          saliencySelect.appendChild(opt);
        });
        if (!hoverSaliencyParam || !maps[hoverSaliencyParam]) {
          hoverSaliencyParam = params[0];
        }
        saliencySelect.value = hoverSaliencyParam;
      }

      function showCard(cell, recordName, distText, mouseX, mouseY) {
        clearTimeout(hideTimer);
        hoverCell = cell;
        nameEl.textContent = recordName || '';
        distEl.textContent = distText ? 'Distance: ' + distText : '';
        populateSaliencySelect(cell);
        updateHoverImage();
        positionCard(mouseX, mouseY);
        card.classList.add('visible');
        card.setAttribute('aria-hidden', 'false');
      }

      function hideCard() {
        hideTimer = setTimeout(() => {
          card.classList.remove('visible');
          card.setAttribute('aria-hidden', 'true');
          hoverCell = null;
        }, 120);
      }

      // Mode button listeners
      [btnOriginal, btnDino, btnQwen].forEach(btn => {
        btn.addEventListener('click', () => {
          hoverMode = btn.dataset.mode;
          populateSaliencySelect(hoverCell);
          updateHoverImage();
        });
      });

      saliencySelect.addEventListener('change', () => {
        hoverSaliencyParam = saliencySelect.value;
        updateHoverImage();
      });

      // Keep card visible when mouse enters it
      card.addEventListener('mouseenter', () => clearTimeout(hideTimer));
      card.addEventListener('mouseleave', hideCard);

      // Hover toggle button
      let hoverEnabled = true;
      const toggleBtn = document.getElementById('toggleHoverPreviewBtn');
      if (toggleBtn) {
        toggleBtn.addEventListener('click', () => {
          hoverEnabled = !hoverEnabled;
          toggleBtn.textContent = hoverEnabled ? '👁 Hover: ON' : '🚫 Hover: OFF';
          toggleBtn.style.opacity = hoverEnabled ? '' : '0.55';
          if (!hoverEnabled) hideCard();
        });
      }

      // Override showCard to respect the toggle
      const _originalShowCard = showCard;
      window._hoverPreview = {
        showCard: (cell, recordName, distText, mouseX, mouseY) => {
          if (!hoverEnabled) return;
          _originalShowCard(cell, recordName, distText, mouseX, mouseY);
        },
        hideCard,
      };
    })();

    elements.pairwiseModelSelect.addEventListener('change', (event) => {
      appState.selectedInteractionModel = event.target.value;
      appState.bivarReferenceRecordId = null;
      refreshPairwiseInteractionOptions();
      syncPairwiseSelectionFromBivar();
      loadBivariateGrid();
    });
    elements.pairwiseLayerSelect.addEventListener('change', (event) => {
      appState.selectedInteractionLayer = event.target.value;
      appState.bivarReferenceRecordId = null;
      refreshPairwiseInteractionOptions();
      syncPairwiseSelectionFromBivar();
      loadBivariateGrid();
    });
    elements.pairwisePairSelect.addEventListener('change', (event) => {
      appState.selectedPairKey = event.target.value;
      appState.bivarReferenceRecordId = null;
      const selectedRow = getSelectedPairRow();
      if (selectedRow && Array.isArray(selectedRow.payload.parameters) && selectedRow.payload.parameters.length >= 2) {
        appState.bivarXParam = selectedRow.payload.parameters[0];
        appState.bivarYParam = selectedRow.payload.parameters[1];
        refreshBivarParamOptions();
      }
      loadBivariateGrid();
    });
    elements.bivarXSelect.addEventListener('change', (event) => {
      appState.bivarXParam = event.target.value;
      appState.bivarReferenceRecordId = null;
      refreshBivarParamOptions();
      loadBivariateGrid();
    });
    elements.bivarYSelect.addEventListener('change', (event) => {
      appState.bivarYParam = event.target.value;
      appState.bivarReferenceRecordId = null;
      refreshBivarParamOptions();
      loadBivariateGrid();
    });

    window.addEventListener('resize', () => {
      if (appState.previewTimer) {
        clearTimeout(appState.previewTimer);
      }
      appState.previewTimer = setTimeout(() => {
        renderPreviewByMode();
      }, 180);
    });

    (async () => {
      try {
        appState.previewResolution = loadPreviewResolution();
        setupPreviewResolutionSelect();
        await loadSpecs();
        setOverlayVisible(loadOverlayVisible());
        appState.collapsedSections = loadCollapsedSections();
        setSectionCollapsed('cache', appState.collapsedSections.cache);
        await loadAnalysis();
        await loadCache();
        await loadPreview(false);
        await loadBivariateGrid();
      } catch (error) {
        clearPreview('Initialization failed. Reload the page after clearing local site data.');
        setStatus({
          mode: 'error',
          message: `Initialization failed: ${error.message || error}`,
        });
      }
    })();
  </script>
</body>
</html>
"""


def sanitize_name(name: str) -> str:
    return name.replace(" ", "_")


def _canonicalize_param_value(name: str, value: Any) -> float:
  numeric = float(value)
  if name == "Sun Azimuth":
    wrapped = numeric % 360.0
    return 0.0 if np.isclose(wrapped, 360.0) else float(wrapped)
  return numeric


def get_nested(data: Dict[str, Any], path: List[str]) -> Any:
    for key in path:
        data = data[key]
    return data


def set_nested(data: Dict[str, Any], path: List[str], value: Any) -> None:
    for key in path[:-1]:
        data = data[key]
    data[path[-1]] = value


def _distribution_type(dist: Dict[str, Any]) -> Optional[str]:
    if not isinstance(dist, dict) or "distribution" not in dist:
        return None
    return dist["distribution"].get("type")


def get_median(dist: Dict[str, Any]) -> Any:
    if "distribution" not in dist:
        return dist
    d = dist["distribution"]
    if d["type"] == "uniform":
        return (d["params"]["min"] + d["params"]["max"]) / 2
    if d["type"] == "constant":
        return d["params"]["value"]
    if d["type"] == "categorical":
        return d["params"]["categories"][0]
    return None


def get_range(dist: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    if "distribution" not in dist:
        return None
    d = dist["distribution"]
    if d["type"] == "uniform":
        return float(d["params"]["min"]), float(d["params"]["max"])
    if d["type"] == "constant":
        value = float(d["params"]["value"])
        return value, value
    return None


def replace_with_medians(obj: Any) -> Any:
    if isinstance(obj, dict):
        if "distribution" in obj:
            return get_median(obj)
        return {k: replace_with_medians(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [replace_with_medians(v) for v in obj]
    return obj


def _precision_from_range(min_value: float, max_value: float) -> int:
    if float(min_value).is_integer() and float(max_value).is_integer():
        return 0
    span = abs(max_value - min_value)
    if span >= 100:
        return 1
    if span >= 10:
        return 2
    if span >= 1:
        return 3
    return 4


def _step_from_range(min_value: float, max_value: float, precision: int) -> float:
    span = abs(max_value - min_value)
    if span == 0:
        return 1.0 if precision == 0 else round(max(10 ** (-precision), 0.001), precision)
    if precision == 0:
        return 1.0
    candidate = span / 200.0
    floor_step = 10 ** (-min(precision, 4))
    step = max(candidate, floor_step)
    return round(step, precision)


def build_parameter_specs(base_config: Dict[str, Any]) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for name, path in PARAMETERS:
        dist_obj = get_nested(base_config, path)
        value_range = get_range(dist_obj)
        if value_range is None:
            continue
        min_value, max_value = value_range
        default_value = float(get_median(dist_obj))
        precision = _precision_from_range(min_value, max_value)
        step = _step_from_range(min_value, max_value, precision)
        specs.append(
            {
                "name": name,
                "path": path,
                "min": float(min_value),
                "max": float(max_value),
                "default": float(default_value),
                "step": float(step),
                "precision": precision,
                "is_integer": float(min_value).is_integer() and float(max_value).is_integer(),
            }
        )
    return specs


def _record_key(path: Path) -> str:
    resolved = str(path.resolve())
    return hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:12]


def _find_image_for_stem(stem: str, parent: Path) -> Optional[Path]:
    for extension in (".jpeg", ".jpg", ".png"):
        candidate = parent / f"{stem}_0000{extension}"
        if candidate.exists():
            return candidate
    return None


def _build_value_signature(values: Dict[str, Any], specs: List[Dict[str, Any]]) -> Tuple[float, ...]:
    return tuple(float(values[spec["name"]]) for spec in specs)


def _normalize_distance(current: Dict[str, Any], candidate: Dict[str, Any], specs: List[Dict[str, Any]]) -> float:
    score = 0.0
    for spec in specs:
        span = spec["max"] - spec["min"]
        current_value = float(current[spec["name"]])
        candidate_value = float(candidate[spec["name"]])
        if span == 0:
            score += abs(current_value - candidate_value)
        else:
            score += ((current_value - candidate_value) / span) ** 2
    return float(np.sqrt(score))


def _summarize_record(record: Dict[str, Any], max_parts: int = 3) -> str:
    parts = []
    for index, spec in enumerate(record["specs"]):
        if index >= max_parts:
            break
        parts.append(f"{spec['name']}: {record['values'][spec['name']]:.3f}")
    if len(record["specs"]) > max_parts:
        parts.append("...")
    return " • ".join(parts)


def refresh_cache_index() -> None:
    output_root = APP_STATE["output_root"]
    specs = APP_STATE["parameter_specs"]
    records: List[Dict[str, Any]] = []
    cache_by_id: Dict[str, Dict[str, Any]] = {}

    if output_root is None or not output_root.exists():
        APP_STATE["cache_records"] = []
        APP_STATE["cache_by_id"] = {}
        return

    for config_path in sorted(output_root.rglob("*.json")):
        if config_path.name == DEFAULT_PARAMS_DEBUG.name:
            continue

        try:
            with config_path.open("r", encoding="utf-8") as handle:
                config = json.load(handle)
        except Exception:
            continue

        try:
          values = {
            spec["name"]: _canonicalize_param_value(spec["name"], get_nested(config, spec["path"]))
            for spec in specs
          }
        except Exception:
            continue

        image_path = _find_image_for_stem(config_path.stem, config_path.parent)
        if image_path is None:
            continue

        record_id = _record_key(config_path)
        record = {
            "id": record_id,
            "name": config_path.stem,
          "config_path": str(config_path.resolve()),
          "image_path": str(image_path.resolve()),
            "image_url": f"/image/{record_id}",
            "values": values,
            "specs": specs,
            "summary": _summarize_record({"values": values, "specs": specs}),
        }
        records.append(record)
        cache_by_id[record_id] = record

    APP_STATE["cache_records"] = records
    APP_STATE["cache_by_id"] = cache_by_id


def refresh_analysis_index() -> None:
    output_root = APP_STATE["output_root"]
    qwen_maps: Dict[str, str] = {}
    dino_maps: Dict[str, str] = {}
    qwen_paths: Dict[str, str] = {}
    dino_paths: Dict[str, str] = {}
    interaction_payload: Dict[str, Dict[str, Dict[str, Any]]] = {}
    interaction_paths: Dict[str, Dict[str, Dict[str, str]]] = {}
    embedding_payload: Dict[str, Dict[str, Dict[str, Any]]] = {}
    embedding_paths: Dict[str, Dict[str, Dict[str, str]]] = {}
    artifacts_payload: Dict[str, Any] = {}
    artifact_paths: Dict[str, str] = {}
    report_path = None

    if output_root is None:
      APP_STATE["analysis"] = {"qwen": {}, "dino": {}, "interaction_effect": {}, "embeddings": {}, "artifacts": {}, "report_path": None}
      APP_STATE["analysis_image_paths"] = {"qwen": {}, "dino": {}}
      APP_STATE["analysis_interaction_paths"] = {}
      APP_STATE["analysis_embedding_paths"] = {}
      APP_STATE["analysis_artifact_paths"] = {}
      APP_STATE["embedding_runtime_cache"] = {}
      return

    analysis_root = output_root / "analysis"
    report_file = analysis_root / "model_parameter_analysis.json"
    if not report_file.exists():
      APP_STATE["analysis"] = {"qwen": {}, "dino": {}, "interaction_effect": {}, "embeddings": {}, "artifacts": {}, "report_path": None}
      APP_STATE["analysis_image_paths"] = {"qwen": {}, "dino": {}}
      APP_STATE["analysis_interaction_paths"] = {}
      APP_STATE["analysis_embedding_paths"] = {}
      APP_STATE["analysis_artifact_paths"] = {}
      APP_STATE["embedding_runtime_cache"] = {}
      return

    try:
      with report_file.open("r", encoding="utf-8") as handle:
        report = json.load(handle)
      report_path = str(report_file)
    except Exception:
      APP_STATE["analysis"] = {"qwen": {}, "dino": {}, "interaction_effect": {}, "embeddings": {}, "artifacts": {}, "report_path": None}
      APP_STATE["analysis_image_paths"] = {"qwen": {}, "dino": {}}
      APP_STATE["analysis_interaction_paths"] = {}
      APP_STATE["analysis_embedding_paths"] = {}
      APP_STATE["analysis_artifact_paths"] = {}
      APP_STATE["embedding_runtime_cache"] = {}
      return

    def _collect(model_key: str, map_key: str, url_store: Dict[str, str], path_store: Dict[str, str]) -> None:
        model_blob = report.get(model_key) or {}
        params_blob = model_blob.get("parameters") if isinstance(model_blob, dict) else None
        if not isinstance(params_blob, dict):
            return
        for param_name, payload in params_blob.items():
            if not isinstance(payload, dict):
                continue
            image_path = payload.get(map_key)
            if not image_path:
                continue
            image_file = Path(image_path)
            if not image_file.exists():
                continue
            slug = sanitize_name(param_name)
            path_store[slug] = str(image_file)
            url_store[param_name] = f"/analysis-image/{model_key}/{slug}"

    _collect("qwen3vl", "attention_map", qwen_maps, qwen_paths)
    _collect("dinov2", "token_saliency_map", dino_maps, dino_paths)

    def _collect_interaction(model_key: str) -> None:
      model_blob = report.get(model_key) if isinstance(report, dict) else None
      interaction_blob = model_blob.get("interaction_effect") if isinstance(model_blob, dict) else None
      if not isinstance(interaction_blob, dict):
        return

      model_payload: Dict[str, Dict[str, Any]] = {}
      model_paths: Dict[str, Dict[str, str]] = {}
      for layer_key, source_payload in interaction_blob.items():
        if not isinstance(source_payload, dict):
          continue
        payload_copy = copy.deepcopy(source_payload)
        source_paths: Dict[str, str] = {}
        pairs_blob = payload_copy.get("pairs") if isinstance(payload_copy.get("pairs"), dict) else None
        if isinstance(pairs_blob, dict):
          for pair_key, payload in pairs_blob.items():
            if not isinstance(payload, dict):
              continue
            heatmap_path = payload.get("heatmap")
            if not heatmap_path:
              continue
            heatmap_file = Path(heatmap_path)
            if not heatmap_file.exists():
              continue
            source_paths[pair_key] = str(heatmap_file)
            payload["heatmap_path"] = str(heatmap_file)
            payload["heatmap"] = f"/analysis-interaction/{model_key}/{layer_key}/{pair_key}"

        model_payload[layer_key] = payload_copy
        model_paths[layer_key] = source_paths

      if model_payload:
        interaction_payload[model_key] = model_payload
      if model_paths:
        interaction_paths[model_key] = model_paths

    _collect_interaction("dinov2")
    _collect_interaction("qwen3vl")

    def _collect_embeddings(model_key: str) -> None:
      model_blob = report.get(model_key) if isinstance(report, dict) else None
      embeddings_blob = model_blob.get("embeddings") if isinstance(model_blob, dict) else None
      if not isinstance(embeddings_blob, dict):
        return

      model_payload: Dict[str, Dict[str, Any]] = {}
      model_paths: Dict[str, Dict[str, str]] = {}
      for layer_key, source_payload in embeddings_blob.items():
        if not isinstance(source_payload, dict):
          continue
        payload_copy = copy.deepcopy(source_payload)

        npy_path = payload_copy.get("embedding_npy")
        jsonl_path = payload_copy.get("embedding_jsonl")
        image_paths = payload_copy.get("image_paths")
        if not npy_path:
          continue

        npy_file = Path(npy_path)
        if not npy_file.exists():
          continue

        payload_copy["embedding_url"] = f"/analysis-embedding/{model_key}/{layer_key}"
        if jsonl_path:
          jsonl_file = Path(jsonl_path)
          if jsonl_file.exists():
            payload_copy["embedding_jsonl_url"] = f"/analysis-embedding/{model_key}/{layer_key}/manifest"
            model_paths.setdefault(layer_key, {})["embedding_jsonl"] = str(jsonl_file)

        payload_copy["embedding_npy_path"] = str(npy_file)
        payload_copy["embedding_npy"] = str(npy_file)
        if isinstance(image_paths, list):
          payload_copy["image_paths"] = image_paths

        model_payload[layer_key] = payload_copy
        model_paths.setdefault(layer_key, {})["embedding_npy"] = str(npy_file)

      if model_payload:
        embedding_payload[model_key] = model_payload
      if model_paths:
        embedding_paths[model_key] = model_paths

    _collect_embeddings("dinov2")
    _collect_embeddings("qwen3vl")

    artifacts_blob = report.get("artifacts") if isinstance(report, dict) else None
    if isinstance(artifacts_blob, dict):
      rows = artifacts_blob.get("linear_probe_rows")
      if isinstance(rows, list):
        artifacts_payload["linear_probe_rows"] = rows

      csv_path = artifacts_blob.get("linear_probe_table_csv")
      if csv_path:
        csv_file = Path(csv_path)
        if csv_file.exists():
          artifact_paths["linear_probe_table_csv"] = str(csv_file)
          artifacts_payload["linear_probe_table_csv_url"] = "/analysis-artifact/linear_probe_table_csv"

      plots_blob = artifacts_blob.get("linear_probe_plots")
      if isinstance(plots_blob, dict):
        plot_urls: Dict[str, str] = {}
        for plot_name, plot_path in plots_blob.items():
          if not plot_path:
            continue
          plot_file = Path(plot_path)
          if not plot_file.exists():
            continue
          artifact_key = f"linear_probe_plot_{sanitize_name(plot_name)}"
          artifact_paths[artifact_key] = str(plot_file)
          plot_urls[plot_name] = f"/analysis-artifact/{artifact_key}"
        if plot_urls:
          artifacts_payload["linear_probe_plot_urls"] = plot_urls

      # Compatible with current writer keys (no nested linear_probe_plots map).
      for key, label in (("linear_probe_r2_png", "linear_probe_r2"), ("linear_probe_rmse_png", "linear_probe_rmse")):
        plot_path = artifacts_blob.get(key)
        if not plot_path:
          continue
        plot_file = Path(plot_path)
        if not plot_file.exists():
          continue
        artifact_key = f"linear_probe_plot_{sanitize_name(label)}"
        artifact_paths[artifact_key] = str(plot_file)
        artifacts_payload.setdefault("linear_probe_plot_urls", {})[label] = f"/analysis-artifact/{artifact_key}"

    APP_STATE["analysis"] = {
        "qwen": qwen_maps,
        "dino": dino_maps,
      "interaction_effect": interaction_payload,
      "embeddings": embedding_payload,
      "artifacts": artifacts_payload,
        "report_path": report_path,
    }
    APP_STATE["analysis_image_paths"] = {
        "qwen3vl": qwen_paths,
        "dinov2": dino_paths,
    }
    APP_STATE["analysis_interaction_paths"] = interaction_paths
    APP_STATE["analysis_embedding_paths"] = embedding_paths
    APP_STATE["analysis_artifact_paths"] = artifact_paths
    APP_STATE["embedding_runtime_cache"] = {}

def _move_with_dedup(src: Path, dst_dir: Path) -> Path:
    target = dst_dir / src.name
    if not target.exists():
        src.rename(target)
        return target

    stem = src.stem
    suffix = src.suffix
    counter = 1
    while True:
        candidate = dst_dir / f"{stem}_migrated{counter}{suffix}"
        if not candidate.exists():
            src.rename(candidate)
            return candidate
        counter += 1


def migrate_legacy_manual_renders(output_root: Path, manual_root: Path) -> None:
    # Keep all renders in one place for easier cache browsing.
    if output_root.resolve() == manual_root.resolve() or not manual_root.exists():
        return

    for file_path in sorted(manual_root.glob("*")):
      if file_path.is_file():
        _move_with_dedup(file_path, output_root)

    try:
      manual_root.rmdir()
    except OSError:
      # Directory may still contain unexpected files.
      pass


def _build_current_config(values: Dict[str, Any]) -> Dict[str, Any]:
  config = copy.deepcopy(APP_STATE["median_config"])
  for spec in APP_STATE["all_parameter_specs"]:
    value = values[spec["name"]]
    if spec["is_integer"] and float(value).is_integer():
      value = int(round(float(value)))
    set_nested(config, spec["path"], value)
  config["seed"] = 42
  return config


def _current_values_from_request(payload: Dict[str, Any]) -> Dict[str, float]:
  values = payload.get("values", {}) or {}
  current = {}
  for spec in APP_STATE["all_parameter_specs"]:
    if spec["name"] in values:
      current[spec["name"]] = _canonicalize_param_value(spec["name"], values[spec["name"]])
    else:
      current[spec["name"]] = _canonicalize_param_value(spec["name"], spec["default"])
  return current


def _median_values() -> Dict[str, float]:
  current = {}
  for spec in APP_STATE["all_parameter_specs"]:
    current[spec["name"]] = _canonicalize_param_value(spec["name"], spec["default"])
  return current


def _render_job_key() -> str:
    return uuid.uuid4().hex[:12]


def _parse_progress_line(line: str) -> Optional[float]:
    percent_matches = re.findall(r"(\d+(?:\.\d+)?)\s*%", line)
    if percent_matches:
        try:
            return max(0.0, min(100.0, float(percent_matches[-1])))
        except Exception:
            return None

    fraction_match = re.search(r"\[(\d+)\s*/\s*(\d+)\]", line)
    if fraction_match:
        current = float(fraction_match.group(1))
        total = float(fraction_match.group(2))
        if total > 0:
            return max(0.0, min(100.0, 100.0 * current / total))
    return None


def _append_job_log(job: Dict[str, Any], line: str) -> None:
    logs = job.setdefault("logs", [])
    logs.append(line)
    if len(logs) > 80:
        del logs[:-80]


def _finalize_render_record(image_path: Path, current_values: Dict[str, float], stem: str) -> Dict[str, Any]:
    record = None
    for candidate in APP_STATE["cache_records"]:
        if Path(candidate["image_path"]).resolve() == image_path.resolve():
            record = candidate
            break

    if record is not None:
        return record

    record_id = _record_key(image_path)
    record = {
        "id": record_id,
        "name": stem,
      "config_path": str(image_path.with_suffix(".json").resolve()),
      "image_path": str(image_path.resolve()),
        "image_url": f"/image/{record_id}",
        "values": current_values,
        "specs": APP_STATE["all_parameter_specs"],
        "summary": _summarize_record({"values": current_values, "specs": APP_STATE["all_parameter_specs"]}),
    }
    APP_STATE["cache_by_id"][record_id] = record
    APP_STATE["cache_records"].insert(0, record)
    return record


def _run_render_job(job_id: str, current_values: Dict[str, float]) -> None:
    job = APP_STATE["render_jobs"][job_id]
    render_root = APP_STATE["manual_render_root"]
    render_root.mkdir(parents=True, exist_ok=True)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    digest = hashlib.sha1(json.dumps(current_values, sort_keys=True).encode("utf-8")).hexdigest()[:8]
    stem = f"manual_{stamp}_{digest}"
    config = _build_current_config(current_values)
    config_path = render_root / f"{stem}.json"

    with APP_STATE["state_lock"]:
        job.update(
            {
                "status": "running",
                "percent": 0.0,
                "message": "Launching Helios...",
                "stem": stem,
                "config_path": str(config_path),
                "render_root": str(render_root),
            }
        )

    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    command = [
        str(APP_STATE["executable"]),
        "-f",
        str(config_path.resolve()),
        "-o",
        str(render_root.resolve()),
        "-n",
        stem,
        "-i",
        "1",
        "--radiation",
        "true",
    ]

    try:
        process = subprocess.Popen(
            command,
            cwd=str(APP_STATE["executable"].parent.resolve()),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except Exception as exc:
        with APP_STATE["state_lock"]:
            job.update({"status": "failed", "message": str(exc), "percent": 0.0})
        return

    last_output = ""
    assert process.stdout is not None
    for raw_line in iter(process.stdout.readline, ""):
        if raw_line == "" and process.poll() is not None:
            break
        line = raw_line.rstrip()
        if not line:
            continue
        last_output = line
        progress = _parse_progress_line(line)
        with APP_STATE["state_lock"]:
            job["message"] = line[-240:]
            _append_job_log(job, line)
            if progress is not None:
                job["percent"] = progress

    return_code = process.wait()

    if return_code != 0:
        with APP_STATE["state_lock"]:
            job.update(
                {
                    "status": "failed",
                    "message": last_output or "Helios render failed.",
                    "percent": job.get("percent", 0.0),
                    "return_code": return_code,
                }
            )
        return

    image_path = _find_image_for_stem(stem, render_root)
    if image_path is None:
        with APP_STATE["state_lock"]:
            job.update(
                {
                    "status": "failed",
                    "message": "Helios finished but no image was written.",
                    "return_code": return_code,
                }
            )
        return

    refresh_cache_index()
    refresh_analysis_index()
    record = _finalize_render_record(image_path, current_values, stem)

    with APP_STATE["state_lock"]:
        job.update(
            {
                "status": "completed",
                "message": "Helios render completed.",
                "percent": 100.0,
                "return_code": 0,
                "image_path": str(image_path),
                "image_url": record["image_url"],
                "record_id": record["id"],
                "record": _record_payload(record),
            }
        )


def _start_render_job(current_values: Dict[str, float]) -> Dict[str, Any]:
    job_id = _render_job_key()
    job = {
        "job_id": job_id,
        "status": "queued",
        "percent": 0.0,
        "message": "Queued for render.",
        "logs": [],
        "created_at": time.time(),
        "image_path": None,
        "image_url": None,
        "record_id": None,
    }
    with APP_STATE["state_lock"]:
        APP_STATE["render_jobs"][job_id] = job

    worker = threading.Thread(target=_run_render_job, args=(job_id, current_values), daemon=True)
    worker.start()
    return job


def _closest_cached_record(current_values: Dict[str, float]) -> Optional[Dict[str, Any]]:
    if not APP_STATE["cache_records"]:
        return None
    best_record = None
    best_score = None
    for record in APP_STATE["cache_records"]:
        score = _normalize_distance(current_values, record["values"], APP_STATE["parameter_specs"])
        if best_score is None or score < best_score:
            best_score = score
            best_record = record
    if best_record is None:
        return None
    selected = dict(best_record)
    selected["distance"] = float(best_score)
    return selected


def _spec_by_name(name: str) -> Optional[Dict[str, Any]]:
    for spec in APP_STATE["all_parameter_specs"]:
        if spec["name"] == name:
            return spec
    return None


def _approx_equal(spec: Dict[str, Any], left: float, right: float) -> bool:
    precision = int(spec.get("precision", 3))
    step = float(spec.get("step", 0.0) or 0.0)
    precision_eps = 10 ** (-min(precision + 1, 6))
    step_eps = abs(step) * 0.55 if step > 0 else 0.0
    tolerance = max(precision_eps, step_eps, 1e-6)
    return abs(float(left) - float(right)) <= tolerance


def _sorted_unique_values(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> List[float]:
    precision = int(spec.get("precision", 3))
    values = []
    for record in records:
        value = record.get("values", {}).get(spec["name"])
        if isinstance(value, (int, float)) and np.isfinite(value):
            values.append(round(float(value), precision))
    return sorted(set(values))


def _distance_over_specs(current_values: Dict[str, float], candidate_values: Dict[str, Any], specs: List[Dict[str, Any]]) -> float:
    score = 0.0
    for spec in specs:
        span = float(spec["max"]) - float(spec["min"])
        left = float(current_values[spec["name"]])
        right = float(candidate_values[spec["name"]])
        if span == 0:
            score += abs(left - right)
        else:
            score += ((left - right) / span) ** 2
    return float(np.sqrt(score))


def _normalized_path_key(path_like: str) -> Optional[str]:
    if not path_like:
        return None
    try:
        return str(Path(path_like).expanduser().resolve())
    except Exception:
        return str(path_like)


def _cosine_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> Optional[float]:
    try:
        a = np.asarray(vec_a, dtype=np.float32)
        b = np.asarray(vec_b, dtype=np.float32)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if not np.isfinite(denom) or denom <= 0:
            return None
        cosine = float(np.dot(a, b) / denom)
        cosine = max(-1.0, min(1.0, cosine))
        return float(1.0 - cosine)
    except Exception:
        return None


def _values_key(values: Dict[str, Any]) -> Optional[Tuple[Tuple[str, float], ...]]:
    if not isinstance(values, dict) or not values:
        return None
    items: List[Tuple[str, float]] = []
    for key in sorted(values.keys()):
        value = values.get(key)
        if not isinstance(value, (int, float)) or not np.isfinite(value):
            continue
        items.append((str(key), round(float(value), 6)))
    if not items:
        return None
    return tuple(items)


def _load_embedding_runtime_bundle(model_key: str, layer_key: str) -> Optional[Dict[str, Any]]:
    cache_key = f"{model_key}:{layer_key}"
    with APP_STATE["state_lock"]:
        cached = APP_STATE.get("embedding_runtime_cache", {}).get(cache_key)
        if isinstance(cached, dict):
            return cached

    model_blob = APP_STATE.get("analysis", {}).get("embeddings", {}).get(model_key, {})
    layer_blob = model_blob.get(layer_key, {}) if isinstance(model_blob, dict) else {}
    if not isinstance(layer_blob, dict):
        return None

    npy_path = layer_blob.get("embedding_npy") or layer_blob.get("embedding_npy_path")
    if not npy_path:
        return None

    npy_file = Path(npy_path)
    if not npy_file.exists():
        return None

    try:
        vectors = np.load(str(npy_file), mmap_mode="r")
    except Exception:
        return None

    index_by_path: Dict[str, int] = {}
    index_by_values: Dict[Tuple[Tuple[str, float], ...], int] = {}
    image_paths = layer_blob.get("image_paths")
    if isinstance(image_paths, list):
        for idx, image_path in enumerate(image_paths):
            key = _normalized_path_key(str(image_path))
            if key:
                index_by_path[key] = idx

    layer_path_blob = APP_STATE.get("analysis_embedding_paths", {}).get(model_key, {}).get(layer_key, {})
    jsonl_path = layer_path_blob.get("embedding_jsonl") if isinstance(layer_path_blob, dict) else None
    if jsonl_path and Path(jsonl_path).exists():
      try:
        with Path(jsonl_path).open("r", encoding="utf-8") as handle:
          for line in handle:
            line = line.strip()
            if not line:
              continue
            row = json.loads(line)
            row_index = row.get("row_index")
            image_path = row.get("image_path")
            values = row.get("values")
            if isinstance(row_index, int) and isinstance(image_path, str):
              key = _normalized_path_key(image_path)
              if key:
                index_by_path[key] = row_index
            if isinstance(row_index, int) and isinstance(values, dict):
              value_key = _values_key(values)
              if value_key is not None:
                index_by_values[value_key] = row_index
      except Exception:
        pass

    bundle = {
        "vectors": vectors,
        "index_by_path": index_by_path,
      "index_by_values": index_by_values,
    }
    with APP_STATE["state_lock"]:
        APP_STATE.setdefault("embedding_runtime_cache", {})[cache_key] = bundle
    return bundle


def _record_payload(record: Dict[str, Any], include_image: bool = True) -> Dict[str, Any]:
    payload = {
        "id": record["id"],
        "name": record["name"],
        "config_path": record["config_path"],
        "image_path": record["image_path"],
        "image_url": record["image_url"] if include_image else None,
        "values": record["values"],
        "summary": record["summary"],
    }
    if "distance" in record:
        payload["distance"] = record["distance"]
    return payload

def _bootstrap_state() -> Dict[str, Any]:
    return {
        "config_path": APP_STATE["config_path"],
        "output_root": str(APP_STATE["output_root"]),
        "executable": str(APP_STATE["executable"]),
        "cache_count": len(APP_STATE["cache_records"]),
        "parameter_specs": APP_STATE["parameter_specs"],
        "records": [_record_payload(record) for record in APP_STATE["cache_records"]],
        "analysis": APP_STATE["analysis"],
    }


def _initial_panel_specs() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
  all_specs = APP_STATE["parameter_specs"]
  default_active = [name for name in DEFAULT_ACTIVE_PARAMETER_NAMES if any(spec["name"] == name for spec in all_specs)]
  if not default_active:
    default_active = [spec["name"] for spec in all_specs[: min(6, len(all_specs))]]

  active_set = set(default_active)
  active_specs = [spec for spec in all_specs if spec["name"] in active_set]
  inactive_specs = [spec for spec in all_specs if spec["name"] not in active_set]
  return active_specs, inactive_specs


@app.route("/")
def index() -> str:
    active_specs, inactive_specs = _initial_panel_specs()
    return render_template_string(
        HTML_TEMPLATE,
        initial_state=_bootstrap_state(),
        initial_active_specs=active_specs,
        initial_inactive_specs=inactive_specs,
    )


@app.route("/api/specs")
def api_specs():
    return jsonify(
        {
            "config_path": APP_STATE["config_path"],
            "output_root": str(APP_STATE["output_root"]),
            "executable": str(APP_STATE["executable"]),
            "cache_count": len(APP_STATE["cache_records"]),
            "parameter_specs": APP_STATE["parameter_specs"],
            "analysis": APP_STATE["analysis"],
        }
    )


@app.route("/api/analysis")
def api_analysis():
    refresh_analysis_index()
    return jsonify(APP_STATE["analysis"])


@app.route("/api/cache")
def api_cache():
    return jsonify({"records": [_record_payload(record) for record in APP_STATE["cache_records"]]})


@app.route("/api/cache/<record_id>")
def api_cache_record(record_id: str):
    record = APP_STATE["cache_by_id"].get(record_id)
    if record is None:
        return jsonify({"error": "Cached record not found."}), 404
    return jsonify(_record_payload(record))


@app.route("/image/<record_id>")
def serve_cached_image(record_id: str):
    record = APP_STATE["cache_by_id"].get(record_id)
    if record is None:
        return jsonify({"error": "Image not found."}), 404
    path = Path(record["image_path"])
    return _optimized_image_response(path)


@app.route("/analysis-image/<model_key>/<param_slug>")
def serve_analysis_image(model_key: str, param_slug: str):
    model_map = APP_STATE["analysis_image_paths"].get(model_key, {})
    image_path = model_map.get(param_slug)
    if not image_path:
      return jsonify({"error": "Analysis image not found."}), 404
    path = Path(image_path)
    return _optimized_image_response(path)


def _serve_interaction_image(model_key: str, layer_key: str, pair_key: str):
  model_map = APP_STATE.get("analysis_interaction_paths", {}).get(model_key, {})
  layer_map = model_map.get(layer_key, {}) if isinstance(model_map, dict) else {}
  image_path = layer_map.get(pair_key)
  if not image_path:
    return jsonify({"error": "Interaction analysis image not found."}), 404
  path = Path(image_path)
  return _optimized_image_response(path)


def _serve_embedding_asset(model_key: str, layer_key: str, asset_name: str):
  model_map = APP_STATE.get("analysis_embedding_paths", {}).get(model_key, {})
  layer_map = model_map.get(layer_key, {}) if isinstance(model_map, dict) else {}
  asset_path = layer_map.get(asset_name)
  if not asset_path:
    return jsonify({"error": "Embedding asset not found."}), 404
  path = Path(asset_path)
  if not path.exists():
    return jsonify({"error": "Embedding asset file missing."}), 404
  suffix = path.suffix.lower()
  if suffix == ".npy":
    mime = "application/octet-stream"
  elif suffix == ".jsonl":
    mime = "application/x-ndjson"
  else:
    mime = "application/octet-stream"
  return send_file(str(path), mimetype=mime)


@app.route("/analysis-interaction/<source_key>/<pair_key>")
def serve_analysis_interaction_image_legacy(source_key: str, pair_key: str):
  model_key, _, layer_key = source_key.partition(":")
  if not layer_key:
    layer_key = "embedding"
  return _serve_interaction_image(model_key, layer_key, pair_key)


@app.route("/analysis-interaction/<model_key>/<layer_key>/<pair_key>")
def serve_analysis_interaction_image(model_key: str, layer_key: str, pair_key: str):
  return _serve_interaction_image(model_key, layer_key, pair_key)


@app.route("/analysis-embedding/<model_key>/<layer_key>")
def serve_analysis_embedding(model_key: str, layer_key: str):
  return _serve_embedding_asset(model_key, layer_key, "embedding_npy")


@app.route("/analysis-embedding/<model_key>/<layer_key>/manifest")
def serve_analysis_embedding_manifest(model_key: str, layer_key: str):
  return _serve_embedding_asset(model_key, layer_key, "embedding_jsonl")


@app.route("/analysis-artifact/<artifact_key>")
def serve_analysis_artifact(artifact_key: str):
    artifact_map = APP_STATE.get("analysis_artifact_paths", {})
    artifact_path = artifact_map.get(artifact_key)
    if not artifact_path:
        return jsonify({"error": "Analysis artifact not found."}), 404
    path = Path(artifact_path)
    if not path.exists():
        return jsonify({"error": "Analysis artifact file missing."}), 404
    suffix = path.suffix.lower()
    if suffix == ".png":
        mime = "image/png"
    elif suffix == ".jpg":
        mime = "image/jpg"
    elif suffix == ".jpeg":
        mime = "image/jpeg"
    elif suffix == ".csv":
        mime = "text/csv"
    else:
        mime = "application/octet-stream"
    return send_file(str(path), mimetype=mime)


@app.route("/api/preview", methods=["POST"])
def api_preview():
    payload = request.get_json(force=True, silent=True) or {}
    current_values = _current_values_from_request(payload)
    if payload.get("refresh_cache"):
        refresh_cache_index()
        refresh_analysis_index()

    best_record = _closest_cached_record(current_values)
    if best_record is None:
        return jsonify(
            {
                "mode": "idle",
                "message": "No cached records are available yet.",
                "best_record": None,
                "image_url": None,
                "render_path": None,
            }
        )

    return jsonify(
        {
            "mode": "cached",
            "message": f'Loaded nearest cached record "{best_record["name"]}".',
            "best_record": _record_payload(best_record),
            "image_url": best_record["image_url"],
            "render_path": best_record["image_path"],
        }
    )


@app.route("/api/render", methods=["POST"])
def api_render():
    payload = request.get_json(force=True, silent=True) or {}
    current_values = _current_values_from_request(payload)
    job = _start_render_job(current_values)
    return jsonify(
        {
            "job_id": job["job_id"],
            "status": job["status"],
            "message": job["message"],
            "percent": job["percent"],
        }
    )


@app.route("/api/render/<job_id>")
def api_render_status(job_id: str):
    job = APP_STATE["render_jobs"].get(job_id)
    if job is None:
        return jsonify({"error": "Render job not found."}), 404
    return jsonify(job)


@app.route("/api/median-distance-grid", methods=["POST"])
@app.route("/api/bivariate-grid", methods=["POST"])
def api_bivariate_grid():
    payload = request.get_json(force=True, silent=True) or {}
    current_values = _current_values_from_request(payload)
    x_param = payload.get("x_param")
    y_param = payload.get("y_param")
    interaction_model = payload.get("interaction_model")
    interaction_layer = payload.get("interaction_layer")
    baseline_record_id = payload.get("baseline_record_id")

    if not isinstance(x_param, str) or not isinstance(y_param, str):
        return jsonify({"error": "x_param and y_param are required."}), 400
    if x_param == y_param:
        return jsonify({"error": "x_param and y_param must be different."}), 400

    x_spec = _spec_by_name(x_param)
    y_spec = _spec_by_name(y_param)
    if x_spec is None or y_spec is None:
        return jsonify({"error": "Invalid x_param or y_param."}), 400

    records = APP_STATE["cache_records"]
    x_values = _sorted_unique_values(records, x_spec)
    y_values = _sorted_unique_values(records, y_spec)

    other_specs = [
        spec for spec in APP_STATE["all_parameter_specs"]
        if spec["name"] not in (x_param, y_param)
    ]

    embedding_bundle = None
    baseline_index = None
    baseline_record = None
    baseline_source = "median"

    def _row_index_for_record(record: Optional[Dict[str, Any]]) -> Optional[int]:
      if embedding_bundle is None or not isinstance(record, dict):
        return None
      record_key = _normalized_path_key(str(record.get("image_path") or ""))
      if record_key:
        idx = embedding_bundle.get("index_by_path", {}).get(record_key)
        if isinstance(idx, int):
          return idx
      values_key = _values_key(record.get("values") or {})
      if values_key is not None:
        idx = embedding_bundle.get("index_by_values", {}).get(values_key)
        if isinstance(idx, int):
          return idx
      return None

    if isinstance(interaction_model, str) and isinstance(interaction_layer, str):
        embedding_bundle = _load_embedding_runtime_bundle(interaction_model, interaction_layer)
        if isinstance(baseline_record_id, str) and baseline_record_id:
            baseline_record = APP_STATE.get("cache_by_id", {}).get(baseline_record_id)
            if isinstance(baseline_record, dict):
                baseline_source = "selected"
        if baseline_record is None:
            baseline_values = _median_values()
            baseline_record = _closest_cached_record(baseline_values)
        baseline_index = _row_index_for_record(baseline_record)
        if baseline_index is None and embedding_bundle is not None:
          baseline_values = _median_values()
          baseline_record = _closest_cached_record(baseline_values)
          baseline_source = "median"
          baseline_index = _row_index_for_record(baseline_record)

    rows = []
    for y in y_values:
        row_cells = []
        for x in x_values:
            best_record = None
            best_score = None
            for record in records:
                values = record.get("values", {})
                if x_param not in values or y_param not in values:
                    continue
                if not _approx_equal(x_spec, values[x_param], x):
                    continue
                if not _approx_equal(y_spec, values[y_param], y):
                    continue
                score = _distance_over_specs(current_values, values, other_specs)
                if best_score is None or score < best_score:
                    best_score = score
                    best_record = record

            if best_record is None:
                row_cells.append(None)
            else:
                dynamic_distance = None
                if embedding_bundle is not None and baseline_index is not None:
                    row_index = _row_index_for_record(best_record)
                    vectors = embedding_bundle.get("vectors")
                    try:
                        if isinstance(row_index, int) and isinstance(baseline_index, int) and vectors is not None:
                            if 0 <= row_index < len(vectors) and 0 <= baseline_index < len(vectors):
                                dynamic_distance = _cosine_distance(vectors[baseline_index], vectors[row_index])
                    except Exception:
                        dynamic_distance = None

                row_cells.append(
                    {
                        "record_id": best_record["id"],
                        "name": best_record["name"],
                        "image_url": best_record["image_url"],
                        "distance": best_score,
                        "embedding_distance_dynamic": dynamic_distance,
                    }
                )
        rows.append({"y": y, "cells": row_cells})

    return jsonify(
        {
            "x_param": x_param,
            "y_param": y_param,
            "x_values": x_values,
            "y_values": y_values,
            "rows": rows,
            "dynamic_baseline": _record_payload(baseline_record, include_image=False) if isinstance(baseline_record, dict) else None,
            "dynamic_baseline_source": baseline_source,
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive web UI for visualizing Helios parameters.")
    parser.add_argument("--config", type=Path, default=DEFAULT_PARAMS_DEBUG, help="Path to the debug JSON config.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Folder containing cached sweep outputs.")
    parser.add_argument(
        "--manual-render-root",
        type=Path,
        default=None,
        help="Optional folder for manual Helios renders (default: same as --output-root).",
    )
    parser.add_argument("--executable", type=Path, default=DEFAULT_EXECUTABLE, help="Helios executable path.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface for the Flask app.")
    parser.add_argument("--port", type=int, default=7071, help="Port for the Flask app.")
    parser.add_argument("--debug", action="store_true", help="Run Flask in debug mode.")
    return parser.parse_args()


def initialize_app(args: argparse.Namespace) -> None:
    config_path = args.config.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    manual_render_root = (args.manual_render_root or output_root).expanduser().resolve()
    executable_path = args.executable.expanduser().resolve()

    with config_path.open("r", encoding="utf-8") as handle:
        base_config = json.load(handle)

    APP_STATE["config_path"] = str(config_path)
    APP_STATE["base_config"] = base_config
    APP_STATE["median_config"] = replace_with_medians(base_config)
    APP_STATE["all_parameter_specs"] = build_parameter_specs(base_config)
    APP_STATE["parameter_specs"] = APP_STATE["all_parameter_specs"]
    APP_STATE["output_root"] = output_root
    APP_STATE["manual_render_root"] = manual_render_root
    APP_STATE["executable"] = executable_path
    APP_STATE["web_image_cache_root"] = output_root / "compressed"
    legacy_manual_root = output_root / "manual_renders"
    migrate_legacy_manual_renders(output_root, legacy_manual_root)
    refresh_cache_index()
    refresh_analysis_index()


def main() -> None:
    args = parse_args()
    initialize_app(args)
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
