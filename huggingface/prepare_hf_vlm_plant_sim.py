#!/usr/bin/env python3
"""Prepare source-based manifests and optional staged files for HF dataset upload.

Sources
- synthetic: data/raw/2025_Davis/HELIOS_20260215 (JPEG images)
- real: notebooks/evaluation_results/real_ortho_final/qwen3-vl_32b (PNG only)
- initial_plant: data/raw/2025_Davis/real_data/2025-06-06/patches (annotated plots 1-16)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable


SYNTHETIC_REL = Path("data/raw/2025_Davis/HELIOS_20260215/cowpea")
SYNTHETIC_SCENE_REL = Path("data/raw/2025_Davis/HELIOS_20260215")
REAL_REL = Path("notebooks/evaluation_results/results_20260215/real_ortho_final/qwen3-vl_32b")
REAL_GT_REL = Path("data/raw/2025_Davis/real_ortho_chl")
INITIAL_REL = Path("data/raw/2025_Davis/real_data/2025-06-06/patches")


# Match canonical radiometric JPEG: dap_<dap>_plot_<bed>_<tier>_0000.jpeg
# (All synthetic images from the RadiationCamera are inherently radiometric;
#  the legacy _rad suffix was incorrect and those files have been purged from HF.)
SYN_IMAGE_RE = re.compile(r"^dap_(?P<dap>\d+)_plot_(?P<bed>\d+)_(?P<tier>\d+)_0000\.jpe?g$")
SYN_PLANT_XML_RE = re.compile(
    r"^dap_(?P<dap>\d+)_plot_(?P<bed>\d+)_(?P<tier>\d+)_0000_plant_\d+\.xml$"
)
REAL_RE = re.compile(r"^dap_(?P<dap>\d+)_plot_(?P<bed>\d+)_(?P<tier>\d+)_0000\.png$")
INITIAL_JSON_RE = re.compile(r"^dap_(?P<dap>\d+)_plot_(?P<bed>\d+)_(?P<tier>\d+)_orig\.json$")


@dataclass
class Record:
    id: str
    split: str
    source: str
    dap: int
    bed: int
    tier: int
    image_path: str
    annotation_path: str
    scene_json_path: str
    camera_json_path: str
    params_json_path: str
    classes_txt_path: str
    boxes_txt_path: str
    masks_json_path: str
    xml_paths: str
    notes: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Workspace root path (default: inferred from script location)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/hf_vlm_plant_sim"),
        help="Output directory relative to workspace-root unless absolute",
    )
    parser.add_argument(
        "--materialize",
        choices=["none", "copy"],
        default="none",
        help="Materialize dataset files into output-dir/files. Use 'copy' for upload-ready folder.",
    )
    parser.add_argument(
        "--fail-on-missing",
        action="store_true",
        help="Fail if a non-required sidecar file is missing for a sample.",
    )
    return parser.parse_args()


def relative_to_root(path: Path, root: Path) -> str:
    path_resolved = path.resolve()
    root_resolved = root.resolve()
    try:
        return path_resolved.relative_to(root_resolved).as_posix()
    except ValueError:
        return ""


def ensure_existing_dir(path: Path, name: str) -> None:
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(f"Missing {name} directory: {path}")


def maybe_copy_file(src: Path, dst_root: Path, workspace_root: Path, mode: str) -> str:
    rel = relative_to_root(src, workspace_root)
    if mode == "none":
        return rel if rel else src.resolve().as_posix()

    if rel:
        dst = dst_root / "files" / rel
    else:
        # Preserve external absolute path tree under files/external_abs.
        ext_rel = Path("external_abs") / src.resolve().as_posix().lstrip("/")
        dst = dst_root / "files" / ext_rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(src, dst)
    return dst.relative_to(dst_root).as_posix()


def join_optional(paths: Iterable[str]) -> str:
    vals = [p for p in paths if p]
    return "|".join(vals)


def build_synthetic_records(
    synthetic_dir: Path,
    workspace_root: Path,
    out_dir: Path,
    materialize: str,
    fail_on_missing: bool,
) -> list[Record]:
    files = [p for p in synthetic_dir.iterdir() if p.is_file()]
    name_to_path = {p.name: p for p in files}

    # Scene JSON (input params, no _0000 suffix) lives in the parent dir, not the
    # species subdir. The rebuilt renderer (multi-species routing) writes render
    # outputs (images/boxes/masks/camera/params) into the <species>/ subdir but
    # leaves the scene JSON in the parent.
    scene_dir = workspace_root / SYNTHETIC_SCENE_REL
    scene_files = [p for p in scene_dir.iterdir() if p.is_file()] if scene_dir.exists() else []
    scene_name_to_path = {p.name: p for p in scene_files}

    # The renderer writes a single shared classes file (camera_classes.txt) with
    # the 6-class organ scheme, not a per-plot *_classes.txt.
    shared_classes = name_to_path.get("camera_classes.txt")

    xml_index: dict[str, list[Path]] = {}
    for p in files:
        m = SYN_PLANT_XML_RE.match(p.name)
        if not m:
            continue
        key = f"dap_{m.group('dap')}_plot_{m.group('bed')}_{m.group('tier')}_0000"
        xml_index.setdefault(key, []).append(p)

    records: list[Record] = []
    for p in sorted(files):
        m = SYN_IMAGE_RE.match(p.name)
        if not m:
            continue

        dap = int(m.group("dap"))
        bed = int(m.group("bed"))
        tier = int(m.group("tier"))
        base = f"dap_{dap}_plot_{bed}_{tier}_0000"
        scene_base = f"dap_{dap}_plot_{bed}_{tier}"

        sidecars = {
            "scene_json_path": scene_name_to_path.get(f"{scene_base}.json"),
            "camera_json_path": name_to_path.get(f"{base}_camera.json"),
            "params_json_path": name_to_path.get(f"{base}_params.json"),
            "classes_txt_path": shared_classes,
            "boxes_txt_path": name_to_path.get(f"{base}_boxes.txt"),
            "masks_json_path": name_to_path.get(f"{base}_masks.json"),
        }

        missing = [k for k, v in sidecars.items() if v is None]
        if missing and fail_on_missing:
            raise FileNotFoundError(
                f"Synthetic sample {p.name} missing sidecars: {', '.join(missing)}"
            )

        xmls = sorted(xml_index.get(base, []), key=lambda x: x.name)
        xml_paths = [
            maybe_copy_file(x, out_dir, workspace_root, materialize)
            for x in xmls
        ]

        rec = Record(
            id=f"synthetic_dap{dap}_bed{bed}_tier{tier}",
            split="synthetic",
            source="HELIOS_20260215",
            dap=dap,
            bed=bed,
            tier=tier,
            image_path=maybe_copy_file(p, out_dir, workspace_root, materialize),
            annotation_path="",
            scene_json_path=(
                maybe_copy_file(sidecars["scene_json_path"], out_dir, workspace_root, materialize)
                if sidecars["scene_json_path"]
                else ""
            ),
            camera_json_path=(
                maybe_copy_file(sidecars["camera_json_path"], out_dir, workspace_root, materialize)
                if sidecars["camera_json_path"]
                else ""
            ),
            params_json_path=(
                maybe_copy_file(sidecars["params_json_path"], out_dir, workspace_root, materialize)
                if sidecars["params_json_path"]
                else ""
            ),
            classes_txt_path=(
                maybe_copy_file(sidecars["classes_txt_path"], out_dir, workspace_root, materialize)
                if sidecars["classes_txt_path"]
                else ""
            ),
            boxes_txt_path=(
                maybe_copy_file(sidecars["boxes_txt_path"], out_dir, workspace_root, materialize)
                if sidecars["boxes_txt_path"]
                else ""
            ),
            masks_json_path=(
                maybe_copy_file(sidecars["masks_json_path"], out_dir, workspace_root, materialize)
                if sidecars["masks_json_path"]
                else ""
            ),
            xml_paths=join_optional(xml_paths),
            notes=(
                f"missing_sidecars:{','.join(missing)}"
                if missing
                else ""
            ),
        )
        records.append(rec)

    return records


def build_real_records(
    real_dir: Path,
    real_gt_dir: Path | None,
    workspace_root: Path,
    out_dir: Path,
    materialize: str,
) -> list[Record]:
    records: list[Record] = []
    for p in sorted(real_dir.glob("*.png")):
        m = REAL_RE.match(p.name)
        if not m:
            continue

        dap = int(m.group("dap"))
        bed = int(m.group("bed"))
        tier = int(m.group("tier"))
        params_src = real_gt_dir / f"{p.stem}_params.json" if real_gt_dir is not None else None
        has_params = params_src is not None and params_src.exists()
        records.append(
            Record(
                id=f"real_dap{dap}_bed{bed}_tier{tier}",
                split="real",
                source="real_ortho_final_qwen3-vl_32b",
                dap=dap,
                bed=bed,
                tier=tier,
                image_path=maybe_copy_file(p, out_dir, workspace_root, materialize),
                annotation_path="",
                scene_json_path="",
                camera_json_path="",
                params_json_path=(
                    maybe_copy_file(params_src, out_dir, workspace_root, materialize)
                    if has_params
                    else ""
                ),
                classes_txt_path="",
                boxes_txt_path="",
                masks_json_path="",
                xml_paths="",
                notes="with_params_json" if has_params else "png_only",
            )
        )
    return records


def build_initial_records(
    initial_dir: Path,
    workspace_root: Path,
    out_dir: Path,
    materialize: str,
) -> list[Record]:
    records: list[Record] = []
    for p in sorted(initial_dir.glob("*.json")):
        m = INITIAL_JSON_RE.match(p.name)
        if not m:
            continue

        dap = int(m.group("dap"))
        bed = int(m.group("bed"))
        tier = int(m.group("tier"))
        if not (1 <= bed <= 16):
            continue

        image_path = initial_dir / p.name.replace(".json", ".png")
        if not image_path.exists():
            continue

        records.append(
            Record(
                id=f"real_dap10_boxes_dap{dap}_bed{bed}_tier{tier}",
                split="real_dap10_boxes",
                source="real_data_2025-06-06_patches",
                dap=dap,
                bed=bed,
                tier=tier,
                image_path=maybe_copy_file(image_path, out_dir, workspace_root, materialize),
                annotation_path=maybe_copy_file(p, out_dir, workspace_root, materialize),
                scene_json_path="",
                camera_json_path="",
                params_json_path="",
                classes_txt_path="",
                boxes_txt_path="",
                masks_json_path="",
                xml_paths="",
                notes="annotated_only_plots_1_16",
            )
        )

    return records


def write_manifest(records: list[Record], out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(records[0]).keys()) if records else list(Record.__annotations__.keys())

    if out_file.suffix == ".csv":
        with out_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in records:
                writer.writerow(asdict(rec))
        return

    if out_file.suffix == ".jsonl":
        with out_file.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(asdict(rec), ensure_ascii=True) + "\n")
        return

    raise ValueError(f"Unsupported manifest format: {out_file}")


def write_dataset_card(out_dir: Path, summary: dict[str, int], materialize: str) -> None:
    readme = out_dir / "README.md"
    text = f"""---
license: apache-2.0
task_categories:
- image-classification
- object-detection
- image-segmentation
language:
- en
pretty_name: VLM Plant Sim
size_categories:
- 10K<n<100K
tags:
- plant-simulation
- helios
- fspm
- vision-language-models
- cowpea
- agriculture
---

# VLM Plant Sim

Official dataset for **Using Vision Language Foundation Models to Generate Plant Simulation Configurations via In-Context Learning** (arXiv:2603.08930v2).

| | |
|---|---|
| **Paper** | Using Vision Language Foundation Models to Generate Plant Simulation Configurations via In-Context Learning |
| **Authors** | Heesup Yun, Isaac Kazuo Uyehara, Earl Ranario, Lars Lundqvist, Christine H. Diepenbrock, Brian N. Bailey, J. Mason Earles (University of California, Davis) |
| **arXiv** | [2603.08930](https://arxiv.org/abs/2603.08930) · [PDF](https://arxiv.org/pdf/2603.08930) · DOI [10.48550/arXiv.2603.08930](https://doi.org/10.48550/arXiv.2603.08930) |
| **Versions** | [v1](https://arxiv.org/abs/2603.08930v1) (2026-03-09) · [v2](https://arxiv.org/abs/2603.08930v2) (2026-09-22, current) |
| **Code** | [github.com/heesup/vlm-plant-sim](https://github.com/heesup/vlm-plant-sim) |
| **LoRA Weights** | [heesup/gemma4-31b-vlm-plant-sim-lora](https://huggingface.co/heesup/gemma4-31b-vlm-plant-sim-lora) · [heesup/qwen3.5-27b-vlm-plant-sim-lora](https://huggingface.co/heesup/qwen3.5-27b-vlm-plant-sim-lora) |

## Splits & Contents
- `synthetic` ({summary.get('synthetic', 2800)}): Helios 3D cowpea plot simulations (560 plots across 40 beds x 14 tiers x 5 DAPs: 10, 30, 50, 70, 90). Includes radiometric JPEGs (`data/synthetic/`), 6-class organ-level YOLO boxes (`internode`, `petiole`, `leaf`, `floral_bud`, `flower`, `pod`) and COCO segmentation masks (`data/synthetic/annotations/`), scene/camera/params JSONs (`data/synthetic/metadata/`), and plant XMLs (`data/synthetic/xml/`).
- `real` ({summary.get('real', 560)}): 2025 Davis cowpea drone orthophoto patches (`data/real/`, beds 1-8 x 14 tiers x 5 DAPs: 10, 28, 49, 70, 87). Includes:
  - `data/real/metadata/`: 1,120 field ground-truth `*_params.json` configurations covering beds 1-16 (beds 1-8 linked in `manifests/real.*`).
  - `data/real/golden_fewshot_set.json`: Real 3-shot few-shot example set (DAP 10, 49, 87).
  - `data/real/field_sources/`: Field source files (`Davis_2025_Chlorophyll_scaled.csv`, `interpolated_ch_real_ortho_2025.csv`, `Plot-Boundary-WGS84.geojson`, `template.json`).
- `real_dap10_boxes` ({summary.get('initial_plant', 224)}): Annotated DAP 10 LabelMe plant bounding-box subset (`data/initial_plant/`, plots 1-16).
- `twin`: Five real T4 rover cowpea frames (2023) with their refined digital twins (`data/twin/`, see its README).

## Notes
- Real split intentionally excludes model inference outputs (`*.json` and `*.md`) from evaluation runs.
- Initial-plant split includes only samples where both `*_orig.json` and `*_orig.png` exist.
- `data/real/golden_fewshot_set.json` is a fixed evaluation snapshot from the HELIOS_20260215 materialization (DAP 10, 49, 87). `scripts/prompt_generation.py` loads `{{dataset_dir}}/golden_fewshot_set.json` when present and otherwise auto-selects one example per DAP tercile (early/mid/late), so a freshly generated set may differ slightly.
- Materialization mode used for this package: `{materialize}`.

## Files
- `manifests/synthetic.csv` and `manifests/synthetic.jsonl`
- `manifests/real.csv` and `manifests/real.jsonl`
- `manifests/initial_plant.csv` and `manifests/initial_plant.jsonl`
- `summary.json`

## Citation
```bibtex
@article{{yun2026image2plant,
  title={{Using Vision Language Foundation Models to Generate Plant Simulation Configurations via In-Context Learning}},
  author={{Yun, Heesup and Uyehara, Isaac Kazuo and Ranario, Earl and Lundqvist, Lars and Diepenbrock, Christine H. and Bailey, Brian N. and Earles, J. Mason}},
  journal={{arXiv preprint arXiv:2603.08930}},
  year={{2026}},
  eprint={{2603.08930}},
  archivePrefix={{arXiv}},
  primaryClass={{cs.CV}},
  doi={{10.48550/arXiv.2603.08930}},
  url={{https://arxiv.org/abs/2603.08930}}
}}
```
"""
    readme.write_text(text, encoding="utf-8")


def run() -> None:
    args = parse_args()

    workspace_root = args.workspace_root.resolve()
    out_dir = args.output_dir
    if not out_dir.is_absolute():
        out_dir = workspace_root / out_dir
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    synthetic_dir = workspace_root / SYNTHETIC_REL
    real_dir = workspace_root / REAL_REL
    real_gt_dir = workspace_root / REAL_GT_REL
    initial_dir = workspace_root / INITIAL_REL

    ensure_existing_dir(synthetic_dir, "synthetic source")
    ensure_existing_dir(real_dir, "real source")
    ensure_existing_dir(initial_dir, "initial-plant source")

    synthetic = build_synthetic_records(
        synthetic_dir=synthetic_dir,
        workspace_root=workspace_root,
        out_dir=out_dir,
        materialize=args.materialize,
        fail_on_missing=args.fail_on_missing,
    )
    real = build_real_records(
        real_dir=real_dir,
        real_gt_dir=real_gt_dir if real_gt_dir.exists() else None,
        workspace_root=workspace_root,
        out_dir=out_dir,
        materialize=args.materialize,
    )
    initial = build_initial_records(
        initial_dir=initial_dir,
        workspace_root=workspace_root,
        out_dir=out_dir,
        materialize=args.materialize,
    )

    # Remove duplicates conservatively by ID while preserving deterministic order.
    deduped: dict[str, list[Record]] = {}
    for name, rows in (
        ("synthetic", synthetic),
        ("real", real),
        ("initial_plant", initial),
    ):
        seen = set()
        out = []
        for row in rows:
            if row.id in seen:
                continue
            seen.add(row.id)
            out.append(row)
        deduped[name] = out

    manifests_dir = out_dir / "manifests"
    for split_name, records in deduped.items():
        write_manifest(records, manifests_dir / f"{split_name}.csv")
        write_manifest(records, manifests_dir / f"{split_name}.jsonl")

    summary = {
        "synthetic": len(deduped["synthetic"]),
        "real": len(deduped["real"]),
        "initial_plant": len(deduped["initial_plant"]),
        "materialize": args.materialize,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    write_dataset_card(out_dir, summary, args.materialize)

    print(json.dumps(summary, ensure_ascii=True))
    print(f"Prepared manifests at: {out_dir / 'manifests'}")
    if args.materialize != "none":
        print(f"Materialized files at: {out_dir / 'files'}")


if __name__ == "__main__":
    run()
