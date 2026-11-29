#!/usr/bin/env python3
"""Stage the dataset into final repo layout and upload with upload_large_folder.

This uses Hugging Face Hub's resilient large-folder upload path, which persists
resume metadata under `.cache/.huggingface/` inside the staged folder.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from huggingface_hub import HfApi


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
PREPARED_DIR_DEFAULT = WORKSPACE_ROOT / "data/processed/hf_vlm_plant_sim"
STAGE_DIR_DEFAULT = WORKSPACE_ROOT / "data/processed/hf_vlm_plant_sim_stage"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=PREPARED_DIR_DEFAULT,
        help="Prepared dataset folder containing manifests/README/summary.",
    )
    parser.add_argument(
        "--stage-dir",
        type=Path,
        default=STAGE_DIR_DEFAULT,
        help="Local staging folder laid out exactly like the remote repo.",
    )
    parser.add_argument(
        "--repo-id",
        default="heesup/vlm-plant-sim",
        help="Hugging Face dataset repo id (namespace/name)",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create repo as private if it does not exist.",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Revision/branch to upload into.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of workers for upload_large_folder.",
    )
    parser.add_argument(
        "--cleanup-flat-xml-dir",
        action="store_true",
        help="Delete legacy data/synthetic/xml directory before upload.",
    )
    parser.add_argument(
        "--rebuild-stage",
        action="store_true",
        help="Delete and rebuild the staging folder before upload.",
    )
    parser.add_argument(
        "--skip-stage",
        action="store_true",
        help="Skip rebuilding stage and upload existing stage folder as-is.",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Build stage folder but do not perform the upload to Hugging Face.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(__import__("json").loads(line))
    return rows


def resolve_local(path_str: str, prepared_dir: Path | None = None) -> Path | None:
    if not path_str:
        return None
    path = Path(path_str)
    if path.is_absolute() and path.exists():
        return path
    if prepared_dir is not None:
        candidate = prepared_dir / path
        if candidate.exists():
            return candidate
    candidate = WORKSPACE_ROOT / path
    if candidate.exists():
        return candidate
    if path_str.startswith("files/external_abs/"):
        raw_path = Path("/" + path_str[len("files/external_abs/"):])
        if raw_path.exists():
            return raw_path
    return None


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def stage_file(src: Path, dst: Path) -> bool:
    ensure_parent(dst)
    if dst.exists():
        return False
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return True


def xml_repo_path(split: str, name: str) -> str:
    import re

    match = re.match(r"^dap_(\d+)_plot_(\d+)_(\d+)_0000_plant_\d+\.xml$", name)
    if match:
        dap = int(match.group(1))
        plot = int(match.group(2))
        return f"data/{split}/xml/dap_{dap}/plot_{plot}/{name}"
    return f"data/{split}/xml/misc/{name}"


def build_stage(prepared_dir: Path, stage_dir: Path) -> None:
    manifests_dir = prepared_dir / "manifests"
    print(f"[stage] Building stage at: {stage_dir}", flush=True)

    for rel in ["README.md", "summary.json"]:
        src = prepared_dir / rel
        if src.exists():
            stage_file(src, stage_dir / rel)

    for manifest_name in [
        "synthetic.csv",
        "synthetic.jsonl",
        "real.csv",
        "real.jsonl",
        "initial_plant.csv",
        "initial_plant.jsonl",
    ]:
        src = manifests_dir / manifest_name
        if src.exists():
            stage_file(src, stage_dir / "manifests" / manifest_name)

    total_staged_all = 0
    total_missing_all = 0

    for split in ["synthetic", "real", "initial_plant"]:
        print(f"[stage] Processing split: {split}", flush=True)
        manifest = manifests_dir / f"{split}.jsonl"
        rows = read_jsonl(manifest)
        print(f"[stage] {split} rows: {len(rows)}", flush=True)
        split_staged = 0
        split_missing = 0
        for idx, rec in enumerate(rows, start=1):
            image_path = rec.get("image_path", "")
            annotation_path = rec.get("annotation_path", "")
            scene_json_path = rec.get("scene_json_path", "")
            camera_json_path = rec.get("camera_json_path", "")
            params_json_path = rec.get("params_json_path", "")
            boxes_txt_path = rec.get("boxes_txt_path", "")
            classes_txt_path = rec.get("classes_txt_path", "")
            masks_json_path = rec.get("masks_json_path", "")
            xml_paths = rec.get("xml_paths", "")

            if image_path:
                src = resolve_local(image_path, prepared_dir)
                if src is not None:
                    if stage_file(src, stage_dir / f"data/{split}/{src.name}"):
                        split_staged += 1
                else:
                    split_missing += 1
                    if split_missing <= 3:
                        print(f"[stage] WARNING: could not resolve image {image_path}", flush=True)

            for sidecar in [annotation_path, scene_json_path, camera_json_path, params_json_path]:
                if sidecar:
                    src = resolve_local(sidecar, prepared_dir)
                    if src is not None:
                        if stage_file(src, stage_dir / f"data/{split}/metadata/{src.name}"):
                            split_staged += 1
                    else:
                        split_missing += 1

            for sidecar in [boxes_txt_path, classes_txt_path, masks_json_path]:
                if sidecar:
                    src = resolve_local(sidecar, prepared_dir)
                    if src is not None:
                        if stage_file(src, stage_dir / f"data/{split}/annotations/{src.name}"):
                            split_staged += 1
                        if src.name == "camera_classes.txt":
                            if stage_file(src, stage_dir / f"data/{split}/{src.name}"):
                                split_staged += 1
                    else:
                        split_missing += 1

            if xml_paths:
                for xml_path in xml_paths.split("|"):
                    if xml_path:
                        src = resolve_local(xml_path, prepared_dir)
                        if src is not None:
                            if stage_file(src, stage_dir / xml_repo_path(split, src.name)):
                                split_staged += 1
                        else:
                            split_missing += 1

            if idx % 500 == 0:
                print(f"[stage] {split}: {idx}/{len(rows)} rows processed ({split_staged} files staged so far)", flush=True)

        print(f"[stage] Completed split: {split} (newly staged: {split_staged}, missing: {split_missing})", flush=True)
        total_staged_all += split_staged
        total_missing_all += split_missing

    print(f"[stage] Staging complete: total newly staged files={total_staged_all}, missing={total_missing_all}", flush=True)
    if total_missing_all > 0:
        print(f"[stage] WARNING: {total_missing_all} file references could not be resolved!", flush=True)


def run() -> None:
    args = parse_args()
    prepared_dir = args.prepared_dir.resolve()
    stage_dir = args.stage_dir.resolve()
    if not prepared_dir.exists() or not prepared_dir.is_dir():
        raise FileNotFoundError(f"Prepared directory not found: {prepared_dir}")

    api = HfApi()
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="dataset",
        private=args.private,
        exist_ok=True,
    )

    if args.cleanup_flat_xml_dir:
        api.delete_folder(
            path_in_repo="data/synthetic/xml",
            repo_id=args.repo_id,
            repo_type="dataset",
            revision=args.revision,
            commit_message="Remove flat xml directory before large-folder upload",
        )

    if args.rebuild_stage and stage_dir.exists():
        print(f"[stage] Removing existing stage dir: {stage_dir}", flush=True)
        shutil.rmtree(stage_dir)

    if not args.skip_stage:
        stage_dir.mkdir(parents=True, exist_ok=True)
        build_stage(prepared_dir, stage_dir)

    if args.skip_upload:
        print("[upload] --skip-upload set. Staging complete, skipping upload.", flush=True)
        return

    print(f"[upload] Starting upload_large_folder from: {stage_dir}", flush=True)
    print(
        f"[upload] repo={args.repo_id} revision={args.revision} workers={args.num_workers}",
        flush=True,
    )

    api.upload_large_folder(
        repo_id=args.repo_id,
        repo_type="dataset",
        folder_path=stage_dir,
        revision=args.revision,
        num_workers=args.num_workers,
        print_report=True,
        print_report_every=60,
    )
    print("[upload] upload_large_folder completed", flush=True)


if __name__ == "__main__":
    run()
