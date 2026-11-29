#!/usr/bin/env python3
"""Rewrite manifest path fields to Hub-relative repo paths.

Fixes dataset viewer failures caused by absolute local paths in JSONL/CSV manifests.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]
MANIFEST_DIR = WORKSPACE / "data/processed/hf_vlm_plant_sim/manifests"
SPLITS = ["synthetic", "real", "initial_plant"]
XML_RE = re.compile(r"^dap_(?P<dap>\d+)_plot_(?P<plot>\d+)_(?P<loc>\d+)_0000_plant_\d+\.xml$")


def to_repo_path(split: str, field: str, value: str) -> str:
    if not value:
        return ""
    name = Path(value).name

    if field == "image_path":
        return f"data/{split}/{name}"

    if field in {"annotation_path", "scene_json_path", "camera_json_path", "params_json_path"}:
        return f"data/{split}/metadata/{name}"

    if field in {"boxes_txt_path", "classes_txt_path", "masks_json_path"}:
        return f"data/{split}/annotations/{name}"

    return value


def to_repo_xml_paths(split: str, value: str) -> str:
    if not value:
        return ""

    out = []
    for token in value.split("|"):
        token = token.strip()
        if not token:
            continue
        name = Path(token).name
        m = XML_RE.match(name)
        if m:
            dap = int(m.group("dap"))
            plot = int(m.group("plot"))
            out.append(f"data/{split}/xml/dap_{dap}/plot_{plot}/{name}")
        else:
            out.append(f"data/{split}/xml/misc/{name}")
    return "|".join(out)


def fix_jsonl(split: str) -> int:
    path = MANIFEST_DIR / f"{split}.jsonl"
    rows = []
    changed = 0

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)

        for field in [
            "image_path",
            "annotation_path",
            "scene_json_path",
            "camera_json_path",
            "params_json_path",
            "classes_txt_path",
            "boxes_txt_path",
            "masks_json_path",
        ]:
            old = row.get(field, "")
            new = to_repo_path(split, field, old)
            if new != old:
                row[field] = new
                changed += 1

        old_xml = row.get("xml_paths", "")
        new_xml = to_repo_xml_paths(split, old_xml)
        if new_xml != old_xml:
            row["xml_paths"] = new_xml
            changed += 1

        rows.append(row)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    return changed


def fix_csv(split: str) -> int:
    path = MANIFEST_DIR / f"{split}.csv"
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    changed = 0
    for row in rows:
        for field in [
            "image_path",
            "annotation_path",
            "scene_json_path",
            "camera_json_path",
            "params_json_path",
            "classes_txt_path",
            "boxes_txt_path",
            "masks_json_path",
        ]:
            old = row.get(field, "")
            new = to_repo_path(split, field, old)
            if new != old:
                row[field] = new
                changed += 1

        old_xml = row.get("xml_paths", "")
        new_xml = to_repo_xml_paths(split, old_xml)
        if new_xml != old_xml:
            row["xml_paths"] = new_xml
            changed += 1

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return changed


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Fix HF manifest paths.")
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=WORKSPACE / "data/processed/hf_vlm_plant_sim/manifests",
        help="Path to manifest directory to fix",
    )
    args = parser.parse_args()
    
    global MANIFEST_DIR
    MANIFEST_DIR = args.manifest_dir.resolve()
    print(f"Fixing manifests in: {MANIFEST_DIR}")

    total = 0
    for split in SPLITS:
        total += fix_jsonl(split)
        total += fix_csv(split)
    print(f"updated_fields={total}")


if __name__ == "__main__":
    main()
