#!/usr/bin/env python3
"""
Synthesize one overall-accuracy score from evaluation outputs.

Input expectation:
- One or more comparison_table.csv files produced by
  notebooks/calculate_evaluation_metrics.py.

Output:
- <eval_root>/overall_accuracy_summary.csv

The score is normalized to [0, 1] per table (model), then aggregated with
weighted components:
  overall_accuracy = w_json * json_quality
                   + w_text * text_similarity
                   + w_bio  * biophysical_accuracy
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


HIGHER_BETTER = [
    "Success_Rate",
    "Key_Completeness",
    "BLEU-4",
    "ROUGE-L",
]

LOWER_BETTER = [
    "Syntax_Error_Rate",
    "API_Error_Rate",
    "JSON_Parsing_Error_Rate",
    "DAP_MAE",
    "PlantCount_MAE",
    "Location_CD",
    "SunEl_MAE",
    "SunAz_MAE",
    "LeafPitch_MAE",
    "Chloro_MAE",
    "Carot_MAE",
    "Antho_MAE",
    "BrownPig_MAE",
    "Layers_MAE",
    "Water_MAE",
    "DryMass_MAE",
    "LeafSpec_MAE",
]

JSON_COMPONENTS = [
    "Success_Rate",
    "Key_Completeness",
    "Syntax_Error_Rate",
    "API_Error_Rate",
    "JSON_Parsing_Error_Rate",
]

TEXT_COMPONENTS = ["BLEU-4", "ROUGE-L"]

BIO_COMPONENTS = [
    "DAP_MAE",
    "PlantCount_MAE",
    "Location_CD",
    "SunEl_MAE",
    "SunAz_MAE",
    "LeafPitch_MAE",
    "Chloro_MAE",
    "Carot_MAE",
    "Antho_MAE",
    "BrownPig_MAE",
    "Layers_MAE",
    "Water_MAE",
    "DryMass_MAE",
    "LeafSpec_MAE",
]


def parse_value(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.upper() == "N/A":
        return None
    if s.endswith("%"):
        try:
            return float(s[:-1]) / 100.0
        except ValueError:
            return None
    try:
        return float(s)
    except ValueError:
        return None


def normalize_metric(values: List[Optional[float]], higher_is_better: bool) -> List[Optional[float]]:
    finite = [v for v in values if v is not None]
    if not finite:
        return [None for _ in values]

    vmin = min(finite)
    vmax = max(finite)
    if vmax == vmin:
        return [1.0 if v is not None else None for v in values]

    out: List[Optional[float]] = []
    for v in values:
        if v is None:
            out.append(None)
            continue
        if higher_is_better:
            out.append((v - vmin) / (vmax - vmin))
        else:
            out.append((vmax - v) / (vmax - vmin))
    return out


def mean_ignore_none(values: Iterable[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def table_to_scores(
    table_path: Path,
    w_json: float,
    w_text: float,
    w_bio: float,
) -> List[Dict[str, object]]:
    with table_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        return []

    # Build per-metric normalized values within this table (typically one model).
    normalized_by_metric: Dict[str, List[Optional[float]]] = {}
    for metric in HIGHER_BETTER:
        raw_vals = [parse_value(r.get(metric)) for r in rows]
        normalized_by_metric[metric] = normalize_metric(raw_vals, higher_is_better=True)

    for metric in LOWER_BETTER:
        raw_vals = [parse_value(r.get(metric)) for r in rows]
        normalized_by_metric[metric] = normalize_metric(raw_vals, higher_is_better=False)

    model_name = table_path.parent.name
    out_rows: List[Dict[str, object]] = []

    for idx, row in enumerate(rows):
        method = row.get("Method", f"method_{idx}")

        json_quality = mean_ignore_none(normalized_by_metric.get(m, [None])[idx] for m in JSON_COMPONENTS)
        text_similarity = mean_ignore_none(normalized_by_metric.get(m, [None])[idx] for m in TEXT_COMPONENTS)
        biophysical_accuracy = mean_ignore_none(normalized_by_metric.get(m, [None])[idx] for m in BIO_COMPONENTS)

        # Re-normalize absent groups by redistributing weights to present groups.
        present_groups: List[Tuple[float, float]] = []
        if json_quality is not None:
            present_groups.append((w_json, json_quality))
        if text_similarity is not None:
            present_groups.append((w_text, text_similarity))
        if biophysical_accuracy is not None:
            present_groups.append((w_bio, biophysical_accuracy))

        if present_groups:
            total_w = sum(w for w, _ in present_groups)
            overall = sum((w / total_w) * score for w, score in present_groups)
        else:
            overall = 0.0

        out_rows.append(
            {
                "model": model_name,
                "method": method,
                "overall_accuracy": f"{overall:.6f}",
                "json_quality": "" if json_quality is None else f"{json_quality:.6f}",
                "text_similarity": "" if text_similarity is None else f"{text_similarity:.6f}",
                "biophysical_accuracy": "" if biophysical_accuracy is None else f"{biophysical_accuracy:.6f}",
                "source_table": str(table_path),
            }
        )

    return out_rows


def find_tables(eval_root: Path) -> List[Path]:
    return sorted(eval_root.glob("**/comparison_table.csv"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize overall accuracy from evaluation comparison tables.")
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=Path("notebooks/evaluation_results"),
        help="Root directory containing model subfolders with comparison_table.csv",
    )
    parser.add_argument("--w-json", type=float, default=0.35, help="Weight for JSON quality component")
    parser.add_argument("--w-text", type=float, default=0.15, help="Weight for text similarity component")
    parser.add_argument("--w-bio", type=float, default=0.50, help="Weight for biophysical component")
    args = parser.parse_args()

    if args.w_json < 0 or args.w_text < 0 or args.w_bio < 0:
        raise ValueError("Weights must be non-negative")
    if args.w_json + args.w_text + args.w_bio <= 0:
        raise ValueError("At least one component weight must be positive")

    eval_root = args.eval_root
    tables = find_tables(eval_root)
    if not tables:
        raise FileNotFoundError(
            f"No comparison_table.csv found under {eval_root}. "
            "Run notebooks/calculate_evaluation_metrics.py first."
        )

    rows: List[Dict[str, object]] = []
    for table in tables:
        rows.extend(table_to_scores(table, args.w_json, args.w_text, args.w_bio))

    rows.sort(key=lambda r: (-float(r["overall_accuracy"]), str(r["model"]), str(r["method"])))

    out_path = eval_root / "overall_accuracy_summary.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rank",
                "model",
                "method",
                "overall_accuracy",
                "json_quality",
                "text_similarity",
                "biophysical_accuracy",
                "source_table",
            ],
        )
        writer.writeheader()
        for i, row in enumerate(rows, start=1):
            row_out = dict(row)
            row_out["rank"] = i
            writer.writerow(row_out)

    print(f"Wrote {len(rows)} rows to {out_path}")
    if rows:
        best = rows[0]
        print(
            "Best: "
            f"model={best['model']} method={best['method']} overall_accuracy={best['overall_accuracy']}"
        )


if __name__ == "__main__":
    main()
