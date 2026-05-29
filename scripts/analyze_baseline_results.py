#!/usr/bin/env python3
"""Aggregate CHIMERA baseline metrics and identify difficult test samples.

The script reads eval_results.json files produced by baseline chimera_evaluate.py
wrappers. It writes:
  - baseline_metrics_long.csv: one row per baseline/split/CDR/metric
  - baseline_metrics_pivot.csv: one row per baseline/split/CDR
  - difficult_samples.csv: per-sample metrics with rank-based difficulty
  - difficult_sample_summary.csv: worst samples aggregated across methods
  - report.md: compact Markdown summary
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


METRIC_DIRECTIONS = {
    "aar": "max",
    "caar": "max",
    "ppl": "min",
    "rmsd": "min",
    "tm_score": "max",
    "fnat": "max",
    "irmsd": "min",
    "dockq": "max",
    "epitope_f1": "max",
    "n_liabilities": "min",
    "chimera_s": "max",
    "chimera_b": "max",
}


def parse_run(path: Path, results_root: Path):
    rel = path.relative_to(results_root)
    parts = rel.parts
    if len(parts) < 4:
        return None
    baseline = parts[0]
    run_name = parts[1]
    pred_idx = parts.index("predictions") if "predictions" in parts else -1
    cdr_type = parts[pred_idx + 1] if pred_idx >= 0 and pred_idx + 1 < len(parts) - 1 else "unknown"
    split = None
    for candidate in ("epitope_group", "antigen_fold", "temporal"):
        if run_name.endswith("_" + candidate):
            split = candidate
            break
    if split is None:
        split = "unknown"
    return baseline, run_name, split, cdr_type


def metric_mean(summary_value):
    if isinstance(summary_value, dict) and "mean" in summary_value:
        return summary_value["mean"]
    return None


def load_eval_results(results_root: Path):
    metric_rows = []
    sample_rows = []

    for path in sorted(results_root.glob("*/**/eval_results.json")):
        parsed = parse_run(path, results_root)
        if parsed is None:
            continue
        baseline, run_name, split, cdr_type = parsed
        with open(path) as f:
            payload = json.load(f)
        summary = payload.get("summary", {})
        per_complex = payload.get("per_complex", [])

        for metric, value in summary.items():
            mean = metric_mean(value)
            if mean is None:
                continue
            metric_rows.append({
                "baseline": baseline,
                "run_name": run_name,
                "split": split,
                "cdr_type": cdr_type,
                "metric": metric,
                "mean": mean,
                "std": value.get("std", ""),
                "n": value.get("n", ""),
                "source": str(path),
            })

        for item in per_complex:
            row = {
                "baseline": baseline,
                "run_name": run_name,
                "split": split,
                "cdr_type": cdr_type,
                "complex_id": item.get("complex_id", ""),
            }
            for metric in METRIC_DIRECTIONS:
                if metric in item:
                    row[metric] = item[metric]
            sample_rows.append(row)

    return metric_rows, sample_rows


def write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def pivot_metrics(metric_rows):
    grouped = {}
    for row in metric_rows:
        key = (row["baseline"], row["run_name"], row["split"], row["cdr_type"])
        out = grouped.setdefault(key, {
            "baseline": row["baseline"],
            "run_name": row["run_name"],
            "split": row["split"],
            "cdr_type": row["cdr_type"],
        })
        out[row["metric"]] = row["mean"]
    return list(grouped.values())


def finite_float(value):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if math.isfinite(x):
        return x
    return None


def add_difficulty_scores(sample_rows):
    grouped = defaultdict(list)
    for i, row in enumerate(sample_rows):
        grouped[(row["baseline"], row["run_name"], row["split"], row["cdr_type"])].append(i)

    scores = [0.0 for _ in sample_rows]
    counts = [0 for _ in sample_rows]

    for indices in grouped.values():
        n = len(indices)
        if n <= 1:
            continue
        for metric, direction in METRIC_DIRECTIONS.items():
            values = []
            for idx in indices:
                x = finite_float(sample_rows[idx].get(metric))
                if x is not None:
                    values.append((idx, x))
            if len(values) <= 1:
                continue
            reverse = direction == "max"
            values.sort(key=lambda t: t[1], reverse=reverse)
            # rank 0 is best. Difficulty uses percentile rank, so worse is higher.
            for rank, (idx, _x) in enumerate(values):
                difficulty = rank / (len(values) - 1)
                scores[idx] += difficulty
                counts[idx] += 1

    for idx, row in enumerate(sample_rows):
        row["difficulty_score"] = scores[idx] / counts[idx] if counts[idx] else ""
        row["difficulty_metric_count"] = counts[idx]

    return sample_rows


def summarize_difficult_samples(sample_rows):
    grouped = defaultdict(list)
    for row in sample_rows:
        score = finite_float(row.get("difficulty_score"))
        if score is None:
            continue
        grouped[(row["split"], row["cdr_type"], row["complex_id"])].append(row)

    summary = []
    for (split, cdr_type, complex_id), rows in grouped.items():
        scores = [float(r["difficulty_score"]) for r in rows]
        out = {
            "split": split,
            "cdr_type": cdr_type,
            "complex_id": complex_id,
            "n_methods": len(rows),
            "mean_difficulty": sum(scores) / len(scores),
            "max_difficulty": max(scores),
        }
        for metric in ("aar", "caar", "ppl", "rmsd", "fnat", "irmsd", "dockq", "epitope_f1"):
            vals = [finite_float(r.get(metric)) for r in rows]
            vals = [v for v in vals if v is not None]
            if vals:
                out[f"mean_{metric}"] = sum(vals) / len(vals)
        summary.append(out)

    summary.sort(key=lambda r: (r["mean_difficulty"], r["n_methods"]), reverse=True)
    return summary


def fmt(value):
    if value == "" or value is None:
        return ""
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def write_report(path: Path, pivot_rows, difficult_summary):
    metric_cols = ["aar", "caar", "ppl", "rmsd", "fnat", "irmsd", "dockq", "epitope_f1", "chimera_s", "chimera_b"]
    lines = ["# CHIMERA Baseline Analysis", ""]
    lines.append("## Metric Summary")
    lines.append("")
    if pivot_rows:
        lines.append("| baseline | split | cdr | " + " | ".join(metric_cols) + " |")
        lines.append("|---|---|---|" + "|".join(["---"] * len(metric_cols)) + "|")
        for row in sorted(pivot_rows, key=lambda r: (r["split"], r["baseline"], r["cdr_type"])):
            vals = [fmt(row.get(c, "")) for c in metric_cols]
            lines.append(f"| {row['baseline']} | {row['split']} | {row['cdr_type']} | " + " | ".join(vals) + " |")
    else:
        lines.append("No eval_results.json files found yet.")

    lines.append("")
    lines.append("## Most Difficult Samples")
    lines.append("")
    cols = ["split", "cdr_type", "complex_id", "n_methods", "mean_difficulty", "mean_rmsd", "mean_aar", "mean_fnat", "mean_dockq", "mean_epitope_f1"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for row in difficult_summary[:50]:
        lines.append("| " + " | ".join(fmt(row.get(c, "")) for c in cols) + " |")

    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="/data/wch/data/chimera-bench/results")
    parser.add_argument("--output-dir", default="/data/wch/data/chimera-bench/baseline_analysis")
    args = parser.parse_args()

    results_root = Path(args.results_root)
    output_dir = Path(args.output_dir)
    metric_rows, sample_rows = load_eval_results(results_root)
    pivot_rows = pivot_metrics(metric_rows)
    sample_rows = add_difficulty_scores(sample_rows)
    difficult_summary = summarize_difficult_samples(sample_rows)

    metric_fields = ["baseline", "run_name", "split", "cdr_type", "metric", "mean", "std", "n", "source"]
    write_csv(output_dir / "baseline_metrics_long.csv", metric_rows, metric_fields)

    pivot_fields = ["baseline", "run_name", "split", "cdr_type"] + list(METRIC_DIRECTIONS)
    write_csv(output_dir / "baseline_metrics_pivot.csv", pivot_rows, pivot_fields)

    sample_fields = ["baseline", "run_name", "split", "cdr_type", "complex_id"] + list(METRIC_DIRECTIONS) + [
        "difficulty_score", "difficulty_metric_count",
    ]
    write_csv(output_dir / "difficult_samples.csv", sample_rows, sample_fields)

    difficult_fields = [
        "split", "cdr_type", "complex_id", "n_methods", "mean_difficulty", "max_difficulty",
        "mean_aar", "mean_caar", "mean_ppl", "mean_rmsd", "mean_fnat", "mean_irmsd",
        "mean_dockq", "mean_epitope_f1",
    ]
    write_csv(output_dir / "difficult_sample_summary.csv", difficult_summary, difficult_fields)
    write_report(output_dir / "report.md", pivot_rows, difficult_summary)

    print(f"Wrote analysis to {output_dir}")
    print(f"metric rows: {len(metric_rows)}")
    print(f"sample rows: {len(sample_rows)}")


if __name__ == "__main__":
    main()
