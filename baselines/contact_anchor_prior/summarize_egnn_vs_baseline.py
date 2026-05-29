"""Summarize EGNN contact-anchor prior results against linear/DeepSets baselines."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR.parent))

from chimera_utils import get_data_root, load_shared_config
from dataset import CDR_TYPES


METRICS = [
    "init_ca_rmsd",
    "linear_ca_rmsd",
    "contact_f1",
    "anchor_rmsd",
    "n_selected_anchors",
]


def _resolve_data_root(args_data_root: str | None) -> Path:
    if args_data_root:
        return Path(args_data_root)
    env = os.environ.get("CHIMERA_DATA_ROOT")
    if env:
        return Path(env)
    try:
        return get_data_root()
    except Exception as exc:
        raise RuntimeError("Set CHIMERA_DATA_ROOT or pass --data-root") from exc


def _resolve_results_root(args_results_root: str | None, data_root: Path) -> Path:
    if args_results_root:
        return Path(args_results_root)
    shared = load_shared_config()
    root = Path(os.path.expandvars(shared["paths"]["results_root"]))
    if "$" in str(root):
        root = data_root / "results"
    return root


def _load_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _summarize_metrics_csv(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    groups: dict[str, dict[str, list[float]]] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cdr = row.get("cdr_type", "")
            if not cdr:
                continue
            metric_values = groups.setdefault(cdr, {metric: [] for metric in METRICS})
            for metric in METRICS:
                value = row.get(metric, "")
                if value == "":
                    continue
                metric_values[metric].append(float(value))
    return {
        cdr: {"n": len(next(iter(values.values()), []))}
              | {metric: (sum(vals) / len(vals) if vals else None) for metric, vals in values.items()}
        for cdr, values in groups.items()
    }


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write EGNN-vs-baseline contact-anchor summary CSV")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--results-root", default=None)
    parser.add_argument("--split", default="epitope_group", choices=["epitope_group", "antigen_fold", "temporal"])
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    data_root = _resolve_data_root(args.data_root)
    results_root = _resolve_results_root(args.results_root, data_root)
    output = Path(args.output) if args.output else (
        _SCRIPT_DIR / f"egnn_vs_baseline_{args.split}.csv"
    )

    rows = []
    joint_metrics = _summarize_metrics_csv(
        results_root / "contact_anchor_prior_egnn" / args.split / "all" / "test_eval" / "metrics.csv"
    )
    for cdr in CDR_TYPES:
        egnn_path = results_root / "contact_anchor_prior_egnn" / args.split / cdr / "test_eval" / "summary.json"
        deepsets_path = results_root / "contact_anchor_prior" / args.split / cdr / "test_eval" / "summary.json"
        egnn = _load_summary(egnn_path)
        if egnn is None and cdr in joint_metrics:
            egnn = joint_metrics[cdr]
            egnn_path = results_root / "contact_anchor_prior_egnn" / args.split / "all" / "test_eval" / "metrics.csv"
        deepsets = _load_summary(deepsets_path)

        row = {
            "split": args.split,
            "cdr": cdr,
            "egnn_summary_path": str(egnn_path) if egnn is not None else "",
            "deepsets_summary_path": str(deepsets_path) if deepsets is not None else "",
            "egnn_n": egnn.get("n") if egnn else None,
        }
        for metric in METRICS:
            row[f"egnn_{metric}"] = egnn.get(metric) if egnn else None
            row[f"deepsets_{metric}"] = deepsets.get(metric) if deepsets else None

        if egnn and egnn.get("linear_ca_rmsd"):
            linear = float(egnn["linear_ca_rmsd"])
            init = float(egnn.get("init_ca_rmsd", 0.0))
            row["egnn_minus_linear_init_ca_rmsd"] = init - linear
            row["egnn_linear_relative_improvement"] = (linear - init) / linear
        else:
            row["egnn_minus_linear_init_ca_rmsd"] = None
            row["egnn_linear_relative_improvement"] = None

        if egnn and deepsets and deepsets.get("init_ca_rmsd"):
            row["egnn_minus_deepsets_init_ca_rmsd"] = float(egnn["init_ca_rmsd"]) - float(deepsets["init_ca_rmsd"])
        else:
            row["egnn_minus_deepsets_init_ca_rmsd"] = None
        rows.append(row)

    fieldnames = [
        "split",
        "cdr",
        "egnn_n",
        "egnn_summary_path",
        "deepsets_summary_path",
    ]
    for metric in METRICS:
        fieldnames.extend([f"egnn_{metric}", f"deepsets_{metric}"])
    fieldnames.extend([
        "egnn_minus_linear_init_ca_rmsd",
        "egnn_linear_relative_improvement",
        "egnn_minus_deepsets_init_ca_rmsd",
    ])

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _fmt(row.get(key)) for key in fieldnames})
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
