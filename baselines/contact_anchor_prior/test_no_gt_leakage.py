"""Strict no-GT-leakage check for the contact-anchor prior baseline.

This script verifies two properties:
1. The model input dictionary contains only the explicit whitelist keys.
2. Poisoning native target CDR coordinates in the batch does not change model
   outputs at all.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
sys.path.insert(0, str(_SCRIPT_DIR.parent))

from chimera_utils import load_shared_config, seed_everything
from dataset import (
    ChimeraContactAnchorDataset,
    assert_no_target_coords_in_model_input,
    batch_to_model_input,
    collate_contact_anchor,
)
from model import build_contact_anchor_model


FORBIDDEN_INPUT_KEYS = {
    "target_coords",
    "target_coords_global",
    "target_atom_mask",
    "full_ab_coords",
    "full_ab_atom_mask",
    "cdr_global_indices",
    "contact_labels",
}


def clone_batch(batch: dict) -> dict:
    cloned = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            cloned[key] = value.clone()
        elif isinstance(value, list):
            cloned[key] = list(value)
        else:
            cloned[key] = value
    return cloned


def poison_cdr_ground_truth(batch: dict, magnitude: float = 1.0e6) -> dict:
    poisoned = clone_batch(batch)

    if "target_coords" in poisoned:
        poisoned["target_coords"] = poisoned["target_coords"] * 0.0 + magnitude
    if "target_coords_global" in poisoned:
        poisoned["target_coords_global"] = poisoned["target_coords_global"] * 0.0 - magnitude
    if "target_atom_mask" in poisoned:
        poisoned["target_atom_mask"] = 1.0 - poisoned["target_atom_mask"]
    if "contact_labels" in poisoned:
        poisoned["contact_labels"] = 1.0 - poisoned["contact_labels"]
    if "full_ab_atom_mask" in poisoned:
        poisoned["full_ab_atom_mask"] = 1.0 - poisoned["full_ab_atom_mask"]

    # full_ab_coords contains native CDR positions for prediction assembly only.
    # Poison only the target CDR rows to ensure they cannot affect model output.
    if "full_ab_coords" in poisoned and "cdr_global_indices" in poisoned:
        full = poisoned["full_ab_coords"]
        idx = poisoned["cdr_global_indices"]
        lengths = poisoned["cdr_length"]
        for b in range(full.shape[0]):
            for pos in idx[b, : int(lengths[b].item())].tolist():
                if pos >= 0:
                    pattern = torch.full_like(full[b, pos], magnitude)
                    pattern[..., 1::2] = -magnitude
                    full[b, pos] = pattern
    return poisoned


def move_to_device(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def max_output_diff(out_a: dict, out_b: dict) -> dict[str, float]:
    diffs = {}
    for key in sorted(out_a):
        diffs[key] = float((out_a[key] - out_b[key]).abs().max().detach().cpu())
    return diffs


def load_config(checkpoint: str | None) -> tuple[dict, dict | None]:
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        return ckpt.get("config") or yaml.safe_load(open(_SCRIPT_DIR / "config.yaml")), ckpt
    with open(_SCRIPT_DIR / "config.yaml") as f:
        return yaml.safe_load(f), None


def resolve_data_root(args_data_root: str | None) -> Path:
    if args_data_root:
        return Path(args_data_root)
    env = os.environ.get("CHIMERA_DATA_ROOT")
    if env:
        return Path(env)
    shared = load_shared_config()
    root = Path(os.path.expandvars(shared["paths"]["data_root"]))
    if "$" in str(root):
        raise RuntimeError("Set CHIMERA_DATA_ROOT or pass --data-root")
    return root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify contact-anchor prior has no target CDR coordinate leakage")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--split", default="epitope_group", choices=["epitope_group", "antigen_fold", "temporal"])
    parser.add_argument("--split-part", default="train", choices=["train", "val", "test"])
    parser.add_argument("--cdr", default="H3", choices=["H1", "H2", "H3", "L1", "L2", "L3", "all"])
    parser.add_argument("--scheme", default="imgt", choices=["imgt", "chothia"])
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--architecture", default=None, choices=["deepsets", "egnn"])
    parser.add_argument("--sample-cache-dir", default=None)
    parser.add_argument("--no-sample-cache", action="store_true")
    parser.add_argument("--refresh-sample-cache", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--atol", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg, ckpt = load_config(args.checkpoint)
    if args.architecture is not None:
        cfg.setdefault("model", {})["architecture"] = args.architecture
    seed_everything(int(cfg.get("training", {}).get("seed", 42)))
    data_root = resolve_data_root(args.data_root)
    device = torch.device(
        f"cuda:{args.gpu}" if args.gpu is not None and torch.cuda.is_available() else "cpu"
    )

    ds_cfg = cfg.get("dataset", {})
    dataset = ChimeraContactAnchorDataset(
        data_root=data_root,
        split=args.split,
        split_part=args.split_part,
        cdr=args.cdr,
        scheme=args.scheme,
        contact_cutoff=float(ds_cfg.get("contact_cutoff", 8.0)),
        max_antigen_residues=ds_cfg.get("max_antigen_residues", 512),
        max_framework_residues=ds_cfg.get("max_framework_residues", 256),
        use_sample_cache=not args.no_sample_cache and bool(ds_cfg.get("use_sample_cache", True)),
        refresh_sample_cache=args.refresh_sample_cache or bool(ds_cfg.get("refresh_sample_cache", False)),
        sample_cache_dir=args.sample_cache_dir or ds_cfg.get("sample_cache_dir", None),
        limit=args.limit,
    )
    if len(dataset) == 0:
        raise RuntimeError("No samples available for leakage check")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_contact_anchor)
    batch = next(iter(loader))
    assert_no_target_coords_in_model_input(batch)

    model_input = batch_to_model_input(batch)
    leaked_keys = FORBIDDEN_INPUT_KEYS.intersection(model_input)
    if leaked_keys:
        raise AssertionError(f"Forbidden keys leaked into model input: {sorted(leaked_keys)}")

    model = build_contact_anchor_model(cfg.get("model", {})).to(device)
    if ckpt is not None:
        model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    clean = move_to_device(batch, device)
    poisoned = move_to_device(poison_cdr_ground_truth(batch), device)

    with torch.no_grad():
        out_clean = model(batch_to_model_input(clean))
        out_poisoned = model(batch_to_model_input(poisoned))
    diffs = max_output_diff(out_clean, out_poisoned)
    max_diff = max(diffs.values()) if diffs else 0.0

    report = {
        "n_samples_checked": int(next(iter(model_input.values())).shape[0]),
        "architecture": cfg.get("model", {}).get("architecture", "deepsets"),
        "sample_cache_status": dataset.sample_cache_status,
        "model_input_keys": sorted(model_input.keys()),
        "forbidden_input_keys": sorted(FORBIDDEN_INPUT_KEYS),
        "max_output_diffs_after_poisoning_gt_cdr": diffs,
        "max_diff": max_diff,
        "atol": args.atol,
    }
    print(json.dumps(report, indent=2))

    if max_diff > args.atol:
        raise AssertionError(
            f"Model output changed after target CDR GT poisoning: max_diff={max_diff}"
        )
    print("NO_GT_CDR_LEAKAGE_CHECK_PASSED")


if __name__ == "__main__":
    main()
