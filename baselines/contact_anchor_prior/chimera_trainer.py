"""Train the CHIMERA contact-anchor prior baseline.

Example:
    python baselines/contact_anchor_prior/chimera_trainer.py --split epitope_group --cdr H3 --gpu 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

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
from evaluate_prior import (
    build_piecewise_trace,
    ca_coords,
    evaluate_model,
    iter_cdr_segments,
    linear_trace,
    local_to_global,
    rmsd,
)
from model import build_contact_anchor_model, contact_anchor_loss


def _load_config() -> dict:
    with open(_SCRIPT_DIR / "config.yaml") as f:
        return yaml.safe_load(f)


def _resolve_data_root(args_data_root: str | None, shared: dict) -> Path:
    if args_data_root:
        return Path(args_data_root)
    env = os.environ.get("CHIMERA_DATA_ROOT")
    if env:
        return Path(env)
    root = Path(os.path.expandvars(shared["paths"]["data_root"]))
    if "$" in str(root):
        raise RuntimeError("Set CHIMERA_DATA_ROOT or pass --data-root")
    return root




def _repo_root() -> Path:
    return _SCRIPT_DIR.parents[1]


def _default_checkpoint_path(cfg: dict, cdr: str) -> Path:
    architecture = str(cfg.get("model", {}).get("architecture", "deepsets")).lower()
    regularized = bool(cfg.get("loss", {}).get("regularized_geometry", False))
    if architecture == "egnn":
        name = "contact_anchor_prior_egnn_geom_all_best.pt" if regularized else "contact_anchor_prior_egnn_best.pt"
    else:
        name = "contact_anchor_prior_deepsets_geom_all_best.pt" if regularized else "contact_anchor_prior_deepsets_best.pt"
    return _repo_root() / "checkpoints" / name

def _resolve_results_root(args_output_dir: str | None, data_root: Path, shared: dict) -> Path:
    if args_output_dir:
        return Path(args_output_dir)
    root = Path(os.path.expandvars(shared["paths"]["results_root"]))
    if "$" in str(root):
        root = data_root / "results"
    return root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CHIMERA contact-anchor prior")
    parser.add_argument("--split", default=None, choices=["epitope_group", "antigen_fold", "temporal"])
    parser.add_argument("--cdr", default=None, choices=["H1", "H2", "H3", "L1", "L2", "L3", "all"])
    parser.add_argument("--scheme", default=None, choices=["imgt", "chothia"])
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--architecture", default=None, choices=["deepsets", "egnn"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--max_epoch", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--sample-cache-dir", default=None)
    parser.add_argument("--no-sample-cache", action="store_true")
    parser.add_argument("--refresh-sample-cache", action="store_true")
    parser.add_argument("--test_only", action="store_true")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--regularized-geometry", action="store_true")
    parser.add_argument("--lambda-ca-bond", type=float, default=None)
    parser.add_argument("--lambda-omega", type=float, default=None)
    parser.add_argument("--lambda-phi-psi", type=float, default=None)
    return parser.parse_args()


def apply_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    cfg = json.loads(json.dumps(cfg))
    if args.split is not None:
        cfg["dataset"]["split"] = args.split
    if args.cdr is not None:
        cfg["dataset"]["cdr"] = args.cdr
    if args.scheme is not None:
        cfg["dataset"]["scheme"] = args.scheme
    if args.gpu is not None:
        cfg["training"]["gpu"] = args.gpu
    if args.architecture is not None:
        cfg.setdefault("model", {})["architecture"] = args.architecture
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed
    if args.lr is not None:
        cfg["training"]["lr"] = args.lr
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.max_epoch is not None:
        cfg["training"]["max_epoch"] = args.max_epoch
    if args.num_workers is not None:
        cfg["training"]["num_workers"] = args.num_workers
    if args.sample_cache_dir is not None:
        cfg["dataset"]["sample_cache_dir"] = args.sample_cache_dir
    if args.no_sample_cache:
        cfg["dataset"]["use_sample_cache"] = False
    if args.refresh_sample_cache:
        cfg["dataset"]["refresh_sample_cache"] = True
    if args.wandb:
        cfg["wandb"]["enabled"] = True
    if args.no_wandb:
        cfg["wandb"]["enabled"] = False
    if args.regularized_geometry:
        cfg.setdefault("loss", {})["lambda_ca_bond"] = 10.0
        cfg.setdefault("loss", {})["lambda_omega"] = 1.0
        cfg.setdefault("loss", {})["lambda_phi_psi"] = 0.5
        cfg["loss"]["regularized_geometry"] = True
    if args.lambda_ca_bond is not None:
        cfg.setdefault("loss", {})["lambda_ca_bond"] = args.lambda_ca_bond
        cfg["loss"]["regularized_geometry"] = True
    if args.lambda_omega is not None:
        cfg.setdefault("loss", {})["lambda_omega"] = args.lambda_omega
        cfg["loss"]["regularized_geometry"] = True
    if args.lambda_phi_psi is not None:
        cfg.setdefault("loss", {})["lambda_phi_psi"] = args.lambda_phi_psi
        cfg["loss"]["regularized_geometry"] = True
    return cfg


def _move_to_device(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return moved


def build_loader(dataset: ChimeraContactAnchorDataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_contact_anchor,
        pin_memory=torch.cuda.is_available(),
    )


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_cfg: dict,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float = 1.0,
) -> dict:
    train = optimizer is not None
    model.train(train)
    totals: dict[str, list[float]] = {}
    loss_kwargs = {
        key: value
        for key, value in loss_cfg.items()
        if key != "regularized_geometry"
    }

    for batch in tqdm(loader, desc="Train" if train else "Val"):
        batch = _move_to_device(batch, device)
        model_input = batch_to_model_input(batch)
        outputs = model(model_input)
        loss, metrics = contact_anchor_loss(outputs, batch, **loss_kwargs)
        if train:
            optimizer.zero_grad()
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        for key, value in metrics.items():
            totals.setdefault(key, []).append(float(value.detach().cpu()))
    return {key: float(np.mean(values)) for key, values in totals.items()}


def _tensor_to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def validation_geometry_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    inference_cfg: dict,
) -> dict:
    """Compare prior-initialized CDR CA traces against pre/post linear traces."""
    model.eval()
    contact_threshold = float(inference_cfg.get("contact_threshold", 0.5))
    sigma_threshold = float(inference_cfg.get("sigma_threshold", 1.5))
    prior_rmsds, linear_rmsds, raw_pred_rmsds = [], [], []
    n_better = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc="ValGeom"):
            batch_dev = _move_to_device(batch, device)
            outputs = model(batch_to_model_input(batch_dev))
            logits = _tensor_to_numpy(outputs["contact_logits"])
            pred_local = _tensor_to_numpy(outputs["coord"])
            sigma = np.exp(_tensor_to_numpy(outputs["log_sigma"]))

            for i in range(len(batch["complex_id"])):
                origin = _tensor_to_numpy(batch["frame_origin"][i])
                basis = _tensor_to_numpy(batch["frame_basis"][i])
                scale = float(batch["frame_scale"][i].item())

                sample_prior, sample_linear, sample_true, sample_raw = [], [], [], []
                for segment in iter_cdr_segments(batch, i):
                    start = segment["start"]
                    end = segment["end"]
                    length = segment["length"]
                    pre_anchor = segment["pre_anchor_global"]
                    post_anchor = segment["post_anchor_global"]
                    pre_anchor_atoms = segment.get("pre_anchor_atoms_global", pre_anchor)
                    post_anchor_atoms = segment.get("post_anchor_atoms_global", post_anchor)
                    probs = 1.0 / (1.0 + np.exp(-logits[i, start:end]))
                    sigma_global = sigma[i, start:end] * scale
                    selected = (probs >= contact_threshold) & (sigma_global <= sigma_threshold)

                    pred_global = local_to_global(pred_local[i, start:end], origin, basis, scale)
                    prior_trace = build_piecewise_trace(
                        pred_global, selected, pre_anchor_atoms, post_anchor_atoms, length,
                    )
                    linear = linear_trace(pre_anchor_atoms, post_anchor_atoms, length)
                    true_coords = _tensor_to_numpy(batch["target_coords_global"][i, start:end])

                    sample_prior.append(ca_coords(prior_trace))
                    sample_linear.append(ca_coords(linear))
                    sample_true.append(ca_coords(true_coords))
                    sample_raw.append(ca_coords(pred_global))
                if sample_prior:
                    prior_val = rmsd(np.concatenate(sample_prior, axis=0), np.concatenate(sample_true, axis=0))
                    linear_val = rmsd(np.concatenate(sample_linear, axis=0), np.concatenate(sample_true, axis=0))
                    raw_val = rmsd(np.concatenate(sample_raw, axis=0), np.concatenate(sample_true, axis=0))
                    prior_rmsds.append(prior_val)
                    linear_rmsds.append(linear_val)
                    raw_pred_rmsds.append(raw_val)
                    n_better += int(prior_val < linear_val)

    n = len(prior_rmsds)
    if n == 0:
        return {
            "val_prior_init_ca_rmsd": float("nan"),
            "val_linear_ca_rmsd": float("nan"),
            "val_prior_minus_linear": float("nan"),
            "val_prior_better_rate": 0.0,
            "val_raw_pred_ca_rmsd": float("nan"),
        }

    prior_mean = float(np.mean(prior_rmsds))
    linear_mean = float(np.mean(linear_rmsds))
    return {
        "val_prior_init_ca_rmsd": prior_mean,
        "val_linear_ca_rmsd": linear_mean,
        "val_prior_minus_linear": prior_mean - linear_mean,
        "val_prior_better_rate": float(n_better / n),
        "val_raw_pred_ca_rmsd": float(np.mean(raw_pred_rmsds)),
    }


def save_checkpoint(path: Path, model: torch.nn.Module, optimizer, epoch: int, val_loss: float, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "epoch": epoch,
        "val_loss": val_loss,
        "config": cfg,
    }, path)


def maybe_setup_wandb(cfg: dict, run_name: str):
    if not cfg.get("wandb", {}).get("enabled", False):
        return None
    import wandb
    return wandb.init(project=cfg["wandb"].get("project", "chimera_baselines"), name=run_name, config=cfg)


def main() -> None:
    args = parse_args()
    cfg = apply_overrides(_load_config(), args)
    shared = load_shared_config()
    data_root = _resolve_data_root(args.data_root, shared)
    results_root = _resolve_results_root(args.output_dir, data_root, shared)

    ds_cfg = cfg["dataset"]
    tr_cfg = cfg["training"]
    seed_everything(int(tr_cfg.get("seed", 42)))
    cdr = ds_cfg.get("cdr", "H3")
    split = ds_cfg.get("split", "epitope_group")
    scheme = ds_cfg.get("scheme", "imgt")
    architecture = str(cfg.get("model", {}).get("architecture", "deepsets")).lower()
    geom_suffix = "_geomreg" if bool(cfg.get("loss", {}).get("regularized_geometry", False)) else ""
    result_family = (
        f"contact_anchor_prior_egnn_backbone4{geom_suffix}"
        if architecture == "egnn"
        else f"contact_anchor_prior_backbone4{geom_suffix}"
    )
    run_dir = results_root / result_family / split / cdr
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "resolved_config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    device = torch.device(
        f"cuda:{tr_cfg.get('gpu', 0)}" if torch.cuda.is_available() and tr_cfg.get("gpu", None) is not None else "cpu"
    )
    print(f"data_root={data_root}")
    print(f"output={run_dir}")
    print(f"device={device}")
    print(f"architecture={architecture}")

    dataset_kwargs = dict(
        data_root=data_root,
        split=split,
        cdr=cdr,
        scheme=scheme,
        contact_cutoff=float(ds_cfg.get("contact_cutoff", 8.0)),
        max_antigen_residues=ds_cfg.get("max_antigen_residues", 512),
        max_framework_residues=ds_cfg.get("max_framework_residues", 256),
        use_sample_cache=bool(ds_cfg.get("use_sample_cache", True)),
        refresh_sample_cache=bool(ds_cfg.get("refresh_sample_cache", False)),
        sample_cache_dir=ds_cfg.get("sample_cache_dir", None),
    )
    train_set = ChimeraContactAnchorDataset(split_part="train", limit=args.train_limit, **dataset_kwargs)
    val_set = ChimeraContactAnchorDataset(split_part="val", limit=args.val_limit, **dataset_kwargs)
    test_set = ChimeraContactAnchorDataset(split_part="test", limit=args.test_limit, **dataset_kwargs)
    print(f"samples: train={len(train_set)} val={len(val_set)} test={len(test_set)}")
    if getattr(train_set, "joint_cdr", False):
        print(
            "cdr_tasks: "
            f"train={sum(len(v) for v in train_set.joint_cdrs_by_complex.values())} "
            f"val={sum(len(v) for v in val_set.joint_cdrs_by_complex.values())} "
            f"test={sum(len(v) for v in test_set.joint_cdrs_by_complex.values())}"
        )
    print(
        "sample_cache: "
        f"train={train_set.sample_cache_status} "
        f"val={val_set.sample_cache_status} "
        f"test={test_set.sample_cache_status}"
    )
    if len(train_set) == 0 or len(val_set) == 0:
        raise RuntimeError("Empty train or validation dataset")

    check_loader = build_loader(train_set, batch_size=min(2, len(train_set)), shuffle=False, num_workers=0)
    assert_no_target_coords_in_model_input(next(iter(check_loader)))

    batch_size = int(tr_cfg.get("batch_size", 32))
    num_workers = int(tr_cfg.get("num_workers", 4))
    train_loader = build_loader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = build_loader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = build_loader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = build_contact_anchor_model(cfg.get("model", {})).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg.get("lr", 1e-3)),
        weight_decay=float(tr_cfg.get("weight_decay", 1e-5)),
    )
    loss_cfg = cfg["loss"]

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if ckpt.get("optimizer_state_dict") and not args.test_only:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    run = maybe_setup_wandb(cfg, f"{result_family}_{split}_{cdr}")
    best_loss = float("inf")
    bad_epochs = 0
    patience = int(cfg.get("callbacks", {}).get("early_stopping", {}).get("patience", 8))

    if not args.test_only:
        for epoch in range(1, int(tr_cfg.get("max_epoch", 30)) + 1):
            train_metrics = run_epoch(
                model,
                train_loader,
                device,
                loss_cfg,
                optimizer=optimizer,
                grad_clip=float(tr_cfg.get("grad_clip", 1.0)),
            )
            with torch.no_grad():
                val_metrics = run_epoch(model, val_loader, device, loss_cfg)
                val_geom = validation_geometry_epoch(model, val_loader, device, cfg["inference"])
            val_loss = val_metrics["loss"]
            improved = val_loss < best_loss
            if improved:
                best_loss = val_loss
                bad_epochs = 0
                save_checkpoint(ckpt_dir / "best.pt", model, optimizer, epoch, val_loss, cfg)
            else:
                bad_epochs += 1
            save_checkpoint(ckpt_dir / "last.pt", model, optimizer, epoch, val_loss, cfg)

            line = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "val_loss": val_loss,
                "val_contact_loss": val_metrics["contact_loss"],
                "val_coord_loss": val_metrics["coord_loss"],
                "val_prior_init_ca_rmsd": val_geom["val_prior_init_ca_rmsd"],
                "val_linear_ca_rmsd": val_geom["val_linear_ca_rmsd"],
                "val_prior_minus_linear": val_geom["val_prior_minus_linear"],
                "val_prior_better_rate": val_geom["val_prior_better_rate"],
                "val_raw_pred_ca_rmsd": val_geom["val_raw_pred_ca_rmsd"],
                "best": improved,
            }
            print(json.dumps(line))
            if run is not None:
                run.log(
                    {f"train/{k}": v for k, v in train_metrics.items()}
                    | {f"val/{k}": v for k, v in val_metrics.items()}
                    | {f"val_geom/{k}": v for k, v in val_geom.items()}
                    | {"epoch": epoch}
                )
            if bad_epochs >= patience:
                print(f"early stopping at epoch {epoch}")
                break

    best_path = Path(args.checkpoint) if args.test_only and args.checkpoint else (_default_checkpoint_path(cfg, cdr) if args.test_only else ckpt_dir / "best.pt")
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

    if not args.skip_test:
        _, summary = evaluate_model(
            model,
            test_loader,
            device,
            output_dir=run_dir / "test_eval",
            contact_threshold=float(cfg["inference"].get("contact_threshold", 0.5)),
            sigma_threshold=float(cfg["inference"].get("sigma_threshold", 1.5)),
            contact_cutoff=float(ds_cfg.get("contact_cutoff", 8.0)),
            clash_cutoff=float(cfg["inference"].get("clash_cutoff", 3.0)),
            gaussian_std_scale=float(cfg["inference"].get("gaussian_std_scale", 0.25)),
            seed=int(tr_cfg.get("seed", 42)),
            save_predictions=True,
        )
        print("test summary:")
        print(json.dumps(summary, indent=2))

    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
