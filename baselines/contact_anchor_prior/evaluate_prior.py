"""Evaluate contact-anchor prior checkpoints and saved initialization traces."""

from __future__ import annotations

import argparse
import csv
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

from chimera_utils import get_data_root, load_shared_config, seed_everything
from dataset import (
    BACKBONE_ATOM_COUNT,
    BACKBONE_CA_INDEX,
    ChimeraContactAnchorDataset,
    batch_to_model_input,
    collate_contact_anchor,
)
from model import build_contact_anchor_model


METRIC_KEYS = [
    "contact_precision",
    "contact_recall",
    "contact_f1",
    "epitope_precision",
    "epitope_recall",
    "epitope_f1",
    "anchor_rmsd",
    "anchor_bb_rmsd",
    "init_ca_rmsd",
    "init_bb_rmsd",
    "linear_ca_rmsd",
    "linear_bb_rmsd",
    "gaussian_ca_rmsd",
    "gaussian_bb_rmsd",
    "loop_closure_error",
    "ca_bond_violation",
    "steric_clash_rate",
    "n_selected_anchors",
    "trace_ca_ca_length",
    "trace_ca_ca_ok_rate",
    "trace_omega_trans_rate",
    "trace_rama_allowed_rate",
    "trace_ca_ca_abs_error",
    "trace_omega_abs_error",
    "trace_phi_abs_error",
    "trace_psi_abs_error",
]

TRACE_MODES = ("piecewise", "raw", "closed_raw")
GEOMETRY_METRIC_KEYS = [key for key in METRIC_KEYS if key.startswith("trace_")]


def _move_to_device(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return moved


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def local_to_global(local: np.ndarray, origin: np.ndarray, basis: np.ndarray, scale: float) -> np.ndarray:
    local = np.asarray(local, dtype=np.float32)
    if len(local) == 0:
        return np.zeros_like(local, dtype=np.float32)
    return (local * scale @ basis + origin).astype(np.float32)


def ca_coords(coords: np.ndarray) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32)
    if coords.ndim >= 2 and coords.shape[-2:] == (BACKBONE_ATOM_COUNT, 3):
        return coords[..., BACKBONE_CA_INDEX, :]
    return coords


def build_piecewise_trace(
    pred_coords: np.ndarray,
    selected: np.ndarray,
    pre_anchor: np.ndarray,
    post_anchor: np.ndarray,
    length: int,
) -> np.ndarray:
    controls = [(-1, pre_anchor.astype(np.float32))]
    for idx in np.where(selected)[0].tolist():
        controls.append((int(idx), pred_coords[idx].astype(np.float32)))
    controls.append((length, post_anchor.astype(np.float32)))
    controls.sort(key=lambda x: x[0])

    trace = np.zeros((length, *np.asarray(pre_anchor, dtype=np.float32).shape), dtype=np.float32)
    for (left_i, left_x), (right_i, right_x) in zip(controls[:-1], controls[1:]):
        denom = max(right_i - left_i, 1)
        start = max(left_i + 1, 0)
        end = min(right_i, length - 1)
        for pos in range(start, end + 1):
            t = (pos - left_i) / denom
            trace[pos] = (1.0 - t) * left_x + t * right_x
    return trace


def _safe_unit(vec: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        return vec / norm
    if fallback is None:
        fallback = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    fallback = np.asarray(fallback, dtype=np.float32)
    fallback_norm = float(np.linalg.norm(fallback))
    if fallback_norm > 1e-6:
        return fallback / fallback_norm
    return np.asarray([1.0, 0.0, 0.0], dtype=np.float32)


def build_closed_raw_trace(
    pred_coords: np.ndarray,
    pre_anchor: np.ndarray,
    post_anchor: np.ndarray,
    target: float = 3.8,
) -> np.ndarray:
    """Keep the raw predicted shape while translating endpoints onto anchor bonds."""
    trace = np.asarray(pred_coords, dtype=np.float32).copy()
    if len(trace) == 0:
        return trace

    trace_ca = ca_coords(trace)
    pre_ca = ca_coords(pre_anchor).astype(np.float32)
    post_ca = ca_coords(post_anchor).astype(np.float32)

    start_dir = _safe_unit(trace_ca[0] - pre_ca, fallback=post_ca - pre_ca)
    end_dir = _safe_unit(trace_ca[-1] - post_ca, fallback=pre_ca - post_ca)
    desired_start = pre_ca + target * start_dir
    desired_end = post_ca + target * end_dir
    start_delta = desired_start - trace_ca[0]
    end_delta = desired_end - trace_ca[-1]

    if len(trace) == 1:
        correction = 0.5 * (start_delta + end_delta)
        corrections = correction[None, :]
    else:
        t = np.linspace(0.0, 1.0, len(trace), dtype=np.float32)[:, None]
        corrections = (1.0 - t) * start_delta[None, :] + t * end_delta[None, :]

    if trace.ndim >= 3 and trace.shape[-2:] == (BACKBONE_ATOM_COUNT, 3):
        return (trace + corrections[:, None, :]).astype(np.float32)
    return (trace + corrections).astype(np.float32)


def build_trace_from_mode(
    trace_mode: str,
    pred_coords: np.ndarray,
    selected: np.ndarray,
    pre_anchor: np.ndarray,
    post_anchor: np.ndarray,
    length: int,
) -> np.ndarray:
    if trace_mode == "piecewise":
        return build_piecewise_trace(pred_coords, selected, pre_anchor, post_anchor, length)
    if trace_mode == "raw":
        return np.asarray(pred_coords, dtype=np.float32)
    if trace_mode == "closed_raw":
        return build_closed_raw_trace(pred_coords, pre_anchor, post_anchor)
    raise ValueError(f"Unknown trace_mode={trace_mode!r}; expected one of {TRACE_MODES}")


def linear_trace(pre_anchor: np.ndarray, post_anchor: np.ndarray, length: int) -> np.ndarray:
    return build_piecewise_trace(
        np.zeros((length, 3), dtype=np.float32),
        np.zeros(length, dtype=bool),
        pre_anchor,
        post_anchor,
        length,
    )


def gaussian_midpoint_trace(
    pre_anchor: np.ndarray,
    post_anchor: np.ndarray,
    length: int,
    rng: np.random.Generator,
    std_scale: float = 0.25,
) -> np.ndarray:
    midpoint = 0.5 * (pre_anchor + post_anchor)
    span = max(float(np.linalg.norm(ca_coords(post_anchor) - ca_coords(pre_anchor))), 1.0)
    noise = rng.normal(0.0, span * std_scale, size=(length, *np.asarray(pre_anchor).shape)).astype(np.float32)
    return (midpoint[None, ...] + noise).astype(np.float32)


def rmsd(pred: np.ndarray, true: np.ndarray) -> float:
    if len(pred) == 0 or len(true) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.sum((pred - true) ** 2, axis=-1))))


def masked_backbone_rmsd(pred: np.ndarray, true: np.ndarray, atom_mask: np.ndarray | None = None) -> float:
    if len(pred) == 0 or len(true) == 0:
        return 0.0
    if pred.ndim < 3 or pred.shape[-2:] != (BACKBONE_ATOM_COUNT, 3):
        return rmsd(pred, true)
    if atom_mask is None:
        return rmsd(pred.reshape(-1, 3), true.reshape(-1, 3))
    mask = np.asarray(atom_mask).astype(bool)
    if mask.size == 0 or not mask.any():
        return 0.0
    return rmsd(pred[mask], true[mask])


def prf(pred: np.ndarray, true: np.ndarray) -> tuple[float, float, float]:
    pred_b = pred.astype(bool)
    true_b = true.astype(bool)
    tp = int(np.logical_and(pred_b, true_b).sum())
    fp = int(np.logical_and(pred_b, ~true_b).sum())
    fn = int(np.logical_and(~pred_b, true_b).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def epitope_mask(cdr_coords: np.ndarray, antigen_coords: np.ndarray, cutoff: float) -> np.ndarray:
    mask = np.zeros(len(antigen_coords), dtype=bool)
    if len(cdr_coords) == 0 or len(antigen_coords) == 0:
        return mask
    d = np.linalg.norm(cdr_coords[:, None, :] - antigen_coords[None, :, :], axis=-1)
    mask[d.min(axis=0) < cutoff] = True
    return mask


def bond_violation(trace: np.ndarray, pre_anchor: np.ndarray, post_anchor: np.ndarray, target: float = 3.8) -> float:
    if len(trace) == 0:
        return 0.0
    points = np.concatenate([pre_anchor[None, :], trace, post_anchor[None, :]], axis=0)
    lengths = np.linalg.norm(points[1:] - points[:-1], axis=-1)
    return float(np.mean(np.abs(lengths - target)))


def loop_closure_error(trace: np.ndarray, pre_anchor: np.ndarray, post_anchor: np.ndarray, target: float = 3.8) -> float:
    if len(trace) == 0:
        return 0.0
    start = abs(float(np.linalg.norm(trace[0] - pre_anchor)) - target)
    end = abs(float(np.linalg.norm(trace[-1] - post_anchor)) - target)
    return 0.5 * (start + end)


def clash_rate(trace: np.ndarray, antigen_coords: np.ndarray, framework_coords: np.ndarray, cutoff: float = 3.0) -> float:
    context = np.concatenate([antigen_coords, framework_coords], axis=0)
    if len(trace) == 0 or len(context) == 0:
        return 0.0
    d = np.linalg.norm(trace[:, None, :] - context[None, :, :], axis=-1)
    return float((d.min(axis=1) < cutoff).mean())


def _standard_dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    p3 = np.asarray(p3, dtype=np.float64)
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = np.linalg.norm(b1, axis=-1)
    ok = b1_norm > 1e-8
    b1_unit = np.zeros_like(b1)
    b1_unit[ok] = b1[ok] / b1_norm[ok, None]
    v = b0 - np.sum(b0 * b1_unit, axis=-1, keepdims=True) * b1_unit
    w = b2 - np.sum(b2 * b1_unit, axis=-1, keepdims=True) * b1_unit
    v_norm = np.linalg.norm(v, axis=-1)
    w_norm = np.linalg.norm(w, axis=-1)
    ok = ok & (v_norm > 1e-8) & (w_norm > 1e-8)
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1_unit, v) * w, axis=-1)
    angle = np.full(x.shape, np.nan, dtype=np.float64)
    angle[ok] = np.degrees(np.arctan2(y[ok], x[ok]))
    return angle


def _circ_abs_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


def _finite_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else 0.0


def backbone_geometry_metrics(trace: np.ndarray, true_coords: np.ndarray | None = None) -> dict[str, float]:
    trace = np.asarray(trace, dtype=np.float32)
    if trace.ndim < 3 or trace.shape[-2:] != (BACKBONE_ATOM_COUNT, 3) or len(trace) < 2:
        return {
            "trace_ca_ca_length": 0.0,
            "trace_ca_ca_ok_rate": 0.0,
            "trace_omega_trans_rate": 0.0,
            "trace_rama_allowed_rate": 0.0,
            "trace_ca_ca_abs_error": 0.0,
            "trace_omega_abs_error": 0.0,
            "trace_phi_abs_error": 0.0,
            "trace_psi_abs_error": 0.0,
        }

    n = trace[:, 0]
    ca = trace[:, BACKBONE_CA_INDEX]
    c = trace[:, 2]
    ca_lengths = np.linalg.norm(ca[1:] - ca[:-1], axis=-1)
    omega = _standard_dihedral(ca[:-1], c[:-1], n[1:], ca[1:])
    psi = _standard_dihedral(n[:-1], ca[:-1], c[:-1], n[1:])
    phi = _standard_dihedral(c[:-1], n[1:], ca[1:], c[1:])
    omega_trans = np.minimum(_circ_abs_diff(omega, 180.0), _circ_abs_diff(omega, -180.0)) <= 30.0
    beta = (phi >= -180.0) & (phi <= -30.0) & (psi >= 40.0) & (psi <= 180.0)
    alpha_r = (phi >= -120.0) & (phi <= -20.0) & (psi >= -90.0) & (psi <= 45.0)
    alpha_l = (phi >= 20.0) & (phi <= 100.0) & (psi >= -20.0) & (psi <= 120.0)
    rama_allowed = beta | alpha_r | alpha_l

    out = {
        "trace_ca_ca_length": _finite_mean(ca_lengths),
        "trace_ca_ca_ok_rate": _finite_mean((ca_lengths >= 3.6) & (ca_lengths <= 4.0)),
        "trace_omega_trans_rate": _finite_mean(omega_trans),
        "trace_rama_allowed_rate": _finite_mean(rama_allowed),
        "trace_ca_ca_abs_error": 0.0,
        "trace_omega_abs_error": 0.0,
        "trace_phi_abs_error": 0.0,
        "trace_psi_abs_error": 0.0,
    }
    if true_coords is None:
        return out

    true_coords = np.asarray(true_coords, dtype=np.float32)
    if true_coords.ndim < 3 or true_coords.shape[-2:] != (BACKBONE_ATOM_COUNT, 3) or len(true_coords) < 2:
        return out
    m = min(len(trace), len(true_coords))
    true = true_coords[:m]
    true_n = true[:, 0]
    true_ca = true[:, BACKBONE_CA_INDEX]
    true_c = true[:, 2]
    true_ca_lengths = np.linalg.norm(true_ca[1:] - true_ca[:-1], axis=-1)
    true_omega = _standard_dihedral(true_ca[:-1], true_c[:-1], true_n[1:], true_ca[1:])
    true_psi = _standard_dihedral(true_n[:-1], true_ca[:-1], true_c[:-1], true_n[1:])
    true_phi = _standard_dihedral(true_c[:-1], true_n[1:], true_ca[1:], true_c[1:])
    out.update({
        "trace_ca_ca_abs_error": _finite_mean(np.abs(ca_lengths[:m - 1] - true_ca_lengths)),
        "trace_omega_abs_error": _finite_mean(_circ_abs_diff(omega[:m - 1], true_omega)),
        "trace_phi_abs_error": _finite_mean(_circ_abs_diff(phi[:m - 1], true_phi)),
        "trace_psi_abs_error": _finite_mean(_circ_abs_diff(psi[:m - 1], true_psi)),
    })
    return out


def summarize(rows: list[dict]) -> dict:
    summary = {"n": len(rows)}
    for key in METRIC_KEYS:
        vals = [float(row[key]) for row in rows if key in row and np.isfinite(row[key])]
        if vals:
            summary[key] = float(np.mean(vals))
    return summary


def iter_cdr_segments(batch: dict, i: int):
    if "cdr_segment_mask" not in batch:
        length = int(batch["cdr_length"][i].item())
        yield {
            "cdr": batch["cdr"][i],
            "start": 0,
            "end": length,
            "length": length,
            "pre_anchor_global": _to_numpy(batch["pre_anchor_global"][i]),
            "post_anchor_global": _to_numpy(batch["post_anchor_global"][i]),
        }
        return

    n_segments = int(batch["cdr_segment_mask"][i].sum().item())
    offset = 0
    origin = _to_numpy(batch["frame_origin"][i])
    basis = _to_numpy(batch["frame_basis"][i])
    scale = float(batch["frame_scale"][i].item())
    names = batch.get("cdr_names", [[batch["cdr"][i]]])[i]
    for seg_idx in range(n_segments):
        length = int(batch["cdr_segment_length"][i, seg_idx].item())
        if length <= 0:
            continue
        anchors_local = _to_numpy(batch["cdr_segment_anchor_coords"][i, seg_idx])
        anchors_global = local_to_global(anchors_local, origin, basis, scale)
        anchors_atom_global = None
        if "cdr_segment_anchor_atom_coords" in batch:
            anchors_atom_local = _to_numpy(batch["cdr_segment_anchor_atom_coords"][i, seg_idx])
            anchors_atom_global = local_to_global(anchors_atom_local, origin, basis, scale)
        cdr_name = names[seg_idx] if seg_idx < len(names) else str(seg_idx)
        segment = {
            "cdr": cdr_name,
            "start": offset,
            "end": offset + length,
            "length": length,
            "pre_anchor_global": anchors_global[0],
            "post_anchor_global": anchors_global[1],
        }
        if anchors_atom_global is not None:
            segment["pre_anchor_atoms_global"] = anchors_atom_global[0]
            segment["post_anchor_atoms_global"] = anchors_atom_global[1]
        yield segment
        offset += length


def write_outputs(
    rows: list[dict],
    summary: dict,
    output_dir: Path,
    segment_rows: list[dict] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "metrics.json", "w") as f:
        payload = {"summary": summary, "per_complex": rows}
        if segment_rows is not None:
            payload["per_cdr_segments"] = segment_rows
        json.dump(payload, f, indent=2)
    with open(output_dir / "metrics.csv", "w", newline="") as f:
        fieldnames = ["complex_id", "cdr_type"] + METRIC_KEYS
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    if segment_rows is not None:
        with open(output_dir / "segment_metrics.csv", "w", newline="") as f:
            fieldnames = ["complex_id", "cdr_type"] + METRIC_KEYS
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in segment_rows:
                writer.writerow({key: row.get(key, "") for key in fieldnames})
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_dir: Path,
    trace_mode: str = "piecewise",
    contact_threshold: float = 0.5,
    sigma_threshold: float = 1.5,
    contact_cutoff: float = 8.0,
    clash_cutoff: float = 3.0,
    gaussian_std_scale: float = 0.25,
    seed: int = 42,
    save_predictions: bool = True,
) -> tuple[list[dict], dict]:
    if trace_mode not in TRACE_MODES:
        raise ValueError(f"Unknown trace_mode={trace_mode!r}; expected one of {TRACE_MODES}")
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = output_dir / "predictions"
    if save_predictions:
        pred_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    segment_rows: list[dict] = []
    sample_offset = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Eval"):
            batch_dev = _move_to_device(batch, device)
            outputs = model(batch_to_model_input(batch_dev))
            logits = _to_numpy(outputs["contact_logits"])
            pred_local = _to_numpy(outputs["coord"])
            log_sigma = _to_numpy(outputs["log_sigma"])
            sigma = np.exp(log_sigma)

            for i, cid in enumerate(batch["complex_id"]):
                origin = _to_numpy(batch["frame_origin"][i])
                basis = _to_numpy(batch["frame_basis"][i])
                scale = float(batch["frame_scale"][i].item())

                antigen_all_len = int(batch["antigen_all_coords_global_mask"][i].sum().item())
                antigen_all = _to_numpy(batch["antigen_all_coords_global"][i, :antigen_all_len])
                fw_len = int(batch["framework_coords_global_mask"][i].sum().item())
                framework_global = _to_numpy(batch["framework_coords_global"][i, :fw_len])

                sample_segment_rows: list[dict] = []
                sample_traces: list[np.ndarray] = []
                sample_linear: list[np.ndarray] = []
                sample_gauss: list[np.ndarray] = []
                sample_true: list[np.ndarray] = []
                sample_pred_global: list[np.ndarray] = []
                sample_probs: list[np.ndarray] = []
                sample_sigma: list[np.ndarray] = []
                sample_selected: list[np.ndarray] = []
                sample_true_contact: list[np.ndarray] = []
                for segment in iter_cdr_segments(batch, i):
                    start = segment["start"]
                    end = segment["end"]
                    length = segment["length"]
                    cdr = segment["cdr"]
                    pre_anchor = segment["pre_anchor_global"]
                    post_anchor = segment["post_anchor_global"]
                    pre_anchor_atoms = segment.get("pre_anchor_atoms_global", pre_anchor)
                    post_anchor_atoms = segment.get("post_anchor_atoms_global", post_anchor)

                    probs = 1.0 / (1.0 + np.exp(-logits[i, start:end]))
                    sigma_global = sigma[i, start:end] * scale
                    selected = (probs >= contact_threshold) & (sigma_global <= sigma_threshold)
                    pred_global = local_to_global(pred_local[i, start:end], origin, basis, scale)
                    trace = build_trace_from_mode(
                        trace_mode,
                        pred_global,
                        selected,
                        pre_anchor_atoms,
                        post_anchor_atoms,
                        length,
                    )
                    lin = linear_trace(pre_anchor_atoms, post_anchor_atoms, length)
                    rng = np.random.default_rng(seed + sample_offset)
                    gauss = gaussian_midpoint_trace(
                        pre_anchor_atoms,
                        post_anchor_atoms,
                        length,
                        rng,
                        std_scale=gaussian_std_scale,
                    )

                    true_coords = _to_numpy(batch["target_coords_global"][i, start:end])
                    target_atom_mask = None
                    if "target_atom_mask" in batch:
                        target_atom_mask = _to_numpy(batch["target_atom_mask"][i, start:end]).astype(bool)
                    trace_ca = ca_coords(trace)
                    lin_ca = ca_coords(lin)
                    gauss_ca = ca_coords(gauss)
                    true_ca = ca_coords(true_coords)
                    pred_ca_global = ca_coords(pred_global)
                    true_contact = _to_numpy(batch["contact_labels"][i, start:end]).astype(bool)
                    pred_contact = probs >= contact_threshold
                    cp, cr, cf1 = prf(pred_contact, true_contact)

                    true_epi = epitope_mask(true_ca, antigen_all, contact_cutoff)
                    pred_epi = epitope_mask(trace_ca, antigen_all, contact_cutoff)
                    ep, er, ef1 = prf(pred_epi, true_epi)

                    if true_contact.any():
                        anchor_rmsd = rmsd(pred_ca_global[true_contact], true_ca[true_contact])
                        anchor_bb_rmsd = masked_backbone_rmsd(
                            pred_global[true_contact],
                            true_coords[true_contact],
                            target_atom_mask[true_contact] if target_atom_mask is not None else None,
                        )
                    else:
                        anchor_rmsd = 0.0
                        anchor_bb_rmsd = 0.0

                    segment_row = {
                        "complex_id": cid,
                        "cdr_type": cdr,
                        "contact_precision": cp,
                        "contact_recall": cr,
                        "contact_f1": cf1,
                        "epitope_precision": ep,
                        "epitope_recall": er,
                        "epitope_f1": ef1,
                        "anchor_rmsd": anchor_rmsd,
                        "anchor_bb_rmsd": anchor_bb_rmsd,
                        "init_ca_rmsd": rmsd(trace_ca, true_ca),
                        "init_bb_rmsd": masked_backbone_rmsd(trace, true_coords, target_atom_mask),
                        "linear_ca_rmsd": rmsd(lin_ca, true_ca),
                        "linear_bb_rmsd": masked_backbone_rmsd(lin, true_coords, target_atom_mask),
                        "gaussian_ca_rmsd": rmsd(gauss_ca, true_ca),
                        "gaussian_bb_rmsd": masked_backbone_rmsd(gauss, true_coords, target_atom_mask),
                        "loop_closure_error": loop_closure_error(trace_ca, pre_anchor, post_anchor),
                        "ca_bond_violation": bond_violation(trace_ca, pre_anchor, post_anchor),
                        "steric_clash_rate": clash_rate(trace_ca, antigen_all, framework_global, cutoff=clash_cutoff),
                        "n_selected_anchors": int(selected.sum()),
                    }
                    segment_row.update(backbone_geometry_metrics(trace, true_coords))
                    sample_segment_rows.append(segment_row)
                    segment_rows.append(segment_row)
                    sample_traces.append(trace)
                    sample_linear.append(lin)
                    sample_gauss.append(gauss)
                    sample_true.append(true_coords)
                    sample_pred_global.append(pred_global)
                    sample_probs.append(probs)
                    sample_sigma.append(sigma_global)
                    sample_selected.append(selected)
                    sample_true_contact.append(true_contact)

                    if save_predictions:
                        full_len = int(batch["full_ab_coords_mask"][i].sum().item())
                        full_ab = _to_numpy(batch["full_ab_coords"][i, :full_len]).copy()
                        cdr_indices = _to_numpy(batch["cdr_global_indices"][i, start:end]).astype(np.int64)
                        full_ab[cdr_indices] = trace
                        full_ab_ca = ca_coords(full_ab)
                        torch.save({
                            "complex_id": cid,
                            "cdr_type": cdr,
                            "trace_mode": trace_mode,
                            "pred_sequence": batch["true_sequence"][i],
                            "true_sequence": batch["true_sequence"][i],
                            "pred_coords": trace_ca,
                            "true_coords": true_ca,
                            "pred_backbone_coords": trace,
                            "true_backbone_coords": true_coords,
                            "pred_anchor_coords": pred_ca_global,
                            "pred_anchor_backbone_coords": pred_global,
                            "contact_probs": probs,
                            "sigma": sigma_global,
                            "selected_anchors": selected,
                            "pred_ab_full_coords": full_ab_ca,
                            "pred_ab_full_backbone_coords": full_ab,
                            "metrics": segment_row,
                        }, pred_dir / f"{cid}_{cdr}.pt")
                    sample_offset += 1

                if not sample_segment_rows:
                    continue
                trace_all = np.concatenate(sample_traces, axis=0)
                linear_all = np.concatenate(sample_linear, axis=0)
                gauss_all = np.concatenate(sample_gauss, axis=0)
                true_all = np.concatenate(sample_true, axis=0)
                pred_global_all = np.concatenate(sample_pred_global, axis=0)
                trace_ca_all = ca_coords(trace_all)
                linear_ca_all = ca_coords(linear_all)
                gauss_ca_all = ca_coords(gauss_all)
                true_ca_all = ca_coords(true_all)
                pred_ca_global_all = ca_coords(pred_global_all)
                target_atom_mask_all = None
                if "target_atom_mask" in batch:
                    cdr_len_for_mask = int(batch["cdr_length"][i].item())
                    target_atom_mask_all = _to_numpy(batch["target_atom_mask"][i, :cdr_len_for_mask]).astype(bool)
                probs_all = np.concatenate(sample_probs, axis=0)
                sigma_all = np.concatenate(sample_sigma, axis=0)
                selected_all = np.concatenate(sample_selected, axis=0)
                true_contact_all = np.concatenate(sample_true_contact, axis=0).astype(bool)
                pred_contact_all = probs_all >= contact_threshold
                cp, cr, cf1 = prf(pred_contact_all, true_contact_all)
                true_epi = epitope_mask(true_ca_all, antigen_all, contact_cutoff)
                pred_epi = epitope_mask(trace_ca_all, antigen_all, contact_cutoff)
                ep, er, ef1 = prf(pred_epi, true_epi)
                if true_contact_all.any():
                    anchor_rmsd = rmsd(pred_ca_global_all[true_contact_all], true_ca_all[true_contact_all])
                    anchor_bb_rmsd = masked_backbone_rmsd(
                        pred_global_all[true_contact_all],
                        true_all[true_contact_all],
                        target_atom_mask_all[true_contact_all] if target_atom_mask_all is not None else None,
                    )
                else:
                    anchor_rmsd = 0.0
                    anchor_bb_rmsd = 0.0
                row = {
                    "complex_id": cid,
                    "cdr_type": batch["cdr"][i],
                    "contact_precision": cp,
                    "contact_recall": cr,
                    "contact_f1": cf1,
                    "epitope_precision": ep,
                    "epitope_recall": er,
                    "epitope_f1": ef1,
                    "anchor_rmsd": anchor_rmsd,
                    "anchor_bb_rmsd": anchor_bb_rmsd,
                    "init_ca_rmsd": rmsd(trace_ca_all, true_ca_all),
                    "init_bb_rmsd": masked_backbone_rmsd(trace_all, true_all, target_atom_mask_all),
                    "linear_ca_rmsd": rmsd(linear_ca_all, true_ca_all),
                    "linear_bb_rmsd": masked_backbone_rmsd(linear_all, true_all, target_atom_mask_all),
                    "gaussian_ca_rmsd": rmsd(gauss_ca_all, true_ca_all),
                    "gaussian_bb_rmsd": masked_backbone_rmsd(gauss_all, true_all, target_atom_mask_all),
                    "loop_closure_error": float(np.mean([r["loop_closure_error"] for r in sample_segment_rows])),
                    "ca_bond_violation": float(np.mean([r["ca_bond_violation"] for r in sample_segment_rows])),
                    "steric_clash_rate": clash_rate(trace_ca_all, antigen_all, framework_global, cutoff=clash_cutoff),
                        "n_selected_anchors": int(selected_all.sum()),
                    }
                for key in GEOMETRY_METRIC_KEYS:
                    vals = [float(r[key]) for r in sample_segment_rows if key in r and np.isfinite(r[key])]
                    row[key] = float(np.mean(vals)) if vals else 0.0
                rows.append(row)

                if save_predictions:
                    full_len = int(batch["full_ab_coords_mask"][i].sum().item())
                    full_ab = _to_numpy(batch["full_ab_coords"][i, :full_len]).copy()
                    cdr_len = int(batch["cdr_length"][i].item())
                    cdr_indices = _to_numpy(batch["cdr_global_indices"][i, :cdr_len]).astype(np.int64)
                    full_ab[cdr_indices] = trace_all
                    full_ab_ca = ca_coords(full_ab)
                    torch.save({
                        "complex_id": cid,
                        "cdr_type": batch["cdr"][i],
                        "cdr_names": batch.get("cdr_names", [[batch["cdr"][i]]])[i],
                        "trace_mode": trace_mode,
                        "pred_sequence": batch["true_sequence"][i],
                        "true_sequence": batch["true_sequence"][i],
                        "pred_coords": trace_ca_all,
                        "true_coords": true_ca_all,
                        "pred_backbone_coords": trace_all,
                        "true_backbone_coords": true_all,
                        "pred_anchor_coords": pred_ca_global_all,
                        "pred_anchor_backbone_coords": pred_global_all,
                        "contact_probs": probs_all,
                        "sigma": sigma_all,
                        "selected_anchors": selected_all,
                        "pred_ab_full_coords": full_ab_ca,
                        "pred_ab_full_backbone_coords": full_ab,
                        "metrics": row,
                        "segment_metrics": sample_segment_rows,
                    }, pred_dir / f"{cid}_{batch['cdr'][i]}.pt")

    summary = summarize(rows)
    write_outputs(rows, summary, output_dir, segment_rows=segment_rows)
    return rows, summary


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)




def _repo_root() -> Path:
    return _SCRIPT_DIR.parents[1]


def _default_checkpoint_path(architecture: str, regularized_geometry: bool) -> Path:
    arch = architecture.lower()
    if arch == "egnn":
        name = "contact_anchor_prior_egnn_geom_all_best.pt" if regularized_geometry else "contact_anchor_prior_egnn_best.pt"
    else:
        name = "contact_anchor_prior_deepsets_geom_all_best.pt" if regularized_geometry else "contact_anchor_prior_deepsets_best.pt"
    return _repo_root() / "checkpoints" / name

def _resolve_data_root(args_data_root: str | None) -> Path:
    if args_data_root:
        return Path(args_data_root)
    env = os.environ.get("CHIMERA_DATA_ROOT")
    if env:
        return Path(env)
    try:
        root = get_data_root()
    except Exception:
        root = Path("${CHIMERA_DATA_ROOT}")
    if "$" in str(root):
        raise RuntimeError("Set CHIMERA_DATA_ROOT or pass --data-root")
    return root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CHIMERA contact-anchor prior")
    parser.add_argument("--split", default="epitope_group", choices=["epitope_group", "antigen_fold", "temporal"])
    parser.add_argument("--split-part", default="test", choices=["train", "val", "test"])
    parser.add_argument("--cdr", default="H3", choices=["H1", "H2", "H3", "L1", "L2", "L3", "all"])
    parser.add_argument("--scheme", default="imgt", choices=["imgt", "chothia"])
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample-cache-dir", default=None)
    parser.add_argument("--no-sample-cache", action="store_true")
    parser.add_argument("--refresh-sample-cache", action="store_true")
    parser.add_argument("--contact-threshold", type=float, default=None)
    parser.add_argument("--sigma-threshold", type=float, default=None)
    parser.add_argument("--trace-mode", default="piecewise", choices=TRACE_MODES)
    parser.add_argument("--compare-trace-modes", action="store_true")
    return parser.parse_args()


def write_trace_mode_comparison(summaries: dict[str, dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    keys = ["trace_mode"] + METRIC_KEYS
    with open(output_dir / "trace_mode_comparison.json", "w") as f:
        json.dump(summaries, f, indent=2)
    with open(output_dir / "trace_mode_comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for mode, summary in summaries.items():
            row = {"trace_mode": mode}
            row.update({key: summary.get(key, "") for key in METRIC_KEYS})
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    data_root = _resolve_data_root(args.data_root)
    cfg_hint = _load_yaml(_SCRIPT_DIR / "config.yaml")
    ckpt_path = Path(args.checkpoint) if args.checkpoint else _default_checkpoint_path(
        str(cfg_hint.get("model", {}).get("architecture", "deepsets")),
        bool(cfg_hint.get("loss", {}).get("regularized_geometry", False)),
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or cfg_hint
    model_cfg = cfg.get("model", {})
    dataset_cfg = cfg.get("dataset", {})
    infer_cfg = cfg.get("inference", {})
    seed = int(cfg.get("training", {}).get("seed", 42))
    seed_everything(seed)

    device = torch.device(
        f"cuda:{args.gpu}" if args.gpu is not None and torch.cuda.is_available() else "cpu"
    )
    model = build_contact_anchor_model(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    dataset = ChimeraContactAnchorDataset(
        data_root=data_root,
        split=args.split,
        split_part=args.split_part,
        cdr=args.cdr,
        scheme=args.scheme,
        contact_cutoff=float(dataset_cfg.get("contact_cutoff", 8.0)),
        max_antigen_residues=dataset_cfg.get("max_antigen_residues", 512),
        max_framework_residues=dataset_cfg.get("max_framework_residues", 256),
        use_sample_cache=not args.no_sample_cache and bool(dataset_cfg.get("use_sample_cache", True)),
        refresh_sample_cache=args.refresh_sample_cache or bool(dataset_cfg.get("refresh_sample_cache", False)),
        sample_cache_dir=args.sample_cache_dir or dataset_cfg.get("sample_cache_dir", None),
        limit=args.limit,
    )
    print(f"samples: {len(dataset)} sample_cache={dataset.sample_cache_status}")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_contact_anchor,
    )

    shared = load_shared_config()
    results_root = Path(os.path.expandvars(shared["paths"]["results_root"]))
    if "$" in str(results_root):
        results_root = data_root / "results"
    architecture = str(model_cfg.get("architecture", "deepsets")).lower()
    result_family = "contact_anchor_prior_egnn_backbone4" if architecture == "egnn" else "contact_anchor_prior_backbone4"
    output_dir = Path(args.output_dir) if args.output_dir else (
        results_root / result_family / args.split / args.cdr / f"{args.split_part}_eval"
    )

    eval_kwargs = dict(
        contact_threshold=args.contact_threshold if args.contact_threshold is not None else float(infer_cfg.get("contact_threshold", 0.5)),
        sigma_threshold=args.sigma_threshold if args.sigma_threshold is not None else float(infer_cfg.get("sigma_threshold", 1.5)),
        contact_cutoff=float(dataset_cfg.get("contact_cutoff", 8.0)),
        clash_cutoff=float(infer_cfg.get("clash_cutoff", 3.0)),
        gaussian_std_scale=float(infer_cfg.get("gaussian_std_scale", 0.25)),
        seed=seed,
        save_predictions=True,
    )
    if args.compare_trace_modes:
        summaries: dict[str, dict] = {}
        for mode in TRACE_MODES:
            mode_output_dir = output_dir / mode
            rows, summary = evaluate_model(
                model,
                loader,
                device,
                output_dir=mode_output_dir,
                trace_mode=mode,
                **eval_kwargs,
            )
            summaries[mode] = summary
            print(f"Evaluated {len(rows)} samples mode={mode} -> {mode_output_dir}")
            print(json.dumps(summary, indent=2))
        write_trace_mode_comparison(summaries, output_dir)
        print(f"Wrote trace-mode comparison -> {output_dir}")
    else:
        rows, summary = evaluate_model(
            model,
            loader,
            device,
            output_dir=output_dir,
            trace_mode=args.trace_mode,
            **eval_kwargs,
        )
        print(f"Evaluated {len(rows)} samples mode={args.trace_mode} -> {output_dir}")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
