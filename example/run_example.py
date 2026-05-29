#!/usr/bin/env python3
"""Run a checkpoint-backed CHIMERA-Bench H3 mini example.

The script loads the four checkpoints under ../checkpoints, runs them on the
four compact example complexes, recomputes metrics, and exports CA-only PDB
files for quick visual inspection.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import shutil
import sys
import types
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

EXAMPLE_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLE_DIR.parent
BASELINES_DIR = REPO_ROOT / "baselines"
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"
DATA_ROOT = EXAMPLE_DIR / "data"
FEAT_DIR = DATA_ROOT / "complex_features"
OUT_DIR = EXAMPLE_DIR / "outputs"

sys.path.insert(0, str(BASELINES_DIR))
sys.path.insert(0, str(REPO_ROOT))

from baselines.chimera_utils import (  # noqa: E402
    evaluate_prediction_full,
    get_cdr_indices,
    load_native_complex,
)

AA3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}
CDR_TYPES = ["H1", "H2", "H3", "L1", "L2", "L3"]
BACKBONE_ATOM_COUNT = 4
BACKBONE_CA_INDEX = 1
DYMEAN_CKPTS = {
    "linear_init": CHECKPOINT_DIR / "dymean_linear_init_epitope_group_best.pt",
    "egnn_prior_init": CHECKPOINT_DIR / "dymean_egnn_prior_init_epitope_group_best.pt",
}
PRIOR_CKPTS = {
    "deepsets_closed_raw": CHECKPOINT_DIR / "contact_anchor_prior_deepsets_geom_all_best.pt",
    "egnn_closed_raw": CHECKPOINT_DIR / "contact_anchor_prior_egnn_geom_all_best.pt",
}


def _install_dymean_import_aliases() -> None:
    """Make dyMEAN's absolute imports resolve without changing the repo package."""
    dymean_dir = BASELINES_DIR / "dymean"
    sys.path.insert(0, str(dymean_dir))
    for package in ("data", "evaluation"):
        loaded = sys.modules.get(package)
        if loaded is not None and getattr(loaded, "__path__", None) == [str(dymean_dir / package)]:
            continue
        module = types.ModuleType(package)
        module.__path__ = [str(dymean_dir / package)]
        sys.modules[package] = module
    for package in ("models", "utils"):
        loaded = sys.modules.get(package)
        if loaded is not None and not str(getattr(loaded, "__file__", "")).startswith(str(dymean_dir)):
            del sys.modules[package]


def _import_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_contact_prior_modules():
    prior_dir = BASELINES_DIR / "contact_anchor_prior"
    sys.path.insert(0, str(prior_dir))
    dataset = _import_from_path("example_contact_anchor_dataset", prior_dir / "dataset.py")
    model = _import_from_path("example_contact_anchor_model", prior_dir / "model.py")
    eval_prior = _import_from_path("example_contact_anchor_eval", prior_dir / "evaluate_prior.py")
    return dataset, model, eval_prior


def _load_dymean_modules():
    _install_dymean_import_aliases()
    from data.pdb_utils import VOCAB  # type: ignore
    from models import dyMEANModel  # type: ignore
    from utils.random_seed import setup_seed  # type: ignore
    return VOCAB, dyMEANModel, setup_seed


def require_files(paths: Iterable[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required checkpoint/data files:\n  " + "\n  ".join(missing))


def load_pt(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def as_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def align_like_evaluator(pred_coords: np.ndarray, true_coords: np.ndarray) -> np.ndarray:
    pred_coords = as_numpy(pred_coords).astype(np.float32)
    true_coords = as_numpy(true_coords).astype(np.float32)
    if len(pred_coords) == 0 or len(pred_coords) != len(true_coords):
        return pred_coords
    if float(np.abs(pred_coords - true_coords).max()) <= 10.0:
        return pred_coords

    centroid_p = pred_coords.mean(axis=0)
    centroid_t = true_coords.mean(axis=0)
    p_centered = pred_coords - centroid_p
    t_centered = true_coords - centroid_t
    h = p_centered.T @ t_centered
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T
    return ((pred_coords - centroid_p) @ r.T + centroid_t).astype(np.float32)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_float(x, ndigits=4):
    if x is None:
        return ""
    try:
        xf = float(x)
    except Exception:
        return x
    if math.isinf(xf) or math.isnan(xf):
        return str(xf)
    return round(xf, ndigits)


def atom_line(serial: int, atom: str, resname: str, chain: str, resseq: int, coord) -> str:
    x, y, z = [float(v) for v in coord]
    return (
        f"ATOM  {serial:5d} {atom:^4s} {resname:>3s} {chain:1s}"
        f"{resseq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
    )


def write_ca_complex_pdb(path: Path, feat: dict, cdr_indices: np.ndarray, pred_cdr_ca: np.ndarray, remarks: list[str]) -> None:
    heavy_seq = feat["heavy_sequence"]
    light_seq = feat["light_sequence"]
    antigen_seq = feat["antigen_sequence"]
    heavy_ca = as_numpy(feat["heavy_ca_coords"]).astype(np.float32)
    light_ca = as_numpy(feat["light_ca_coords"]).astype(np.float32)
    antigen_ca = as_numpy(feat["antigen_ca_coords"]).astype(np.float32)
    ab_ca = np.concatenate([heavy_ca, light_ca], axis=0)
    full_ab = ab_ca.copy()
    full_ab[cdr_indices] = pred_cdr_ca

    lines = [f"REMARK {text}" for text in remarks]
    serial = 1
    for i, aa in enumerate(heavy_seq):
        lines.append(atom_line(serial, "CA", AA3.get(aa, "UNK"), "H", i + 1, full_ab[i]))
        serial += 1
    offset = len(heavy_seq)
    for i, aa in enumerate(light_seq):
        lines.append(atom_line(serial, "CA", AA3.get(aa, "UNK"), "L", i + 1, full_ab[offset + i]))
        serial += 1
    for i, aa in enumerate(antigen_seq):
        lines.append(atom_line(serial, "CA", AA3.get(aa, "UNK"), "A", i + 1, antigen_ca[i]))
        serial += 1
    lines.append("END")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def _move_to_device(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def run_prior_models(sample_ids: list[str], device: torch.device) -> tuple[list[dict], dict[str, Path]]:
    dataset_mod, model_mod, eval_mod = _load_contact_prior_modules()
    rows: list[dict] = []
    pred_dirs: dict[str, Path] = {}

    for method, ckpt_path in PRIOR_CKPTS.items():
        ckpt = load_pt(ckpt_path)
        cfg = ckpt["config"]
        ds_cfg = cfg.get("dataset", {})
        infer_cfg = cfg.get("inference", {})
        model = model_mod.build_contact_anchor_model(cfg.get("model", {})).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        dataset = dataset_mod.ChimeraContactAnchorDataset(
            data_root=DATA_ROOT,
            split="epitope_group",
            split_part="test",
            cdr="all",
            scheme=ds_cfg.get("scheme", "imgt"),
            contact_cutoff=float(ds_cfg.get("contact_cutoff", 8.0)),
            max_antigen_residues=ds_cfg.get("max_antigen_residues", 512),
            max_framework_residues=ds_cfg.get("max_framework_residues", 256),
            use_sample_cache=False,
        )
        loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0, collate_fn=dataset_mod.collate_contact_anchor)
        output_dir = OUT_DIR / "prior_initialization" / method
        eval_mod.evaluate_model(
            model,
            loader,
            device,
            output_dir=output_dir,
            trace_mode="closed_raw",
            contact_threshold=float(infer_cfg.get("contact_threshold", 0.5)),
            sigma_threshold=float(infer_cfg.get("sigma_threshold", 1.5)),
            contact_cutoff=float(ds_cfg.get("contact_cutoff", 8.0)),
            clash_cutoff=float(infer_cfg.get("clash_cutoff", 3.0)),
            gaussian_std_scale=float(infer_cfg.get("gaussian_std_scale", 0.25)),
            seed=int(cfg.get("training", {}).get("seed", 42)),
            save_predictions=True,
        )
        pred_dir = output_dir / "predictions"
        pred_dirs[method] = pred_dir

        for cid in sample_ids:
            native = load_native_complex(cid, FEAT_DIR, cutoff=8.0)
            feat = native["feat"]
            cdr_indices = get_cdr_indices(feat, "H3")
            pred = load_pt(pred_dir / f"{cid}_H3.pt")
            metrics = pred.get("metrics", {})
            true_coords = as_numpy(pred.get("true_coords"))
            pred_coords = align_like_evaluator(as_numpy(pred.get("pred_coords")), true_coords)
            write_ca_complex_pdb(
                OUT_DIR / "structures" / "prior_initialization" / method / f"{cid}_H3_ca_complex.pdb",
                feat,
                cdr_indices,
                pred_coords,
                [
                    f"complex_id={cid}",
                    f"checkpoint={ckpt_path.name}",
                    f"method={method}",
                    "CA-only complex; H3 CA trace replaced by checkpoint-generated prior initialization",
                ],
            )
            rows.append({
                "complex_id": cid,
                "method": method,
                "checkpoint": ckpt_path.name,
                "h3_len": int(len(cdr_indices)),
                "init_ca_rmsd": format_float(metrics.get("init_ca_rmsd")),
                "init_bb_rmsd": format_float(metrics.get("init_bb_rmsd")),
                "linear_ca_rmsd": format_float(metrics.get("linear_ca_rmsd")),
                "contact_f1": format_float(metrics.get("contact_f1")),
                "epitope_f1": format_float(metrics.get("epitope_f1")),
                "n_selected_anchors": format_float(metrics.get("n_selected_anchors")),
            })
    return rows, pred_dirs


def cdr_range(feat: dict, cdr: str, scheme: str = "imgt") -> tuple[str, int, int]:
    masks = feat["cdr_masks"][scheme]
    code = CDR_TYPES.index(cdr)
    chain = "heavy" if code <= 2 else "light"
    idx = np.where(np.asarray(masks[chain]) == code)[0]
    if len(idx) == 0:
        raise ValueError(f"{feat.get('complex_id')} has no {cdr} under {scheme}")
    return chain, int(idx[0]), int(idx[-1])


def _dymean_chain_data(
    sequence: str,
    coords: np.ndarray,
    mask: np.ndarray,
    start_symbol: str,
    voc,
    residue_positions: np.ndarray | None = None,
) -> dict:
    n_channel = voc.MAX_ATOM_NUMBER
    x = []
    s = []
    residue_pos = []
    xloss_mask = []

    x.append(np.zeros((n_channel, 3), dtype=np.float32))
    s.append(voc.symbol_to_idx(start_symbol))
    residue_pos.append(0)
    xloss_mask.append(np.zeros(n_channel, dtype=bool))

    coords = np.asarray(coords, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    for i, aa in enumerate(sequence):
        row = np.zeros((n_channel, 3), dtype=np.float32)
        row_mask = np.zeros(n_channel, dtype=bool)
        ca = coords[i, BACKBONE_CA_INDEX] if mask[i, BACKBONE_CA_INDEX] else coords[i, mask[i]][0]
        row[:] = ca
        n = min(coords.shape[1], n_channel)
        row[:n] = coords[i, :n]
        row_mask[:n] = mask[i, :n]
        x.append(row)
        s.append(voc.symbol_to_idx(aa))
        if residue_positions is None:
            residue_pos.append(i + 1)
        else:
            residue_pos.append(int(np.clip(residue_positions[i], 0, 191)))
        xloss_mask.append(row_mask)

    arr = np.asarray(x, dtype=np.float32)
    if len(arr) > 1:
        valid = np.asarray(xloss_mask[1:], dtype=bool)
        pts = arr[1:][valid]
        if len(pts):
            arr[0] = pts.mean(axis=0)
    if start_symbol == voc.BOA:
        residue_pos = [0 for _ in residue_pos]
    return {
        "X": arr,
        "S": np.asarray(s, dtype=np.int64),
        "residue_pos": np.asarray(residue_pos, dtype=np.int64),
        "xloss_mask": np.asarray(xloss_mask, dtype=bool),
    }




def _numbering_positions(feat: dict, chain: str, scheme: str = "imgt") -> np.ndarray:
    seq = feat[f"{chain}_sequence"]
    entries = feat.get("numbering", {}).get(scheme, {}).get(chain, [])
    if len(entries) != len(seq):
        return np.arange(1, len(seq) + 1, dtype=np.int64)
    positions = []
    for idx, entry in enumerate(entries):
        try:
            positions.append(int(entry[0]))
        except (TypeError, ValueError, IndexError):
            positions.append(idx + 1)
    return np.asarray(positions, dtype=np.int64)

def _select_epitope_indices(feat: dict) -> np.ndarray:
    antigen_len = len(feat["antigen_sequence"])
    selected = []
    for entry in feat.get("epitope_residues", []):
        if len(entry) < 2:
            continue
        try:
            idx = int(entry[1]) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= idx < antigen_len:
            selected.append(idx)
    if not selected:
        selected = list(range(min(128, antigen_len)))
    return np.asarray(sorted(set(selected)), dtype=np.int64)


def _linear_backbone(pre_anchor: np.ndarray, post_anchor: np.ndarray, length: int) -> np.ndarray:
    trace = np.zeros((length, BACKBONE_ATOM_COUNT, 3), dtype=np.float32)
    for i in range(length):
        t = (i + 1) / (length + 1)
        trace[i] = (1.0 - t) * pre_anchor + t * post_anchor
    return trace


def _build_dymean_item(feat: dict, voc, prior_path: Path | None = None, scheme: str = "imgt") -> dict:
    epitope_idx = _select_epitope_indices(feat)
    ag_data = _dymean_chain_data(
        "".join(feat["antigen_sequence"][i] for i in epitope_idx),
        as_numpy(feat["antigen_atom14_coords"])[epitope_idx],
        as_numpy(feat["antigen_atom14_mask"])[epitope_idx],
        voc.BOA,
        voc,
    )
    hc_data = _dymean_chain_data(
        feat["heavy_sequence"],
        as_numpy(feat["heavy_atom14_coords"]),
        as_numpy(feat["heavy_atom14_mask"]),
        voc.BOH,
        voc,
        residue_positions=_numbering_positions(feat, "heavy", scheme=scheme),
    )
    lc_data = _dymean_chain_data(
        feat["light_sequence"],
        as_numpy(feat["light_atom14_coords"]),
        as_numpy(feat["light_atom14_mask"]),
        voc.BOL,
        voc,
        residue_positions=_numbering_positions(feat, "light", scheme=scheme),
    )
    data = {key: np.concatenate([ag_data[key], hc_data[key], lc_data[key]], axis=0) for key in hc_data}

    n_ag = len(ag_data["S"])
    n_h = len(hc_data["S"])
    n_l = len(lc_data["S"])
    total = n_ag + n_h + n_l
    cmask = np.zeros(total, dtype=bool)
    smask = np.zeros(total, dtype=bool)
    paratope_mask = np.zeros(total, dtype=bool)
    cmask[n_ag + 1:n_ag + n_h] = True
    cmask[n_ag + n_h + 1:total] = True

    chain, start, end = cdr_range(feat, "H3", scheme=scheme)
    h3_len = end - start + 1
    h3_offset = n_ag + 1 + start if chain == "heavy" else n_ag + n_h + 1 + start
    smask[h3_offset:h3_offset + h3_len] = True
    paratope_mask[h3_offset:h3_offset + h3_len] = True

    template = np.concatenate([hc_data["X"][1:], lc_data["X"][1:]], axis=0).astype(np.float32)
    if chain == "heavy":
        atom_coords = as_numpy(feat["heavy_atom14_coords"]).astype(np.float32)[:, :BACKBONE_ATOM_COUNT]
        template_start = start
    else:
        atom_coords = as_numpy(feat["light_atom14_coords"]).astype(np.float32)[:, :BACKBONE_ATOM_COUNT]
        template_start = len(feat["heavy_sequence"]) + start
    pre = atom_coords[max(start - 1, 0)]
    post = atom_coords[min(end + 1, len(atom_coords) - 1)]
    init_backbone = _linear_backbone(pre, post, h3_len)

    if prior_path is not None:
        prior = load_pt(prior_path)
        if "pred_backbone_coords" in prior:
            prior_bb = as_numpy(prior["pred_backbone_coords"]).astype(np.float32)[:, :BACKBONE_ATOM_COUNT]
            if len(prior_bb) == h3_len:
                init_backbone = prior_bb
    template[template_start:template_start + h3_len, :BACKBONE_ATOM_COUNT] = init_backbone
    if template.shape[1] > BACKBONE_ATOM_COUNT:
        template[template_start:template_start + h3_len, BACKBONE_ATOM_COUNT:] = init_backbone[:, BACKBONE_CA_INDEX:BACKBONE_CA_INDEX + 1]

    data["cmask"] = cmask
    data["smask"] = smask
    data["paratope_mask"] = paratope_mask
    data["template"] = template.astype(np.float32)
    data["h3_offset"] = h3_offset
    data["h3_len"] = h3_len
    return data


def _collate_dymean(items: list[dict]) -> dict:
    keys = ["X", "S", "smask", "cmask", "paratope_mask", "residue_pos", "template", "xloss_mask"]
    dtypes = {
        "X": torch.float32,
        "S": torch.long,
        "smask": torch.bool,
        "cmask": torch.bool,
        "paratope_mask": torch.bool,
        "residue_pos": torch.long,
        "template": torch.float32,
        "xloss_mask": torch.bool,
    }
    batch = {key: torch.cat([torch.as_tensor(item[key], dtype=dtypes[key]) for item in items], dim=0) for key in keys}
    batch["lengths"] = torch.as_tensor([len(item["S"]) for item in items], dtype=torch.long)
    return batch


def run_dymean_models(sample_ids: list[str], prior_dirs: dict[str, Path], device: torch.device) -> list[dict]:
    voc, dyMEANModel, setup_seed = _load_dymean_modules()
    cfg = yaml.safe_load((BASELINES_DIR / "dymean/config.yaml").read_text())
    model_cfg = cfg.get("model", {})
    rows: list[dict] = []

    for method, ckpt_path in DYMEAN_CKPTS.items():
        setup_seed(42)
        model = dyMEANModel(
            model_cfg.get("embed_dim", 64),
            model_cfg.get("hidden_size", 128),
            voc.MAX_ATOM_NUMBER,
            voc.get_num_amino_acid_type(),
            voc.get_mask_idx(),
            k_neighbors=model_cfg.get("k_neighbors", 9),
            bind_dist_cutoff=model_cfg.get("bind_dist_cutoff", 6.6),
            n_layers=model_cfg.get("n_layers", 3),
            iter_round=model_cfg.get("iter_round", 3),
            struct_only=model_cfg.get("struct_only", False),
            backbone_only=model_cfg.get("backbone_only", False),
            fix_channel_weights=model_cfg.get("fix_channel_weights", False),
            pred_edge_dist=not model_cfg.get("no_pred_edge_dist", False),
            keep_memory=not model_cfg.get("no_memory", False),
            cdr_type=["H3"],
            paratope=["H3"],
            interface_init="template" if method == "egnn_prior_init" else model_cfg.get("interface_init", "noise"),
        ).to(device)
        ckpt = load_pt(ckpt_path)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        pred_dir = OUT_DIR / "dymean_generation" / method / "predictions" / "H3"
        pred_dir.mkdir(parents=True, exist_ok=True)
        for cid in sample_ids:
            feat = load_pt(FEAT_DIR / f"{cid}.pt")
            prior_path = None
            if method == "egnn_prior_init":
                prior_path = prior_dirs["egnn_closed_raw"] / f"{cid}_H3.pt"
            item = _build_dymean_item(feat, voc, prior_path=prior_path)
            batch = _move_to_device(_collate_dymean([item]), device)
            with torch.no_grad():
                gen_x, gen_s, nll = model.sample(
                    X=batch["X"],
                    S=batch["S"],
                    cmask=batch["cmask"],
                    smask=batch["smask"],
                    paratope_mask=batch["paratope_mask"],
                    residue_pos=batch["residue_pos"],
                    template=batch["template"],
                    lengths=batch["lengths"],
                )
            h3_offset = item["h3_offset"]
            h3_len = item["h3_len"]
            pred_seq = "".join(voc.idx_to_symbol(int(x)) for x in gen_s[h3_offset:h3_offset + h3_len].detach().cpu())
            true_seq = "".join(feat["heavy_sequence"][i] for i in np.where(np.asarray(feat["cdr_masks"]["imgt"]["heavy"]) == 2)[0])
            pred_ca = gen_x[h3_offset:h3_offset + h3_len, BACKBONE_CA_INDEX, :].detach().cpu().numpy()
            true_ca = as_numpy(feat["heavy_ca_coords"])[np.where(np.asarray(feat["cdr_masks"]["imgt"]["heavy"]) == 2)[0]]
            ppl = float(torch.exp(nll.detach().cpu()).reshape(-1)[0])
            pred = {
                "complex_id": cid,
                "cdr_type": "H3",
                "pred_sequence": pred_seq,
                "true_sequence": true_seq,
                "pred_coords": pred_ca,
                "true_coords": true_ca,
                "ppl": ppl,
            }
            torch.save(pred, pred_dir / f"{cid}.pt")

            native = load_native_complex(cid, FEAT_DIR, cutoff=8.0)
            result = evaluate_prediction_full(pred, native, "H3", native["feat"], numbering_scheme="imgt")
            cdr_indices = get_cdr_indices(native["feat"], "H3", scheme="imgt")
            write_ca_complex_pdb(
                OUT_DIR / "structures" / "dymean_generation" / method / f"{cid}_H3_ca_complex.pdb",
                native["feat"],
                cdr_indices,
                align_like_evaluator(pred_ca, true_ca),
                [
                    f"complex_id={cid}",
                    f"checkpoint={ckpt_path.name}",
                    f"method=dyMEAN {method}",
                    "CA-only complex; H3 CA trace replaced by checkpoint-generated dyMEAN output",
                ],
            )
            rows.append({
                "complex_id": cid,
                "method": method,
                "checkpoint": ckpt_path.name,
                "h3_len": int(h3_len),
                "aar": format_float(result.get("aar")),
                "rmsd": format_float(result.get("rmsd")),
                "tm_score": format_float(result.get("tm_score")),
                "fnat": format_float(result.get("fnat")),
                "irmsd": format_float(result.get("irmsd")),
                "dockq": format_float(result.get("dockq")),
                "epitope_f1": format_float(result.get("epitope_f1")),
                "chimera_s": format_float(result.get("chimera_s")),
                "chimera_b": format_float(result.get("chimera_b")),
                "ppl": format_float(result.get("ppl")),
            })
    return rows


def main() -> None:
    require_files([*PRIOR_CKPTS.values(), *DYMEAN_CKPTS.values(), EXAMPLE_DIR / "metadata/samples.json"])
    manifest = json.loads((EXAMPLE_DIR / "metadata/samples.json").read_text())
    sample_ids = [s["complex_id"] for s in manifest["samples"]]
    require_files([FEAT_DIR / f"{cid}.pt" for cid in sample_ids])

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print("Using checkpoints:")
    for name, path in {**PRIOR_CKPTS, **DYMEAN_CKPTS}.items():
        print(f"  {name}: {path.relative_to(REPO_ROOT)}")

    prior_rows, prior_dirs = run_prior_models(sample_ids, device)
    dymean_rows = run_dymean_models(sample_ids, prior_dirs, device)

    write_csv(OUT_DIR / "prior_h3_metrics.csv", prior_rows)
    write_csv(OUT_DIR / "dymean_h3_metrics.csv", dymean_rows)

    print("\nWrote:")
    print(f"  {OUT_DIR / 'prior_h3_metrics.csv'}")
    print(f"  {OUT_DIR / 'dymean_h3_metrics.csv'}")
    print(f"  {OUT_DIR / 'structures'}")

    print("\nPrior initialization H3 CA RMSD:")
    for row in prior_rows:
        print(f"  {row['complex_id']:12s} {row['method']:18s} init_ca_rmsd={row['init_ca_rmsd']}")

    print("\ndyMEAN H3 metrics:")
    for row in dymean_rows:
        print(
            f"  {row['complex_id']:12s} {row['method']:16s} "
            f"rmsd={row['rmsd']} aar={row['aar']} dockq={row['dockq']} chimera_b={row['chimera_b']}"
        )


if __name__ == "__main__":
    main()
