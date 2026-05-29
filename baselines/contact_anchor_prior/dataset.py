"""Dataset utilities for the CHIMERA contact-anchor prior baseline."""

from __future__ import annotations

import math
import json
import os
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR.parent))

from chimera_utils import get_complex_features_dir, get_data_root, load_split_ids


CDR_TYPES = ["H1", "H2", "H3", "L1", "L2", "L3"]
CDR_TO_CODE = {cdr: i for i, cdr in enumerate(CDR_TYPES)}
CODE_TO_CDR = {i: cdr for cdr, i in CDR_TO_CODE.items()}
AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ALPHABET)}
UNK_AA_IDX = len(AA_ALPHABET)
PAD_AA_IDX = len(AA_ALPHABET) + 1
AA_VOCAB_SIZE = len(AA_ALPHABET) + 2
BACKBONE_ATOM_NAMES = ("N", "CA", "C", "O")
BACKBONE_ATOM_COUNT = 4
BACKBONE_CA_INDEX = 1
SAMPLE_CACHE_VERSION = 3

MODEL_INPUT_KEYS = (
    "antigen_coords",
    "antigen_aa",
    "antigen_epitope",
    "antigen_mask",
    "framework_coords",
    "framework_aa",
    "framework_chain",
    "framework_mask",
    "anchor_coords",
    "cdr_type",
    "cdr_length",
    "pos_features",
    "residue_mask",
    "query_cdr_type",
    "query_anchor_coords",
    "query_anchor_atom_coords",
    "query_anchor_t",
    "cdr_segment_id",
    "cdr_segment_type",
    "cdr_segment_length",
    "cdr_segment_anchor_coords",
    "cdr_segment_anchor_atom_coords",
    "cdr_segment_mask",
)

AA3_TO_1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLU": "E",
    "GLN": "Q",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


def _as_float_array(x) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        return arr.reshape(0, 3)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _as_backbone_array(x) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        return arr.reshape(0, BACKBONE_ATOM_COUNT, 3)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected atom coordinates with shape (L,A,3), got {arr.shape}")
    if arr.shape[1] < BACKBONE_ATOM_COUNT:
        raise ValueError(f"Expected at least {BACKBONE_ATOM_COUNT} atoms, got {arr.shape[1]}")
    return np.nan_to_num(arr[:, :BACKBONE_ATOM_COUNT, :], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _as_backbone_mask(x, length: int) -> np.ndarray:
    arr = np.asarray(x, dtype=bool)
    if arr.size == 0:
        return np.zeros((length, BACKBONE_ATOM_COUNT), dtype=bool)
    if arr.ndim != 2:
        raise ValueError(f"Expected atom mask with shape (L,A), got {arr.shape}")
    if arr.shape[1] < BACKBONE_ATOM_COUNT:
        raise ValueError(f"Expected at least {BACKBONE_ATOM_COUNT} atom mask columns, got {arr.shape[1]}")
    return arr[:length, :BACKBONE_ATOM_COUNT].astype(bool)


def _chain_backbone_coords(feat: dict, chain: str) -> np.ndarray:
    return _as_backbone_array(feat.get(f"{chain}_atom14_coords", []))


def _chain_backbone_mask(feat: dict, chain: str, length: int) -> np.ndarray:
    return _as_backbone_mask(feat.get(f"{chain}_atom14_mask", []), length)


def _aa_indices(seq: str) -> np.ndarray:
    return np.asarray([AA_TO_IDX.get(aa, UNK_AA_IDX) for aa in seq], dtype=np.int64)


def _parse_cdrs(cdr: str | Iterable[str]) -> list[str]:
    if isinstance(cdr, str):
        values = [c.strip() for c in cdr.replace(",", " ").split() if c.strip()]
    else:
        values = list(cdr)
    if values == ["all"]:
        values = CDR_TYPES
    bad = [x for x in values if x not in CDR_TO_CODE]
    if bad:
        raise ValueError(f"Unknown CDR type(s): {bad}")
    return values


def _masked_mean(coords: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if coords.size == 0:
        return np.zeros(3, dtype=np.float32)
    if mask.any():
        return coords[mask].mean(axis=0).astype(np.float32)
    return coords.mean(axis=0).astype(np.float32)


def make_anchor_frame(
    pre_anchor: np.ndarray,
    post_anchor: np.ndarray,
    antigen_coords: np.ndarray,
    epitope_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build a stable local frame from framework anchors and epitope direction.

    The returned basis stores unit axes as rows. To transform a global coordinate
    ``x`` into the local frame, use ``((x - origin) @ basis.T) / scale``.
    """
    origin = pre_anchor.astype(np.float32)
    x_axis = post_anchor.astype(np.float32) - origin
    scale = float(np.linalg.norm(x_axis))
    if scale < 1e-4:
        x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        scale = 1.0
    else:
        x_axis = x_axis / scale

    patch_center = _masked_mean(antigen_coords, epitope_mask)
    y_axis = patch_center - origin
    y_axis = y_axis - float(np.dot(y_axis, x_axis)) * x_axis
    y_norm = float(np.linalg.norm(y_axis))
    if y_norm < 1e-4:
        fallback = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(fallback, x_axis))) > 0.9:
            fallback = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        y_axis = fallback - float(np.dot(fallback, x_axis)) * x_axis
        y_norm = float(np.linalg.norm(y_axis))
    y_axis = y_axis / max(y_norm, 1e-4)

    z_axis = np.cross(x_axis, y_axis)
    z_axis = z_axis / max(float(np.linalg.norm(z_axis)), 1e-4)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / max(float(np.linalg.norm(y_axis)), 1e-4)
    basis = np.stack([x_axis, y_axis, z_axis], axis=0).astype(np.float32)
    return origin.astype(np.float32), basis, max(scale, 1.0)


def to_local(coords: np.ndarray, origin: np.ndarray, basis: np.ndarray, scale: float) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32)
    if len(coords) == 0:
        return np.zeros_like(coords, dtype=np.float32)
    return ((coords - origin) @ basis.T / scale).astype(np.float32)


def to_global(local: np.ndarray, origin: np.ndarray, basis: np.ndarray, scale: float) -> np.ndarray:
    local = np.asarray(local, dtype=np.float32)
    if len(local) == 0:
        return np.zeros_like(local, dtype=np.float32)
    return (local * scale @ basis + origin).astype(np.float32)


def get_cdr_chain_and_indices(feat: dict, cdr: str, scheme: str = "imgt") -> tuple[str, np.ndarray]:
    masks = feat.get("cdr_masks", {}).get(scheme)
    if masks is None:
        raise KeyError(f"Missing CDR masks for scheme={scheme}")
    code = CDR_TO_CODE[cdr]
    if code <= 2:
        chain = "heavy"
        mask = np.asarray(masks["heavy"])
    else:
        chain = "light"
        mask = np.asarray(masks["light"])
    return chain, np.where(mask == code)[0].astype(np.int64)


def _epitope_index_mask(feat: dict) -> np.ndarray:
    seq = feat.get("antigen_sequence", "")
    mask = np.zeros(len(seq), dtype=bool)
    for entry in feat.get("epitope_residues", []):
        if len(entry) < 3:
            continue
        _, resid, resname = entry[:3]
        try:
            idx = int(resid) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(mask):
            aa = AA3_TO_1.get(str(resname).upper())
            if aa is None or idx >= len(seq) or seq[idx] == aa:
                mask[idx] = True
            else:
                mask[idx] = True
    return mask


def _select_nearest(
    coords: np.ndarray,
    max_count: int | None,
    center: np.ndarray,
    priority_mask: np.ndarray | None = None,
) -> np.ndarray:
    n = len(coords)
    if max_count is None or max_count <= 0 or n <= max_count:
        return np.arange(n, dtype=np.int64)
    max_count = int(max_count)
    dist = np.linalg.norm(coords - center[None, :], axis=-1)
    selected: list[int] = []
    if priority_mask is not None and priority_mask.any():
        priority_idx = np.where(priority_mask)[0]
        priority_idx = priority_idx[np.argsort(dist[priority_idx])]
        selected.extend(priority_idx[:max_count].tolist())
    if len(selected) < max_count:
        selected_set = set(selected)
        rest = [i for i in np.argsort(dist).tolist() if i not in selected_set]
        selected.extend(rest[: max_count - len(selected)])
    return np.asarray(sorted(selected), dtype=np.int64)


class ChimeraContactAnchorDataset(Dataset):
    """Per-complex, per-CDR samples built from CHIMERA complex_features files."""

    def __init__(
        self,
        data_root: str | os.PathLike | None = None,
        split: str = "epitope_group",
        split_part: str = "train",
        cdr: str | Iterable[str] = "H3",
        scheme: str = "imgt",
        contact_cutoff: float = 8.0,
        max_antigen_residues: int | None = 512,
        max_framework_residues: int | None = 256,
        limit: int | None = None,
        use_sample_cache: bool = True,
        refresh_sample_cache: bool = False,
        sample_cache_dir: str | os.PathLike | None = None,
    ) -> None:
        self.data_root = Path(data_root) if data_root is not None else get_data_root()
        self.split = split
        self.split_part = split_part
        self.joint_cdr = isinstance(cdr, str) and cdr.strip().lower() == "all"
        self.cdrs = _parse_cdrs(cdr)
        self.scheme = scheme
        self.contact_cutoff = float(contact_cutoff)
        self.max_antigen_residues = max_antigen_residues
        self.max_framework_residues = max_framework_residues
        self.feat_dir = get_complex_features_dir(self.data_root)
        self.use_sample_cache = bool(use_sample_cache)
        self.refresh_sample_cache = bool(refresh_sample_cache)
        self.sample_cache_dir = (
            Path(sample_cache_dir)
            if sample_cache_dir is not None
            else self.data_root / "cache" / "contact_anchor_prior"
        )
        self.sample_cache_status = "disabled"

        split_ids = load_split_ids(split, self.data_root)
        all_complex_ids = list(split_ids[split_part])
        complex_ids = list(all_complex_ids)
        if limit is not None and limit > 0:
            complex_ids = complex_ids[:limit]

        self.samples: list[tuple[str, str]] = []
        self.joint_cdrs_by_complex: dict[str, list[str]] = {}
        self.skipped: list[tuple[str, str, str]] = []
        manifest = self._load_sample_cache(all_complex_ids) if self.use_sample_cache else None
        if manifest is not None:
            self._apply_sample_manifest(manifest, complex_ids)
            self.sample_cache_status = "hit"
            return

        if self.use_sample_cache and limit is None:
            samples, skipped = self._scan_valid_samples(all_complex_ids, CDR_TYPES)
            manifest = self._make_sample_manifest(all_complex_ids, samples, skipped)
            self._write_sample_cache(manifest)
            self._apply_sample_manifest(manifest, complex_ids)
            if not self.sample_cache_status.startswith("write_failed"):
                self.sample_cache_status = "miss_built"
            return

        scanned_samples, self.skipped = self._scan_valid_samples(complex_ids, self.cdrs)
        if self.joint_cdr:
            self._set_joint_samples(complex_ids, scanned_samples)
        else:
            self.samples = scanned_samples
        if self.use_sample_cache:
            self.sample_cache_status = "miss_limited"

    def _sample_cache_path(self) -> Path:
        name = f"samples_v{SAMPLE_CACHE_VERSION}_{self.split}_{self.split_part}_{self.scheme}.json"
        return self.sample_cache_dir / name

    def _load_sample_cache(self, complex_ids: list[str]) -> dict | None:
        if self.refresh_sample_cache:
            self.sample_cache_status = "refresh"
            return None
        path = self._sample_cache_path()
        if not path.exists():
            self.sample_cache_status = "miss"
            return None
        try:
            with open(path) as f:
                manifest = json.load(f)
        except Exception as exc:
            self.sample_cache_status = f"read_failed:{exc}"
            return None
        if not self._valid_sample_manifest(manifest, complex_ids):
            self.sample_cache_status = "stale"
            return None
        return manifest

    def _valid_sample_manifest(self, manifest: dict, complex_ids: list[str]) -> bool:
        return (
            manifest.get("version") == SAMPLE_CACHE_VERSION
            and manifest.get("split") == self.split
            and manifest.get("split_part") == self.split_part
            and manifest.get("scheme") == self.scheme
            and manifest.get("feature_dir") == str(self.feat_dir)
            and manifest.get("complex_ids") == complex_ids
            and manifest.get("cdr_types") == CDR_TYPES
            and isinstance(manifest.get("samples"), list)
            and isinstance(manifest.get("skipped"), list)
        )

    def _make_sample_manifest(
        self,
        complex_ids: list[str],
        samples: list[tuple[str, str]],
        skipped: list[tuple[str, str, str]],
    ) -> dict:
        return {
            "version": SAMPLE_CACHE_VERSION,
            "split": self.split,
            "split_part": self.split_part,
            "scheme": self.scheme,
            "feature_dir": str(self.feat_dir),
            "complex_ids": complex_ids,
            "cdr_types": CDR_TYPES,
            "samples": [{"complex_id": cid, "cdr": cdr} for cid, cdr in samples],
            "skipped": [
                {"complex_id": cid, "cdr": cdr, "reason": reason}
                for cid, cdr, reason in skipped
            ],
        }

    def _write_sample_cache(self, manifest: dict) -> None:
        path = self._sample_cache_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_suffix(path.suffix + ".tmp")
            with open(tmp_path, "w") as f:
                json.dump(manifest, f)
            os.replace(tmp_path, path)
        except Exception as exc:
            self.sample_cache_status = f"write_failed:{exc}"

    def _apply_sample_manifest(self, manifest: dict, complex_ids: list[str]) -> None:
        allowed_ids = set(complex_ids)
        allowed_cdrs = set(self.cdrs)
        valid_samples = [
            (entry["complex_id"], entry["cdr"])
            for entry in manifest["samples"]
            if entry["complex_id"] in allowed_ids and entry["cdr"] in allowed_cdrs
        ]
        if self.joint_cdr:
            self._set_joint_samples(complex_ids, valid_samples)
        else:
            self.samples = valid_samples
        self.skipped = [
            (entry["complex_id"], entry["cdr"], entry["reason"])
            for entry in manifest["skipped"]
            if entry["complex_id"] in allowed_ids and (entry["cdr"] in allowed_cdrs or entry["cdr"] == "")
        ]

    def _set_joint_samples(self, complex_ids: list[str], valid_samples: list[tuple[str, str]]) -> None:
        grouped: dict[str, list[str]] = {}
        for cid, cdr in valid_samples:
            grouped.setdefault(cid, []).append(cdr)
        allowed = set(self.cdrs)
        self.joint_cdrs_by_complex = {
            cid: [cdr for cdr in CDR_TYPES if cdr in allowed and cdr in grouped.get(cid, [])]
            for cid in complex_ids
            if grouped.get(cid)
        }
        self.samples = [(cid, "all") for cid in complex_ids if cid in self.joint_cdrs_by_complex]

    def _scan_valid_samples(
        self,
        complex_ids: list[str],
        cdrs: list[str],
    ) -> tuple[list[tuple[str, str]], list[tuple[str, str, str]]]:
        samples: list[tuple[str, str]] = []
        skipped: list[tuple[str, str, str]] = []
        for cid in complex_ids:
            feat_path = self.feat_dir / f"{cid}.pt"
            if not feat_path.exists():
                skipped.append((cid, "", "missing feature file"))
                continue
            try:
                feat = torch.load(feat_path, map_location="cpu", weights_only=False)
            except Exception as exc:
                skipped.append((cid, "", f"load failed: {exc}"))
                continue
            for cdr_name in cdrs:
                reason = self._valid_sample_reason(feat, cdr_name)
                if reason is None:
                    samples.append((cid, cdr_name))
                else:
                    skipped.append((cid, cdr_name, reason))
        return samples, skipped

    def _valid_sample_reason(self, feat: dict, cdr: str) -> str | None:
        try:
            chain, rel_idx = get_cdr_chain_and_indices(feat, cdr, self.scheme)
        except Exception as exc:
            return str(exc)
        if len(rel_idx) == 0:
            return "empty CDR mask"
        coords = _as_float_array(feat[f"{chain}_ca_coords"])
        if rel_idx[0] <= 0 or rel_idx[-1] >= len(coords) - 1:
            return "missing pre/post framework anchor"
        try:
            bb = _chain_backbone_coords(feat, chain)
            bb_mask = _chain_backbone_mask(feat, chain, len(bb))
        except Exception as exc:
            return f"missing backbone atom coordinates: {exc}"
        if len(bb) < len(coords):
            return "backbone atom coordinates shorter than CA coordinates"
        needed = np.concatenate([
            np.asarray([rel_idx[0] - 1], dtype=np.int64),
            rel_idx,
            np.asarray([rel_idx[-1] + 1], dtype=np.int64),
        ])
        if needed.max(initial=-1) >= len(bb_mask) or not bool(bb_mask[needed].all()):
            return "missing N/CA/C/O atom for target or anchor residue"
        if len(feat.get("antigen_ca_coords", [])) == 0:
            return "empty antigen coordinates"
        return None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        cid, cdr = self.samples[idx]
        feat = torch.load(self.feat_dir / f"{cid}.pt", map_location="cpu", weights_only=False)
        if self.joint_cdr:
            return self._make_joint_sample(feat, self.joint_cdrs_by_complex[cid])
        return self._make_sample(feat, cdr)

    def _make_joint_sample(self, feat: dict, cdrs: list[str]) -> dict:
        cdr_metas = [self._cdr_metadata(feat, cdr) for cdr in cdrs]
        cdr_metas = [meta for meta in cdr_metas if meta is not None]
        if not cdr_metas:
            raise RuntimeError(f"No valid CDR samples for complex {feat.get('complex_id', '')}")
        return self._make_sample_from_metadata(feat, cdr_metas)

    def _make_sample(self, feat: dict, cdr: str) -> dict:
        meta = self._cdr_metadata(feat, cdr)
        if meta is None:
            raise RuntimeError(f"Invalid CDR sample {feat.get('complex_id', '')} {cdr}")
        return self._make_sample_from_metadata(feat, [meta])

    def _cdr_metadata(self, feat: dict, cdr: str) -> dict | None:
        reason = self._valid_sample_reason(feat, cdr)
        if reason is not None:
            return None
        chain, rel_idx = get_cdr_chain_and_indices(feat, cdr, self.scheme)
        heavy_ca = _as_float_array(feat["heavy_ca_coords"])
        chain_offset = 0 if chain == "heavy" else len(heavy_ca)
        return {
            "cdr": cdr,
            "code": CDR_TO_CODE[cdr],
            "chain": chain,
            "rel_idx": rel_idx,
            "global_idx": rel_idx + chain_offset,
            "pre_idx": int(rel_idx[0] - 1),
            "post_idx": int(rel_idx[-1] + 1),
        }

    def _make_sample_from_metadata(self, feat: dict, cdr_metas: list[dict]) -> dict:
        first = cdr_metas[0]
        cdr = first["cdr"] if len(cdr_metas) == 1 else "all"
        code = int(first["code"]) if len(cdr_metas) == 1 else -1

        heavy_ca = _as_float_array(feat["heavy_ca_coords"])
        light_ca = _as_float_array(feat["light_ca_coords"])
        antigen_ca_all = _as_float_array(feat["antigen_ca_coords"])
        heavy_bb = _chain_backbone_coords(feat, "heavy")
        light_bb = _chain_backbone_coords(feat, "light")
        heavy_bb_mask = _chain_backbone_mask(feat, "heavy", len(heavy_bb))
        light_bb_mask = _chain_backbone_mask(feat, "light", len(light_bb))
        ab_bb = np.concatenate([heavy_bb, light_bb], axis=0).astype(np.float32)
        ab_bb_mask = np.concatenate([heavy_bb_mask, light_bb_mask], axis=0).astype(bool)

        heavy_seq = feat.get("heavy_sequence", "")
        light_seq = feat.get("light_sequence", "")
        antigen_seq = feat.get("antigen_sequence", "")
        full_seq = heavy_seq + light_seq

        target_parts = []
        target_atom_mask_parts = []
        contact_parts = []
        pos_parts = []
        cdr_global_parts = []
        cdr_seq_parts = []
        segment_id_parts = []
        query_cdr_type_parts = []
        query_anchor_global_parts = []
        query_anchor_atom_global_parts = []
        query_anchor_t_parts = []
        segment_types = []
        segment_lengths = []
        segment_anchor_global = []
        segment_anchor_atom_global = []
        segment_names = []
        cdr_all_global = np.concatenate([meta["global_idx"] for meta in cdr_metas], axis=0)

        for seg_id, meta in enumerate(cdr_metas):
            chain = meta["chain"]
            rel_idx = meta["rel_idx"]
            chain_ca = _as_float_array(feat[f"{chain}_ca_coords"])
            chain_bb = heavy_bb if chain == "heavy" else light_bb
            chain_bb_mask = heavy_bb_mask if chain == "heavy" else light_bb_mask
            target_ca_seg = chain_ca[rel_idx]
            target_bb_seg = chain_bb[rel_idx]
            target_bb_mask_seg = chain_bb_mask[rel_idx]
            target_seq = heavy_seq if chain == "heavy" else light_seq
            cdr_seq_parts.append("".join(target_seq[i] for i in rel_idx if i < len(target_seq)))
            pre_anchor_seg = chain_ca[meta["pre_idx"]]
            post_anchor_seg = chain_ca[meta["post_idx"]]
            pre_anchor_atom_seg = chain_bb[meta["pre_idx"]]
            post_anchor_atom_seg = chain_bb[meta["post_idx"]]
            dist = np.linalg.norm(target_ca_seg[:, None, :] - antigen_ca_all[None, :, :], axis=-1)
            contact_seg = (dist.min(axis=1) < self.contact_cutoff).astype(np.float32)

            cdr_len = len(rel_idx)
            denom = max(cdr_len - 1, 1)
            rel_pos = np.arange(cdr_len, dtype=np.float32) / float(denom)
            anchor_t = (np.arange(cdr_len, dtype=np.float32) + 1.0) / float(cdr_len + 1)
            centered_pos = rel_pos - 0.5
            length_feature = np.full(cdr_len, cdr_len / 40.0, dtype=np.float32)

            target_parts.append(target_bb_seg)
            target_atom_mask_parts.append(target_bb_mask_seg)
            contact_parts.append(contact_seg)
            pos_parts.append(np.stack([rel_pos, centered_pos, length_feature], axis=-1).astype(np.float32))
            cdr_global_parts.append(meta["global_idx"])
            segment_id_parts.append(np.full(cdr_len, seg_id, dtype=np.int64))
            query_cdr_type_parts.append(np.full(cdr_len, int(meta["code"]), dtype=np.int64))
            query_anchor_global_parts.append(np.repeat(np.stack([pre_anchor_seg, post_anchor_seg], axis=0)[None, :, :], cdr_len, axis=0))
            query_anchor_atom_global_parts.append(np.repeat(np.stack([pre_anchor_atom_seg, post_anchor_atom_seg], axis=0)[None, :, :, :], cdr_len, axis=0))
            query_anchor_t_parts.append(anchor_t.astype(np.float32))
            segment_types.append(int(meta["code"]))
            segment_lengths.append(cdr_len)
            segment_anchor_global.append(np.stack([pre_anchor_seg, post_anchor_seg], axis=0))
            segment_anchor_atom_global.append(np.stack([pre_anchor_atom_seg, post_anchor_atom_seg], axis=0))
            segment_names.append(meta["cdr"])

        target_coords = np.concatenate(target_parts, axis=0).astype(np.float32)
        target_atom_mask = np.concatenate(target_atom_mask_parts, axis=0).astype(np.float32)
        target_ca_coords = target_coords[:, BACKBONE_CA_INDEX, :]
        contact = np.concatenate(contact_parts, axis=0).astype(np.float32)
        pos_features = np.concatenate(pos_parts, axis=0).astype(np.float32)
        cdr_global_idx = np.concatenate(cdr_global_parts, axis=0).astype(np.int64)
        cdr_segment_id = np.concatenate(segment_id_parts, axis=0).astype(np.int64)
        query_cdr_type = np.concatenate(query_cdr_type_parts, axis=0).astype(np.int64)
        query_anchor_global = np.concatenate(query_anchor_global_parts, axis=0).astype(np.float32)
        query_anchor_atom_global = np.concatenate(query_anchor_atom_global_parts, axis=0).astype(np.float32)
        query_anchor_t = np.concatenate(query_anchor_t_parts, axis=0).astype(np.float32)
        segment_anchor_global = np.stack(segment_anchor_global, axis=0).astype(np.float32)
        segment_anchor_atom_global = np.stack(segment_anchor_atom_global, axis=0).astype(np.float32)
        anchor_coords = segment_anchor_global[0]

        epitope_mask_all = _epitope_index_mask(feat)
        if len(epitope_mask_all) != len(antigen_ca_all):
            epitope_mask_all = np.zeros(len(antigen_ca_all), dtype=bool)
        pre_anchor = segment_anchor_global[0, 0]
        post_anchor = segment_anchor_global[0, 1]
        origin, basis, scale = make_anchor_frame(
            pre_anchor, post_anchor, antigen_ca_all, epitope_mask_all,
        )

        center = target_ca_coords.mean(axis=0)
        ag_idx = _select_nearest(
            antigen_ca_all,
            self.max_antigen_residues,
            center,
            priority_mask=epitope_mask_all,
        )
        antigen_ca = antigen_ca_all[ag_idx]
        antigen_epitope = epitope_mask_all[ag_idx].astype(np.float32)
        antigen_aa = _aa_indices(antigen_seq)[ag_idx] if len(antigen_seq) == len(antigen_ca_all) else np.full(len(ag_idx), UNK_AA_IDX)

        fw_coords, fw_aa, fw_chain, fw_global = self._framework_context(feat, cdr_all_global)
        fw_idx = _select_nearest(fw_coords, self.max_framework_residues, center) if len(fw_coords) else np.zeros(0, dtype=np.int64)
        fw_coords = fw_coords[fw_idx]
        fw_aa = fw_aa[fw_idx]
        fw_chain = fw_chain[fw_idx]
        fw_global_selected = fw_global[fw_idx]

        return {
            "complex_id": feat.get("complex_id", ""),
            "cdr": cdr,
            "cdr_type": np.int64(code),
            "cdr_length": np.int64(len(target_coords)),
            "cdr_sequence": "|".join(cdr_seq_parts),
            "cdr_names": segment_names,
            "true_sequence": full_seq,
            "antigen_coords": to_local(antigen_ca, origin, basis, scale),
            "antigen_coords_global": antigen_ca.astype(np.float32),
            "antigen_all_coords_global": antigen_ca_all.astype(np.float32),
            "antigen_aa": antigen_aa.astype(np.int64),
            "antigen_epitope": antigen_epitope.astype(np.float32),
            "framework_coords": to_local(fw_coords, origin, basis, scale),
            "framework_coords_global": fw_coords.astype(np.float32),
            "framework_global_indices": fw_global_selected.astype(np.int64),
            "framework_aa": fw_aa.astype(np.int64),
            "framework_chain": fw_chain.astype(np.int64),
            "anchor_coords": to_local(anchor_coords, origin, basis, scale),
            "query_anchor_coords": to_local(query_anchor_global.reshape(-1, 3), origin, basis, scale).reshape(len(target_coords), 2, 3),
            "query_anchor_atom_coords": to_local(query_anchor_atom_global.reshape(-1, 3), origin, basis, scale).reshape(len(target_coords), 2, BACKBONE_ATOM_COUNT, 3),
            "query_anchor_t": query_anchor_t.astype(np.float32),
            "query_cdr_type": query_cdr_type.astype(np.int64),
            "cdr_segment_id": cdr_segment_id.astype(np.int64),
            "cdr_segment_type": np.asarray(segment_types, dtype=np.int64),
            "cdr_segment_length": np.asarray(segment_lengths, dtype=np.int64),
            "cdr_segment_anchor_coords": to_local(segment_anchor_global.reshape(-1, 3), origin, basis, scale).reshape(len(segment_types), 2, 3),
            "cdr_segment_anchor_atom_coords": to_local(segment_anchor_atom_global.reshape(-1, 3), origin, basis, scale).reshape(len(segment_types), 2, BACKBONE_ATOM_COUNT, 3),
            "pre_anchor_global": pre_anchor.astype(np.float32),
            "post_anchor_global": post_anchor.astype(np.float32),
            "target_coords": to_local(target_coords, origin, basis, scale),
            "target_coords_global": target_coords.astype(np.float32),
            "target_atom_mask": target_atom_mask,
            "contact_labels": contact.astype(np.float32),
            "pos_features": pos_features,
            "full_ab_coords": ab_bb,
            "full_ab_atom_mask": ab_bb_mask.astype(np.float32),
            "cdr_global_indices": cdr_global_idx.astype(np.int64),
            "frame_origin": origin.astype(np.float32),
            "frame_basis": basis.astype(np.float32),
            "frame_scale": np.float32(scale),
        }

    def _framework_context(self, feat: dict, cdr_global_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        masks = feat["cdr_masks"][self.scheme]
        h_mask = np.asarray(masks["heavy"])
        l_mask = np.asarray(masks["light"])
        h_ca = _as_float_array(feat["heavy_ca_coords"])
        l_ca = _as_float_array(feat["light_ca_coords"])
        h_seq = feat.get("heavy_sequence", "")
        l_seq = feat.get("light_sequence", "")

        h_idx = np.where(h_mask == -1)[0]
        l_idx = np.where(l_mask == -1)[0]
        h_global = h_idx
        l_global = l_idx + len(h_ca)

        coords = np.concatenate([h_ca[h_idx], l_ca[l_idx]], axis=0)
        aa = np.concatenate([
            _aa_indices(h_seq)[h_idx] if len(h_seq) == len(h_ca) else np.full(len(h_idx), UNK_AA_IDX),
            _aa_indices(l_seq)[l_idx] if len(l_seq) == len(l_ca) else np.full(len(l_idx), UNK_AA_IDX),
        ]).astype(np.int64)
        chain = np.concatenate([
            np.zeros(len(h_idx), dtype=np.int64),
            np.ones(len(l_idx), dtype=np.int64),
        ])
        global_idx = np.concatenate([h_global, l_global]).astype(np.int64)

        keep = ~np.isin(global_idx, cdr_global_idx)
        return coords[keep].astype(np.float32), aa[keep], chain[keep], global_idx[keep]


def _pad_tensor(arrays: list[np.ndarray], pad_value: float | int = 0, dtype=None) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max((len(a) for a in arrays), default=0)
    trailing = arrays[0].shape[1:] if arrays else ()
    if dtype is None:
        dtype = arrays[0].dtype if arrays else np.float32
    out = np.full((len(arrays), max_len, *trailing), pad_value, dtype=dtype)
    mask = np.zeros((len(arrays), max_len), dtype=bool)
    for i, arr in enumerate(arrays):
        n = len(arr)
        if n:
            out[i, :n] = arr
            mask[i, :n] = True
    return torch.as_tensor(out), torch.as_tensor(mask)


def collate_contact_anchor(batch: list[dict]) -> dict:
    out: dict = {}
    out["complex_id"] = [b["complex_id"] for b in batch]
    out["cdr"] = [b["cdr"] for b in batch]
    out["cdr_names"] = [b.get("cdr_names", [b["cdr"]]) for b in batch]
    out["cdr_sequence"] = [b["cdr_sequence"] for b in batch]
    out["true_sequence"] = [b["true_sequence"] for b in batch]

    for key, pad, dtype in [
        ("antigen_coords", 0.0, np.float32),
        ("antigen_coords_global", 0.0, np.float32),
        ("antigen_all_coords_global", 0.0, np.float32),
        ("framework_coords", 0.0, np.float32),
        ("framework_coords_global", 0.0, np.float32),
        ("target_coords", 0.0, np.float32),
        ("target_coords_global", 0.0, np.float32),
        ("target_atom_mask", 0.0, np.float32),
        ("pos_features", 0.0, np.float32),
        ("full_ab_coords", 0.0, np.float32),
        ("full_ab_atom_mask", 0.0, np.float32),
        ("query_anchor_coords", 0.0, np.float32),
        ("query_anchor_atom_coords", 0.0, np.float32),
    ]:
        if key in batch[0]:
            out[key], out[f"{key}_mask"] = _pad_tensor([b[key] for b in batch], pad, dtype)

    for key, pad in [
        ("antigen_aa", PAD_AA_IDX),
        ("framework_aa", PAD_AA_IDX),
        ("framework_chain", 0),
        ("framework_global_indices", -1),
        ("cdr_global_indices", -1),
        ("query_cdr_type", 0),
        ("cdr_segment_id", -1),
    ]:
        if key in batch[0]:
            out[key], out[f"{key}_mask"] = _pad_tensor([b[key] for b in batch], pad, np.int64)

    if "query_anchor_t" in batch[0]:
        out["query_anchor_t"], _ = _pad_tensor([b["query_anchor_t"] for b in batch], 0.0, np.float32)
    if "cdr_segment_type" in batch[0]:
        out["cdr_segment_type"], out["cdr_segment_mask"] = _pad_tensor(
            [b["cdr_segment_type"] for b in batch], -1, np.int64,
        )
        out["cdr_segment_length"], _ = _pad_tensor(
            [b["cdr_segment_length"] for b in batch], 0, np.int64,
        )
        out["cdr_segment_anchor_coords"], _ = _pad_tensor(
            [b["cdr_segment_anchor_coords"] for b in batch], 0.0, np.float32,
        )
        out["cdr_segment_anchor_atom_coords"], _ = _pad_tensor(
            [b["cdr_segment_anchor_atom_coords"] for b in batch], 0.0, np.float32,
        )

    out["antigen_epitope"], _ = _pad_tensor([b["antigen_epitope"] for b in batch], 0.0, np.float32)
    out["contact_labels"], out["residue_mask"] = _pad_tensor([b["contact_labels"] for b in batch], 0.0, np.float32)
    out["anchor_coords"] = torch.as_tensor(np.stack([b["anchor_coords"] for b in batch]), dtype=torch.float32)
    out["pre_anchor_global"] = torch.as_tensor(np.stack([b["pre_anchor_global"] for b in batch]), dtype=torch.float32)
    out["post_anchor_global"] = torch.as_tensor(np.stack([b["post_anchor_global"] for b in batch]), dtype=torch.float32)
    out["frame_origin"] = torch.as_tensor(np.stack([b["frame_origin"] for b in batch]), dtype=torch.float32)
    out["frame_basis"] = torch.as_tensor(np.stack([b["frame_basis"] for b in batch]), dtype=torch.float32)
    out["frame_scale"] = torch.as_tensor([b["frame_scale"] for b in batch], dtype=torch.float32)
    out["cdr_type"] = torch.as_tensor([b["cdr_type"] for b in batch], dtype=torch.long)
    out["cdr_length"] = torch.as_tensor([b["cdr_length"] for b in batch], dtype=torch.long)

    # Canonical mask aliases consumed by the model.
    out["antigen_mask"] = out["antigen_coords_mask"]
    out["framework_mask"] = out["framework_coords_mask"]
    return out


def batch_to_model_input(batch: dict) -> dict:
    return {key: batch[key] for key in MODEL_INPUT_KEYS if key in batch}


def assert_no_target_coords_in_model_input(batch: dict) -> None:
    model_input = batch_to_model_input(batch)
    forbidden = {
        "target_coords",
        "target_coords_global",
        "target_atom_mask",
        "full_ab_coords",
        "full_ab_atom_mask",
        "cdr_global_indices",
        "contact_labels",
    }
    leaked = forbidden.intersection(model_input)
    if leaked:
        raise AssertionError(f"Forbidden target-coordinate keys in model input: {sorted(leaked)}")
    for value in model_input.values():
        if isinstance(value, torch.Tensor) and not torch.isfinite(value.float()).all():
            raise AssertionError("Model input contains non-finite tensor values")
