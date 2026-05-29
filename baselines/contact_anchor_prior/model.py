"""PyTorch model for the CHIMERA contact-anchor prior baseline."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import AA_VOCAB_SIZE, BACKBONE_ATOM_COUNT, BACKBONE_CA_INDEX, PAD_AA_IDX


def _mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, out_dim),
    )


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.to(values.dtype).unsqueeze(-1)
    denom = mask_f.sum(dim=1).clamp_min(1.0)
    return (values * mask_f).sum(dim=1) / denom


def _without_architecture_kwargs(kwargs: dict) -> tuple[str, dict]:
    cfg = dict(kwargs)
    architecture = str(cfg.pop("architecture", "deepsets")).lower()
    return architecture, cfg


class ContactAnchorPrior(nn.Module):
    """DeepSets-style contact and coordinate prior in the local anchor frame."""

    def __init__(
        self,
        aa_embed_dim: int = 24,
        cdr_embed_dim: int = 16,
        hidden_dim: int = 128,
        context_dim: int = 128,
        dropout: float = 0.1,
        max_cdr_length: int = 40,
    ) -> None:
        super().__init__()
        self.max_cdr_length = max_cdr_length
        self.aa_embed = nn.Embedding(AA_VOCAB_SIZE, aa_embed_dim, padding_idx=PAD_AA_IDX)
        self.chain_embed = nn.Embedding(2, 4)
        self.cdr_embed = nn.Embedding(6, cdr_embed_dim)

        self.antigen_point = _mlp(3 + aa_embed_dim + 1, hidden_dim, context_dim, dropout)
        self.framework_point = _mlp(3 + aa_embed_dim + 4, hidden_dim, context_dim, dropout)

        global_in = context_dim * 2 + 6 + cdr_embed_dim + 1
        self.global_mlp = _mlp(global_in, hidden_dim, context_dim, dropout)
        residue_in = context_dim + 3 + cdr_embed_dim + 1
        self.residue_mlp = _mlp(residue_in, hidden_dim, hidden_dim, dropout)
        self.out = nn.Linear(hidden_dim, 2 + BACKBONE_ATOM_COUNT * 3)

    def forward(self, batch: dict) -> dict:
        bsz, max_len, _ = batch["pos_features"].shape
        ag_aa = self.aa_embed(batch["antigen_aa"])
        ag_feat = torch.cat([
            batch["antigen_coords"],
            ag_aa,
            batch["antigen_epitope"].unsqueeze(-1),
        ], dim=-1)
        ag_ctx = masked_mean(self.antigen_point(ag_feat), batch["antigen_mask"])

        fw_aa = self.aa_embed(batch["framework_aa"])
        fw_chain = self.chain_embed(batch["framework_chain"].clamp_min(0).clamp_max(1))
        fw_feat = torch.cat([batch["framework_coords"], fw_aa, fw_chain], dim=-1)
        fw_ctx = masked_mean(self.framework_point(fw_feat), batch["framework_mask"])

        if "query_cdr_type" in batch:
            query_cdr_type = batch["query_cdr_type"].clamp_min(0).clamp_max(5)
            cdr_per_res = self.cdr_embed(query_cdr_type)
            cdr_emb = masked_mean(cdr_per_res, batch["residue_mask"])
            length_feature = masked_mean(batch["pos_features"][..., 2:3], batch["residue_mask"])
            len_per_res = batch["pos_features"][..., 2:3]
        else:
            cdr_emb = self.cdr_embed(batch["cdr_type"].clamp_min(0).clamp_max(5))
            length_feature = (batch["cdr_length"].float() / float(self.max_cdr_length)).unsqueeze(-1)
            cdr_per_res = cdr_emb[:, None, :].expand(bsz, max_len, -1)
            len_per_res = length_feature[:, None, :].expand(bsz, max_len, -1)

        if "cdr_segment_anchor_coords" in batch and "cdr_segment_mask" in batch:
            anchor_values = batch["cdr_segment_anchor_coords"].reshape(
                batch["cdr_segment_anchor_coords"].shape[0],
                batch["cdr_segment_anchor_coords"].shape[1],
                -1,
            )
            anchor_flat = masked_mean(anchor_values, batch["cdr_segment_mask"])
        else:
            anchor_flat = batch["anchor_coords"].reshape(batch["anchor_coords"].shape[0], -1)

        global_feat = torch.cat([ag_ctx, fw_ctx, anchor_flat, cdr_emb, length_feature], dim=-1)
        context = self.global_mlp(global_feat)

        context_per_res = context[:, None, :].expand(bsz, max_len, -1)
        residue_feat = torch.cat([
            context_per_res,
            batch["pos_features"],
            cdr_per_res,
            len_per_res,
        ], dim=-1)
        hidden = self.residue_mlp(residue_feat)
        raw = self.out(hidden)
        coord_dim = BACKBONE_ATOM_COUNT * 3
        coord = raw[..., 1 : 1 + coord_dim].reshape(bsz, max_len, BACKBONE_ATOM_COUNT, 3)
        if "query_anchor_atom_coords" in batch and "query_anchor_t" in batch:
            t = batch["query_anchor_t"].to(coord.dtype).unsqueeze(-1).unsqueeze(-1)
            query_init = (1.0 - t) * batch["query_anchor_atom_coords"][..., 0, :, :] + t * batch["query_anchor_atom_coords"][..., 1, :, :]
            coord = query_init + coord
        elif "query_anchor_coords" in batch and "query_anchor_t" in batch:
            t = batch["query_anchor_t"].to(coord.dtype).unsqueeze(-1)
            query_ca_init = (1.0 - t) * batch["query_anchor_coords"][..., 0, :] + t * batch["query_anchor_coords"][..., 1, :]
            query_init = query_ca_init.unsqueeze(-2).expand(-1, -1, BACKBONE_ATOM_COUNT, -1)
            coord = query_init + coord
        coord = coord * batch["residue_mask"].to(coord.dtype).unsqueeze(-1).unsqueeze(-1)
        return {
            "contact_logits": raw[..., 0],
            "coord": coord,
            "log_sigma": raw[..., 1 + coord_dim].clamp(min=-4.0, max=3.0),
        }


def contact_anchor_loss(
    outputs: dict,
    batch: dict,
    positive_weight: float | str = "auto",
    coord_loss: str = "gaussian_nll",
    lambda_coord: float = 1.0,
    lambda_bond: float = 0.02,
    lambda_ca_bond: float = 0.0,
    lambda_omega: float = 0.0,
    lambda_phi_psi: float = 0.0,
    target_bond_length: float = 3.8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    mask = batch["residue_mask"].to(outputs["contact_logits"].dtype)
    labels = batch["contact_labels"].to(outputs["contact_logits"].dtype)

    if positive_weight == "auto":
        pos = (labels * mask).sum()
        neg = ((1.0 - labels) * mask).sum()
        pos_weight_tensor = (neg / pos.clamp_min(1.0)).clamp(min=1.0, max=20.0)
    else:
        pos_weight_tensor = torch.as_tensor(float(positive_weight), device=labels.device)

    bce = F.binary_cross_entropy_with_logits(
        outputs["contact_logits"],
        labels,
        pos_weight=pos_weight_tensor,
        reduction="none",
    )
    contact_loss = (bce * mask).sum() / mask.sum().clamp_min(1.0)

    contact_mask = mask * labels
    coord_err = outputs["coord"] - batch["target_coords"]
    if coord_err.dim() == 4:
        atom_mask = batch.get("target_atom_mask")
        if atom_mask is None:
            atom_mask = torch.ones_like(coord_err[..., 0])
        atom_mask = atom_mask.to(coord_err.dtype)
        coord_mask = contact_mask.unsqueeze(-1) * atom_mask
        active_residue = (coord_mask.sum(dim=-1) > 0).to(coord_err.dtype)
        dim_count = atom_mask.sum(dim=-1) * 3.0
    else:
        coord_mask = contact_mask
        active_residue = contact_mask
        dim_count = torch.full_like(contact_mask, coord_err.shape[-1], dtype=coord_err.dtype)

    if coord_loss == "huber":
        per_dim = F.smooth_l1_loss(outputs["coord"], batch["target_coords"], reduction="none")
        if coord_err.dim() == 4:
            per_res = (per_dim * atom_mask.unsqueeze(-1)).sum(dim=(-1, -2))
        else:
            per_res = per_dim.sum(dim=-1)
    elif coord_loss == "gaussian_nll":
        log_sigma = outputs["log_sigma"]
        sigma = torch.exp(log_sigma).clamp_min(1e-3)
        if coord_err.dim() == 4:
            sq_mahal = (coord_err.pow(2) * atom_mask.unsqueeze(-1)).sum(dim=(-1, -2)) / sigma.pow(2)
        else:
            sq_mahal = coord_err.pow(2).sum(dim=-1) / sigma.pow(2)
        per_res = 0.5 * (
            sq_mahal
            + 2.0 * dim_count * log_sigma
            + dim_count * math.log(2.0 * math.pi)
        )
    else:
        raise ValueError(f"Unknown coord_loss={coord_loss}")
    coord_denom = active_residue.sum().clamp_min(1.0)
    coord_loss_value = (per_res * active_residue).sum() / coord_denom

    coord = outputs["coord"]
    target_coord = batch["target_coords"]
    coord_ca = coord[..., BACKBONE_CA_INDEX, :] if coord.dim() == 4 else coord
    pair_mask = mask[:, 1:] * mask[:, :-1]
    if "cdr_segment_id" in batch:
        pair_mask = pair_mask * (batch["cdr_segment_id"][:, 1:] == batch["cdr_segment_id"][:, :-1]).to(pair_mask.dtype)
    if pair_mask.sum() > 0:
        d = torch.linalg.norm(coord_ca[:, 1:, :] - coord_ca[:, :-1, :], dim=-1)
        # Local-frame target bond length is scaled by each sample's anchor distance.
        local_target = target_bond_length / batch["frame_scale"].clamp_min(1.0)
        bond_err = (d - local_target[:, None]).abs()
        bond_loss = (bond_err * pair_mask).sum() / pair_mask.sum().clamp_min(1.0)
    else:
        bond_loss = torch.zeros((), device=mask.device)

    ca_bond_loss = torch.zeros((), device=mask.device)
    omega_loss = torch.zeros((), device=mask.device)
    phi_psi_loss = torch.zeros((), device=mask.device)
    if coord.dim() == 4:
        ca_bond_loss = _ca_bond_regularizer(coord, batch, pair_mask, target_bond_length)
        omega_loss = _omega_regularizer(coord, batch, pair_mask)
        phi_psi_loss = _phi_psi_regularizer(coord, target_coord, batch, pair_mask)

    total = (
        contact_loss
        + float(lambda_coord) * coord_loss_value
        + float(lambda_bond) * bond_loss
        + float(lambda_ca_bond) * ca_bond_loss
        + float(lambda_omega) * omega_loss
        + float(lambda_phi_psi) * phi_psi_loss
    )
    metrics = {
        "loss": total.detach(),
        "contact_loss": contact_loss.detach(),
        "coord_loss": coord_loss_value.detach(),
        "bond_loss": bond_loss.detach(),
        "ca_bond_loss": ca_bond_loss.detach(),
        "omega_loss": omega_loss.detach(),
        "phi_psi_loss": phi_psi_loss.detach(),
        "pos_weight": pos_weight_tensor.detach(),
    }
    return total, metrics


def _masked_mean_loss(values: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    valid = valid_mask.to(values.dtype)
    return (values * valid).sum() / valid.sum().clamp_min(1.0)


def _standard_dihedral_unit(
    p0: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    p3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = F.normalize(b1, dim=-1, eps=1e-4)
    v = b0 - (b0 * b1).sum(dim=-1, keepdim=True) * b1
    w = b2 - (b2 * b1).sum(dim=-1, keepdim=True) * b1
    v = F.normalize(v, dim=-1, eps=1e-4)
    w = F.normalize(w, dim=-1, eps=1e-4)
    cos_value = (v * w).sum(dim=-1)
    sin_value = (torch.cross(b1, v, dim=-1) * w).sum(dim=-1)
    return cos_value, sin_value


def _dihedral_unit_match_loss(
    pred_cos: torch.Tensor,
    pred_sin: torch.Tensor,
    target_cos: torch.Tensor,
    target_sin: torch.Tensor,
) -> torch.Tensor:
    return (pred_cos - target_cos).pow(2) + (pred_sin - target_sin).pow(2)


def _backbone_pair_atom_mask(batch: dict, pair_mask: torch.Tensor) -> torch.Tensor:
    if "target_atom_mask" not in batch:
        return pair_mask
    atom_mask = batch["target_atom_mask"].to(pair_mask.dtype)
    bb_valid = atom_mask[:, :, :BACKBONE_ATOM_COUNT].prod(dim=-1)
    return pair_mask * bb_valid[:, 1:] * bb_valid[:, :-1]


def _ca_bond_regularizer(
    coord: torch.Tensor,
    batch: dict,
    pair_mask: torch.Tensor,
    target_bond_length: float,
) -> torch.Tensor:
    valid = _backbone_pair_atom_mask(batch, pair_mask)
    ca = coord[..., BACKBONE_CA_INDEX, :]
    dist = torch.linalg.norm(ca[:, 1:] - ca[:, :-1], dim=-1)
    local_target = float(target_bond_length) / batch["frame_scale"].clamp_min(1.0)
    values = F.smooth_l1_loss(dist, local_target[:, None].expand_as(dist), reduction="none")
    return _masked_mean_loss(values, valid)


def _omega_regularizer(coord: torch.Tensor, batch: dict, pair_mask: torch.Tensor) -> torch.Tensor:
    valid = _backbone_pair_atom_mask(batch, pair_mask)
    ca = coord[..., BACKBONE_CA_INDEX, :]
    n = coord[..., 0, :]
    c = coord[..., 2, :]
    omega_cos, omega_sin = _standard_dihedral_unit(ca[:, :-1], c[:, :-1], n[:, 1:], ca[:, 1:])
    values = (omega_cos + 1.0).pow(2) + omega_sin.pow(2)
    return _masked_mean_loss(values, valid)


def _phi_psi_regularizer(
    coord: torch.Tensor,
    target_coord: torch.Tensor,
    batch: dict,
    pair_mask: torch.Tensor,
) -> torch.Tensor:
    valid = _backbone_pair_atom_mask(batch, pair_mask)
    n = coord[..., 0, :]
    ca = coord[..., BACKBONE_CA_INDEX, :]
    c = coord[..., 2, :]
    target_n = target_coord[..., 0, :]
    target_ca = target_coord[..., BACKBONE_CA_INDEX, :]
    target_c = target_coord[..., 2, :]

    pred_psi_cos, pred_psi_sin = _standard_dihedral_unit(n[:, :-1], ca[:, :-1], c[:, :-1], n[:, 1:])
    true_psi_cos, true_psi_sin = _standard_dihedral_unit(
        target_n[:, :-1], target_ca[:, :-1], target_c[:, :-1], target_n[:, 1:],
    )
    pred_phi_cos, pred_phi_sin = _standard_dihedral_unit(c[:, :-1], n[:, 1:], ca[:, 1:], c[:, 1:])
    true_phi_cos, true_phi_sin = _standard_dihedral_unit(
        target_c[:, :-1], target_n[:, 1:], target_ca[:, 1:], target_c[:, 1:],
    )

    psi_loss = _dihedral_unit_match_loss(
        pred_psi_cos,
        pred_psi_sin,
        true_psi_cos.detach(),
        true_psi_sin.detach(),
    )
    phi_loss = _dihedral_unit_match_loss(
        pred_phi_cos,
        pred_phi_sin,
        true_phi_cos.detach(),
        true_phi_sin.detach(),
    )
    values = 0.5 * (phi_loss + psi_loss)
    return _masked_mean_loss(values, valid)


def build_contact_anchor_model(model_cfg: dict | None = None) -> nn.Module:
    """Instantiate the configured contact-anchor prior architecture."""
    architecture, kwargs = _without_architecture_kwargs(model_cfg or {})
    if architecture == "deepsets":
        allowed = {
            "aa_embed_dim",
            "cdr_embed_dim",
            "hidden_dim",
            "context_dim",
            "dropout",
            "max_cdr_length",
        }
        return ContactAnchorPrior(**{k: v for k, v in kwargs.items() if k in allowed})
    if architecture == "egnn":
        from egnn_model import EGNNContactAnchorPrior

        allowed = {
            "aa_embed_dim",
            "cdr_embed_dim",
            "hidden_dim",
            "context_dim",
            "dropout",
            "max_cdr_length",
            "num_layers",
            "k_neighbors",
            "query_context_neighbors",
            "coord_residual_scale",
        }
        return EGNNContactAnchorPrior(**{k: v for k, v in kwargs.items() if k in allowed})
    raise ValueError(f"Unknown contact-anchor architecture: {architecture}")
