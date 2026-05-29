"""PyTorch-only EGNN variant for the CHIMERA contact-anchor prior."""

from __future__ import annotations

import torch
import torch.nn as nn

from dataset import AA_VOCAB_SIZE, BACKBONE_ATOM_COUNT, BACKBONE_CA_INDEX, PAD_AA_IDX
from model import _mlp


class EGNNLayer(nn.Module):
    """Equivariant message-passing layer with dense per-sample directed edges."""

    def __init__(self, hidden_dim: int, edge_dim: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        self.edge_mlp = _mlp(hidden_dim * 2 + edge_dim, hidden_dim, hidden_dim, dropout)
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh(),
        )
        self.node_mlp = _mlp(hidden_dim * 2, hidden_dim, hidden_dim, dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if src.numel() == 0:
            return h, x

        rel = x[src] - x[dst]
        dist2 = rel.pow(2).sum(dim=-1, keepdim=True)
        edge_input = torch.cat([h[src], h[dst], dist2], dim=-1)
        msg = self.edge_mlp(edge_input)

        coord_weight = self.coord_mlp(msg)
        coord_update = torch.zeros_like(x)
        coord_update.index_add_(0, dst, rel * coord_weight)
        deg = torch.bincount(dst, minlength=x.shape[0]).to(x.dtype).clamp_min(1.0).unsqueeze(-1)
        x = x + coord_update / deg

        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg)
        h = self.norm(h + self.node_mlp(torch.cat([h, agg / deg], dim=-1)))
        return h, x


class EGNNContactAnchorPrior(nn.Module):
    """EGNN contact and coordinate prior using only native-free model inputs."""

    def __init__(
        self,
        aa_embed_dim: int = 24,
        cdr_embed_dim: int = 16,
        hidden_dim: int = 128,
        context_dim: int = 128,
        dropout: float = 0.1,
        max_cdr_length: int = 40,
        num_layers: int = 4,
        k_neighbors: int = 32,
        query_context_neighbors: int = 16,
        coord_residual_scale: float = 0.25,
    ) -> None:
        super().__init__()
        del context_dim
        self.max_cdr_length = max_cdr_length
        self.k_neighbors = int(k_neighbors)
        self.query_context_neighbors = int(query_context_neighbors)
        self.coord_residual_scale = float(coord_residual_scale)

        self.aa_embed = nn.Embedding(AA_VOCAB_SIZE, aa_embed_dim, padding_idx=PAD_AA_IDX)
        self.chain_embed = nn.Embedding(2, 4)
        self.cdr_embed = nn.Embedding(6, cdr_embed_dim)
        self.node_type_embed = nn.Embedding(4, 8)
        self.anchor_side_embed = nn.Embedding(2, 4)

        self.antigen_node = _mlp(3 + aa_embed_dim + 1 + 8, hidden_dim, hidden_dim, dropout)
        self.framework_node = _mlp(3 + aa_embed_dim + 4 + 8, hidden_dim, hidden_dim, dropout)
        self.anchor_node = _mlp(3 + 4 + 8, hidden_dim, hidden_dim, dropout)
        self.query_node = _mlp(3 + 3 + cdr_embed_dim + 1 + 8, hidden_dim, hidden_dim, dropout)

        self.layers = nn.ModuleList(
            EGNNLayer(hidden_dim=hidden_dim, edge_dim=1, dropout=dropout)
            for _ in range(int(num_layers))
        )
        self.output_head = _mlp(hidden_dim, hidden_dim, 2 + BACKBONE_ATOM_COUNT * 3, dropout)

    def forward(self, batch: dict) -> dict:
        graph = self._build_batch_graph(batch)
        h = graph["h"]
        x = graph["x"]
        src = graph["src"]
        dst = graph["dst"]
        for layer in self.layers:
            h, x = layer(h, x, src, dst)

        query_index = graph["query_index"]
        query_mask = graph["query_mask"]
        query_h = h[query_index]
        query_x = x[query_index]
        raw = self.output_head(query_h)
        coord_dim = BACKBONE_ATOM_COUNT * 3
        coord_delta = raw[..., 1 : 1 + coord_dim].reshape(
            raw.shape[0], raw.shape[1], BACKBONE_ATOM_COUNT, 3,
        )
        if "query_atom_init" in graph:
            ca_shift = query_x - graph["query_atom_init"][..., BACKBONE_CA_INDEX, :]
            coord = (
                graph["query_atom_init"]
                + ca_shift.unsqueeze(-2)
                + self.coord_residual_scale * coord_delta
            )
        else:
            coord = query_x.unsqueeze(-2).expand(-1, -1, BACKBONE_ATOM_COUNT, -1) + self.coord_residual_scale * coord_delta
        log_sigma = raw[..., 1 + coord_dim].clamp(min=-4.0, max=3.0)
        coord = coord * query_mask.to(coord.dtype).unsqueeze(-1).unsqueeze(-1)
        log_sigma = log_sigma * query_mask.to(log_sigma.dtype) - 4.0 * (~query_mask).to(log_sigma.dtype)
        return {
            "contact_logits": raw[..., 0],
            "coord": coord,
            "log_sigma": log_sigma,
        }

    def _build_batch_graph(self, batch: dict) -> dict[str, torch.Tensor]:
        node_h: list[torch.Tensor] = []
        node_x: list[torch.Tensor] = []
        query_indices: list[torch.Tensor] = []
        query_atom_init: list[torch.Tensor] = []
        edge_src: list[torch.Tensor] = []
        edge_dst: list[torch.Tensor] = []
        offset = 0
        bsz = batch["cdr_type"].shape[0]
        for idx in range(bsz):
            sample = self._build_sample_nodes(batch, idx)
            node_h.append(sample["h"])
            node_x.append(sample["x"])
            query_indices.append(sample["query_index"] + offset)
            query_atom_init.append(sample["query_atom_init"])
            src, dst = self._build_edges(
                sample["x"].detach(),
                sample["anchor_start"],
                sample["query_start"],
                sample["length"],
                sample["anchor_pairs"],
                sample["segment_id"],
            )
            if src.numel() > 0:
                edge_src.append(src + offset)
                edge_dst.append(dst + offset)
            offset += sample["x"].shape[0]

        device = batch["anchor_coords"].device
        empty = torch.empty(0, dtype=torch.long, device=device)
        return {
            "h": torch.cat(node_h, dim=0),
            "x": torch.cat(node_x, dim=0),
            "query_index": torch.stack(query_indices, dim=0),
            "query_atom_init": torch.stack(query_atom_init, dim=0),
            "query_mask": torch.arange(batch["pos_features"].shape[1], device=device)[None, :] < batch["cdr_length"][:, None],
            "src": torch.cat(edge_src, dim=0) if edge_src else empty,
            "dst": torch.cat(edge_dst, dim=0) if edge_dst else empty,
        }

    def _build_sample_nodes(self, batch: dict, idx: int) -> dict:
        device = batch["anchor_coords"].device
        dtype = batch["anchor_coords"].dtype
        max_len = batch["pos_features"].shape[1]
        length = int(batch["cdr_length"][idx].detach().cpu().item())

        node_h: list[torch.Tensor] = []
        node_x: list[torch.Tensor] = []

        ag_n = int(batch["antigen_mask"][idx].sum().detach().cpu().item())
        if ag_n:
            ag_coord = batch["antigen_coords"][idx, :ag_n]
            ag_aa = self.aa_embed(batch["antigen_aa"][idx, :ag_n])
            ag_epi = batch["antigen_epitope"][idx, :ag_n].unsqueeze(-1)
            ag_type = self.node_type_embed(torch.zeros(ag_n, dtype=torch.long, device=device))
            node_h.append(self.antigen_node(torch.cat([ag_coord, ag_aa, ag_epi, ag_type], dim=-1)))
            node_x.append(ag_coord)

        fw_n = int(batch["framework_mask"][idx].sum().detach().cpu().item())
        if fw_n:
            fw_coord = batch["framework_coords"][idx, :fw_n]
            fw_aa = self.aa_embed(batch["framework_aa"][idx, :fw_n])
            fw_chain = self.chain_embed(batch["framework_chain"][idx, :fw_n].clamp_min(0).clamp_max(1))
            fw_type = self.node_type_embed(torch.full((fw_n,), 1, dtype=torch.long, device=device))
            node_h.append(self.framework_node(torch.cat([fw_coord, fw_aa, fw_chain, fw_type], dim=-1)))
            node_x.append(fw_coord)

        anchor_start = sum(part.shape[0] for part in node_h)
        if "cdr_segment_anchor_coords" in batch and "cdr_segment_mask" in batch:
            n_segments = int(batch["cdr_segment_mask"][idx].sum().detach().cpu().item())
            anchor_coord = batch["cdr_segment_anchor_coords"][idx, :n_segments].reshape(-1, 3)
        else:
            n_segments = 1
            anchor_coord = batch["anchor_coords"][idx]
        anchor_count = anchor_coord.shape[0]
        anchor_side = self.anchor_side_embed(
            torch.arange(anchor_count, dtype=torch.long, device=device) % 2
        )
        anchor_type = self.node_type_embed(torch.full((anchor_count,), 2, dtype=torch.long, device=device))
        node_h.append(self.anchor_node(torch.cat([anchor_coord, anchor_side, anchor_type], dim=-1)))
        node_x.append(anchor_coord)

        query_start = anchor_start + anchor_count
        query_coord = self._initial_query_coords(batch, idx, anchor_coord, length, max_len, device, dtype)
        query_atom_init = self._initial_query_atom_coords(batch, idx, query_coord, length, max_len, device, dtype)
        if "query_cdr_type" in batch:
            query_cdr_type = batch["query_cdr_type"][idx].clamp_min(0).clamp_max(5)
            cdr_emb = self.cdr_embed(query_cdr_type)
        else:
            cdr_emb = self.cdr_embed(batch["cdr_type"][idx].clamp_min(0).clamp_max(5)).expand(max_len, -1)
        len_feature = batch["pos_features"][idx, :, 2:3].clamp_min(0.0)
        query_type = self.node_type_embed(torch.full((max_len,), 3, dtype=torch.long, device=device))
        query_feat = torch.cat([
            query_coord,
            batch["pos_features"][idx],
            cdr_emb,
            len_feature,
            query_type,
        ], dim=-1)
        query_hidden = self.query_node(query_feat)
        query_mask = torch.arange(max_len, device=device) < length
        query_hidden = query_hidden * query_mask.to(query_hidden.dtype).unsqueeze(-1)
        node_h.append(query_hidden)
        node_x.append(query_coord)

        h = torch.cat(node_h, dim=0)
        x = torch.cat(node_x, dim=0)
        return {
            "h": h,
            "x": x,
            "anchor_start": anchor_start,
            "query_start": query_start,
            "query_index": torch.arange(query_start, query_start + max_len, device=device),
            "query_atom_init": query_atom_init,
            "length": length,
            "anchor_pairs": max(n_segments, 1),
            "segment_id": batch["cdr_segment_id"][idx] if "cdr_segment_id" in batch else torch.zeros(max_len, dtype=torch.long, device=device),
        }

    def _initial_query_coords(
        self,
        batch: dict,
        idx: int,
        anchor_coord: torch.Tensor,
        length: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        query = torch.zeros((max_len, 3), dtype=dtype, device=device)
        if length <= 0:
            return query
        if "query_anchor_coords" in batch and "query_anchor_t" in batch:
            anchors = batch["query_anchor_coords"][idx, :length]
            t = batch["query_anchor_t"][idx, :length].to(dtype=dtype).unsqueeze(-1)
            query[:length] = (1.0 - t) * anchors[:, 0, :] + t * anchors[:, 1, :]
            return query
        t = torch.linspace(
            1.0 / float(length + 1),
            float(length) / float(length + 1),
            length,
            dtype=dtype,
            device=device,
        ).unsqueeze(-1)
        query[:length] = (1.0 - t) * anchor_coord[0:1] + t * anchor_coord[1:2]
        return query

    def _initial_query_atom_coords(
        self,
        batch: dict,
        idx: int,
        query_ca: torch.Tensor,
        length: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        query_atoms = query_ca.unsqueeze(-2).expand(-1, BACKBONE_ATOM_COUNT, -1).clone()
        if length <= 0:
            return query_atoms
        if "query_anchor_atom_coords" in batch and "query_anchor_t" in batch:
            anchors = batch["query_anchor_atom_coords"][idx, :length]
            t = batch["query_anchor_t"][idx, :length].to(dtype=dtype).unsqueeze(-1).unsqueeze(-1)
            query_atoms[:length] = (1.0 - t) * anchors[:, 0, :, :] + t * anchors[:, 1, :, :]
        return query_atoms

    def _build_edges(
        self,
        coords: torch.Tensor,
        anchor_start: int,
        query_start: int,
        length: int,
        anchor_pairs: int,
        segment_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = coords.device
        valid_context = query_start
        valid_query = torch.arange(query_start, query_start + length, device=device)
        valid_nodes = torch.cat([
            torch.arange(valid_context, device=device),
            valid_query,
        ])
        src_parts: list[torch.Tensor] = []
        dst_parts: list[torch.Tensor] = []

        if valid_nodes.numel() > 1 and self.k_neighbors > 0:
            sub_coords = coords[valid_nodes]
            dist = torch.cdist(sub_coords, sub_coords)
            eye = torch.eye(valid_nodes.numel(), dtype=torch.bool, device=device)
            dist = dist.masked_fill(eye, float("inf"))
            k = min(self.k_neighbors, valid_nodes.numel() - 1)
            nn_idx = dist.topk(k, largest=False).indices
            src_parts.append(valid_nodes[nn_idx.reshape(-1)])
            dst_parts.append(valid_nodes.repeat_interleave(k))

        context_nodes = torch.arange(anchor_start, device=device)
        for q_pos in range(length):
            q = query_start + q_pos
            seg = int(segment_id[q_pos].detach().cpu().item()) if q_pos < segment_id.shape[0] else 0
            if 0 <= seg < anchor_pairs:
                pre_anchor = anchor_start + 2 * seg
                post_anchor = pre_anchor + 1
                src_parts.append(torch.tensor([pre_anchor, post_anchor, q, q], dtype=torch.long, device=device))
                dst_parts.append(torch.tensor([q, q, pre_anchor, post_anchor], dtype=torch.long, device=device))
        if length > 1:
            pos = torch.arange(length - 1, dtype=torch.long, device=device)
            same_segment = segment_id[: length - 1] == segment_id[1:length]
            same_segment = same_segment & (segment_id[: length - 1] >= 0)
            if same_segment.any():
                left = query_start + pos[same_segment]
                right = left + 1
                src_parts.extend([left, right])
                dst_parts.extend([right, left])
        for q_pos in range(length):
            q = query_start + q_pos
            if context_nodes.numel() > 0 and self.query_context_neighbors > 0:
                dist = torch.linalg.norm(coords[context_nodes] - coords[q], dim=-1)
                k = min(self.query_context_neighbors, context_nodes.numel())
                nearest = context_nodes[dist.topk(k, largest=False).indices]
                src_parts.append(nearest)
                dst_parts.append(torch.full((k,), q, dtype=torch.long, device=device))

        if not src_parts:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty
        return torch.cat(src_parts, dim=0), torch.cat(dst_parts, dim=0)
