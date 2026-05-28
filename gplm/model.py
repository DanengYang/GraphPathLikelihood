"""Small pure-PyTorch graph residual model."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn


@dataclass
class ModelConfig:
    in_dim: int
    n_fields: int = 2
    hidden_dim: int = 192
    message_layers: int = 5
    mlp_hidden: int = 192
    mlp_layers: int = 2
    dropout: float = 0.05
    full_covariance: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def make_mlp(in_dim: int, hidden_dim: int, out_dim: int, layers: int, dropout: float = 0.0) -> nn.Sequential:
    mods: list[nn.Module] = []
    last = in_dim
    for _ in range(max(layers, 1)):
        mods.extend([nn.Linear(last, hidden_dim), nn.SiLU(), nn.LayerNorm(hidden_dim)])
        if dropout > 0.0:
            mods.append(nn.Dropout(dropout))
        last = hidden_dim
    mods.append(nn.Linear(last, out_dim))
    return nn.Sequential(*mods)


class MessageBlock(nn.Module):
    def __init__(self, hidden_dim: int, temp_edge_dim: int = 1, host_edge_dim: int = 4, dropout: float = 0.0):
        super().__init__()
        self.temp_msg = nn.Sequential(nn.Linear(hidden_dim + temp_edge_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.host_msg = nn.Sequential(nn.Linear(hidden_dim + host_edge_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.update = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))
        self.norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def _aggregate(messages: torch.Tensor, dst: torch.Tensor, n_nodes: int) -> torch.Tensor:
        out = messages.new_zeros((n_nodes, messages.size(-1)))
        if messages.numel():
            out.index_add_(0, dst, messages)
            deg = messages.new_zeros((n_nodes, 1))
            deg.index_add_(0, dst, torch.ones((messages.size(0), 1), device=messages.device, dtype=messages.dtype))
            out = out / deg.clamp(min=1.0)
        return out

    def forward(
        self,
        h: torch.Tensor,
        temporal_edges: torch.Tensor,
        temporal_attr: torch.Tensor,
        host_edges: torch.Tensor,
        host_attr: torch.Tensor,
    ) -> torch.Tensor:
        n = h.size(0)
        temp_agg = h.new_zeros(h.shape)
        if temporal_edges.numel():
            src, dst = temporal_edges[0], temporal_edges[1]
            msg = self.temp_msg(torch.cat([h.index_select(0, src), temporal_attr], dim=1))
            temp_agg = self._aggregate(msg, dst, n)
        host_agg = h.new_zeros(h.shape)
        if host_edges.numel():
            src, dst = host_edges[0], host_edges[1]
            msg = self.host_msg(torch.cat([h.index_select(0, src), host_attr], dim=1))
            host_agg = self._aggregate(msg, dst, n)
        update = self.update(torch.cat([h, temp_agg, host_agg], dim=1))
        return self.norm(h + update)


class GPLMModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.input = nn.Sequential(nn.Linear(config.in_dim, config.hidden_dim), nn.SiLU(), nn.LayerNorm(config.hidden_dim))
        self.blocks = nn.ModuleList([MessageBlock(config.hidden_dim, dropout=config.dropout) for _ in range(config.message_layers)])
        self.drift = make_mlp(config.hidden_dim, config.mlp_hidden, config.n_fields, config.mlp_layers, config.dropout)
        diff_out = config.n_fields * (config.n_fields + 1) // 2 if config.full_covariance else config.n_fields
        self.diffusion = make_mlp(config.hidden_dim, config.mlp_hidden, diff_out, config.mlp_layers, config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        temporal_edges: torch.Tensor,
        temporal_attr: torch.Tensor,
        host_edges: torch.Tensor,
        host_attr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.input(x)
        for block in self.blocks:
            h = block(h, temporal_edges, temporal_attr, host_edges, host_attr)
        drift = self.drift(h)
        raw_diff = self.diffusion(h)
        if not self.config.full_covariance:
            return drift, raw_diff
        return drift, self._to_cholesky(raw_diff)

    def _to_cholesky(self, raw: torch.Tensor) -> torch.Tensor:
        n = self.config.n_fields
        out = raw.new_zeros((raw.size(0), n, n))
        idx = 0
        for row in range(n):
            for col in range(row + 1):
                val = raw[:, idx]
                if row == col:
                    val = torch.exp(val)
                out[:, row, col] = val
                idx += 1
        return out
