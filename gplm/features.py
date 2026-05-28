"""Static step preparation and dynamic feature construction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .constants import DEFAULT_MASS_LOG_EPS, LOG_FIELDS, MASS_ZERO_EPS
from .diffstar import DiffStarConfig, stellar_increment_torch
from .fields import extract_field, safe_log
from .transport import TransportIndex, build_transport_index, host_features, host_spatial_features, transport_numpy


@dataclass
class StepStatic:
    prev_layer: dict
    curr_layer: dict
    transport: TransportIndex
    fields: list[str]
    dt: float
    redshift: float
    snap: int
    curr_truth: dict[str, np.ndarray]
    halo_mass: np.ndarray
    static_features: np.ndarray
    host_edges: np.ndarray
    host_attr: np.ndarray
    temporal_edges: np.ndarray
    temporal_attr: np.ndarray
    transport_halo: np.ndarray
    diffstar: DiffStarConfig | None


def prepare_step(
    prev_layer: dict,
    curr_layer: dict,
    fields: list[str],
    mass_log_eps: float = DEFAULT_MASS_LOG_EPS,
    diffstar: DiffStarConfig | None = None,
) -> StepStatic:
    tindex = build_transport_index(prev_layer, curr_layer)
    dt = float(curr_layer["time"] - prev_layer["time"])
    redshift = float(curr_layer.get("redshift") or 0.0)
    host_index, _, _, halo_mass, env = host_features(curr_layer, mass_log_eps)
    host_dist, host_speed = host_spatial_features(curr_layer, host_index)
    is_sat = (host_index >= 0).astype(np.float32).reshape(-1, 1)
    static = np.column_stack(
        [
            env,
            is_sat,
            host_dist,
            host_speed,
            np.full(len(host_index), redshift, dtype=np.float32),
            np.full(len(host_index), dt, dtype=np.float32),
        ]
    ).astype(np.float32)
    id2idx = curr_layer["id2idx"]
    host_rows: list[tuple[int, int]] = []
    host_attrs: list[list[float]] = []
    for src_id, tgt_id in curr_layer.get("host_edges", []):
        if src_id not in id2idx or tgt_id not in id2idx:
            continue
        child = id2idx[src_id]
        host = id2idx[tgt_id]
        mh_child = max(float(halo_mass[child]), 1.0e-12)
        mh_host = max(float(halo_mass[host]), 1.0e-12)
        host_rows.append((child, host))
        host_attrs.append([np.log(mh_child + mass_log_eps), np.log(mh_host + mass_log_eps), dt, 0.0])
        host_rows.append((host, child))
        host_attrs.append([np.log(mh_host + mass_log_eps), np.log(mh_child + mass_log_eps), dt, 1.0])
    temporal_rows = [(i, i) for i, is_new in enumerate(tindex.new_mask) if not is_new]
    curr_truth = {field: np.nan_to_num(extract_field(curr_layer, field), nan=0.0).astype(np.float32) for field in fields}
    prev_halo = extract_field(prev_layer, "M_halo")
    transport_halo = transport_numpy(prev_halo, tindex).astype(np.float32)
    return StepStatic(
        prev_layer=prev_layer,
        curr_layer=curr_layer,
        transport=tindex,
        fields=fields,
        dt=dt,
        redshift=redshift,
        snap=int(curr_layer["snap"]),
        curr_truth=curr_truth,
        halo_mass=halo_mass.astype(np.float32),
        static_features=static,
        host_edges=np.asarray(host_rows, dtype=np.int64).T if host_rows else np.zeros((2, 0), dtype=np.int64),
        host_attr=np.asarray(host_attrs, dtype=np.float32) if host_attrs else np.zeros((0, 4), dtype=np.float32),
        temporal_edges=np.asarray(temporal_rows, dtype=np.int64).T if temporal_rows else np.zeros((2, 0), dtype=np.int64),
        temporal_attr=np.full((len(temporal_rows), 1), dt, dtype=np.float32) if temporal_rows else np.zeros((0, 1), dtype=np.float32),
        transport_halo=transport_halo,
        diffstar=diffstar,
    )


def transport_torch(prev_values: torch.Tensor, step: StepStatic, device: torch.device) -> torch.Tensor:
    out = torch.zeros(step.transport.n_curr, dtype=prev_values.dtype, device=device)
    if step.transport.src.size:
        src = torch.as_tensor(step.transport.src, dtype=torch.long, device=device)
        dst = torch.as_tensor(step.transport.dst, dtype=torch.long, device=device)
        out.index_add_(0, dst, prev_values.index_select(0, src))
    return out


def build_dynamic_tensors(
    step: StepStatic,
    previous_state: dict[str, torch.Tensor],
    mass_log_eps: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    transported: dict[str, torch.Tensor] = {}
    y_cols: list[torch.Tensor] = []
    mask_cols: list[torch.Tensor] = []
    for field in step.fields:
        base = transport_torch(previous_state[field], step, device)
        transported[field] = torch.clamp(base, min=0.0)
    if step.diffstar is not None and step.diffstar.star_field in transported:
        gas_input = transported.get(step.diffstar.gas_field)
        star_adjust = stellar_increment_torch(
            torch.as_tensor(step.transport_halo, dtype=torch.float32, device=device),
            torch.as_tensor(step.halo_mass, dtype=torch.float32, device=device),
            float(step.prev_layer["time"]),
            float(step.curr_layer["time"]),
            step.diffstar,
            transported_gas=gas_input,
        )
        transported[step.diffstar.star_field] = torch.clamp(transported[step.diffstar.star_field] + star_adjust, min=0.0)
    feature_cols = [torch.log(transported[field] + mass_log_eps).view(-1, 1) for field in step.fields]
    for field in step.fields:
        truth = torch.as_tensor(step.curr_truth[field], dtype=torch.float32, device=device)
        base = transported[field]
        if field in LOG_FIELDS:
            target = torch.log(torch.clamp(truth, min=0.0) + mass_log_eps) - torch.log(torch.clamp(base, min=0.0) + mass_log_eps)
            valid = torch.isfinite(target)
            zero_prev = base <= MASS_ZERO_EPS
            zero_curr = truth <= MASS_ZERO_EPS
            valid = valid & ~(zero_prev & zero_curr)
        else:
            target = truth - base
            valid = torch.isfinite(target)
        new_mask = torch.as_tensor(step.transport.new_mask, dtype=torch.bool, device=device)
        valid = valid & ~new_mask
        target = torch.nan_to_num(target, nan=0.0)
        target = torch.where(new_mask, torch.zeros_like(target), target)
        y_cols.append(target.view(-1, 1))
        mask_cols.append(valid.float().view(-1, 1))
    history_cols = []
    for field in step.fields:
        history_cols.append((transported[field] > MASS_ZERO_EPS).float().view(-1, 1))
    static = torch.as_tensor(step.static_features, dtype=torch.float32, device=device)
    x = torch.cat(feature_cols + history_cols + [static], dim=1)
    y = torch.cat(y_cols, dim=1)
    mask = torch.cat(mask_cols, dim=1)
    return x, y, mask, transported
