"""Temporal transport and graph-feature utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fields import extract_field, extract_vector_field, safe_log


@dataclass
class TransportIndex:
    src: np.ndarray
    dst: np.ndarray
    new_mask: np.ndarray
    n_prev: int
    n_curr: int


def build_transport_index(prev_layer: dict, curr_layer: dict) -> TransportIndex:
    prev_ids = prev_layer["id2idx"]
    curr_ids = curr_layer["id2idx"]
    src: list[int] = []
    dst: list[int] = []
    for source_id, target_id in curr_layer.get("time_edges", []):
        if source_id in prev_ids and target_id in curr_ids:
            src.append(prev_ids[source_id])
            dst.append(curr_ids[target_id])
    if not src:
        for node_id in set(prev_ids).intersection(curr_ids):
            src.append(prev_ids[node_id])
            dst.append(curr_ids[node_id])
    n_curr = len(curr_layer.get("nodes", []))
    new_mask = np.ones(n_curr, dtype=bool)
    if dst:
        new_mask[np.asarray(dst, dtype=np.int64)] = False
    return TransportIndex(
        src=np.asarray(src, dtype=np.int64),
        dst=np.asarray(dst, dtype=np.int64),
        new_mask=new_mask,
        n_prev=len(prev_layer.get("nodes", [])),
        n_curr=n_curr,
    )


def transport_numpy(values: np.ndarray, index: TransportIndex) -> np.ndarray:
    out = np.zeros(index.n_curr, dtype=float)
    if index.src.size:
        np.add.at(out, index.dst, np.nan_to_num(values, nan=0.0)[index.src])
    return out


def host_features(layer: dict, mass_log_eps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(layer.get("nodes", []))
    id2idx = layer["id2idx"]
    host_index = np.full(n, -1, dtype=np.int64)
    indegree = np.zeros(n, dtype=float)
    outdegree = np.zeros(n, dtype=float)
    for src, tgt in layer.get("host_edges", []):
        if src in id2idx and tgt in id2idx:
            si = id2idx[src]
            ti = id2idx[tgt]
            host_index[si] = ti
            outdegree[si] += 1.0
            indegree[ti] += 1.0
    halo_mass = np.clip(np.nan_to_num(extract_field(layer, "M_halo"), nan=0.0), 1.0e-12, None)
    host_mass = np.full(n, 1.0e-12, dtype=float)
    for i, h in enumerate(host_index):
        if h >= 0:
            host_mass[i] = max(halo_mass[h], 1.0e-12)
    env = np.column_stack(
        [
            indegree,
            outdegree,
            safe_log(host_mass, mass_log_eps),
            safe_log(halo_mass, mass_log_eps),
            np.log10(host_mass + mass_log_eps),
            np.log10(halo_mass + mass_log_eps),
        ]
    )
    return host_index, indegree, outdegree, halo_mass, env.astype(np.float32)


def host_spatial_features(layer: dict, host_index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = np.nan_to_num(extract_vector_field(layer, "halo_pos"), nan=0.0)
    vel = np.nan_to_num(extract_vector_field(layer, "halo_vel"), nan=0.0)
    dist = np.zeros(len(host_index), dtype=float)
    speed = np.zeros(len(host_index), dtype=float)
    for i, h in enumerate(host_index):
        if h >= 0 and h < len(host_index):
            dist[i] = float(np.linalg.norm(pos[h] - pos[i]))
            speed[i] = float(np.linalg.norm(vel[h] - vel[i]))
    return np.log1p(dist).astype(np.float32), speed.astype(np.float32)
