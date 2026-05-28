"""Field extraction helpers for normalized layered graphs."""

from __future__ import annotations

from typing import Any

import numpy as np


def get_prop(node: dict, name: str) -> Any:
    props = node.get("props")
    if isinstance(props, dict) and name in props:
        return props[name]
    weights = node.get("weights")
    if isinstance(weights, dict) and name in weights:
        return weights[name]
    if name in node:
        return node[name]
    return None


def _first_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if isinstance(value, (list, tuple, np.ndarray)):
            arr = np.asarray(value, dtype=float).reshape(-1)
            if arr.size == 0:
                return None
            return float(arr[0])
        return float(value)
    except (TypeError, ValueError):
        return None


def _mass_type(node: dict, index: int) -> float | None:
    raw = get_prop(node, "SubhaloMassType")
    if raw is None:
        raw = get_prop(node, "MassType")
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if index >= arr.size:
        return None
    return float(arr[index])


def extract_field(layer: dict, field: str) -> np.ndarray:
    """Extract one scalar field for all nodes in a normalized layer."""

    nodes = layer.get("nodes", [])
    out = np.full(len(nodes), np.nan, dtype=float)
    for i, node in enumerate(nodes):
        value = None
        if field == "M_gas":
            value = _mass_type(node, 0)
        elif field == "M_halo":
            value = _mass_type(node, 1)
            if value is None:
                value = _first_float(get_prop(node, "M_halo"))
            if value is None:
                value = _first_float(get_prop(node, "SubhaloMass"))
            if value is None:
                value = _first_float(get_prop(node, "mass_total"))
        elif field == "M_star":
            value = _mass_type(node, 4)
        elif field == "M_bh":
            value = _mass_type(node, 5)
            if value is None:
                value = _first_float(get_prop(node, "SubhaloBHMass"))
        elif field == "halo_pos":
            raise ValueError("Use extract_vector_field for halo_pos.")
        elif field == "halo_vel":
            raise ValueError("Use extract_vector_field for halo_vel.")
        else:
            value = _first_float(get_prop(node, field))
        out[i] = np.nan if value is None else value
    return out


def extract_vector_field(layer: dict, field: str, width: int = 3) -> np.ndarray:
    keys = {
        "halo_pos": ("SubhaloPos", "pos", "position", "pos_ckpch"),
        "halo_vel": ("SubhaloVel", "vel", "velocity"),
    }.get(field, (field,))
    out = np.full((len(layer.get("nodes", [])), width), np.nan, dtype=float)
    for i, node in enumerate(layer.get("nodes", [])):
        raw = None
        for key in keys:
            raw = get_prop(node, key)
            if raw is not None:
                break
        if raw is None:
            continue
        try:
            arr = np.asarray(raw, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            continue
        if arr.size >= width:
            out[i] = arr[:width]
    return out


def safe_log(values: np.ndarray, eps: float) -> np.ndarray:
    return np.log(np.clip(values, 0.0, None) + max(float(eps), 1.0e-12))
