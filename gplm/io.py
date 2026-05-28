"""Prediction export helpers."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from .fields import extract_field
from .graph import LayeredGraph, graph_name


def _assign_mass_payload(container: dict, field: str, value: float) -> None:
    """Write scalar predictions back into both direct keys and mass-type arrays."""

    container[field] = float(value)
    index_map = {"M_gas": 0, "M_star": 4, "M_bh": 5}
    if field not in index_map:
        return
    mt = list(container.get("SubhaloMassType", []))
    target_len = index_map[field] + 1
    if len(mt) < target_len:
        mt.extend([0.0] * (target_len - len(mt)))
    mt[index_map[field]] = float(value)
    container["SubhaloMassType"] = mt


def export_predictions(graph: LayeredGraph, predictions: dict[str, list[np.ndarray]], out_path: str | Path) -> None:
    data = copy.deepcopy(graph.raw)
    fields = list(predictions)
    if graph.schema == "nodes_links":
        id_to_layer = {}
        for li, layer in enumerate(graph.layers):
            for ni, node in enumerate(layer["nodes"]):
                id_to_layer[node["id"]] = (li, ni)
        for node in data["nodes"]:
            if node.get("id") not in id_to_layer:
                continue
            li, ni = id_to_layer[node["id"]]
            weights = dict(node.get("weights", {}))
            for field in fields:
                value = predictions[field][li][ni]
                if np.isfinite(value):
                    _assign_mass_payload(weights, field, float(value))
            node["weights"] = weights
    else:
        for li, layer in enumerate(data["layers"]):
            for ni, node in enumerate(layer.get("nodes", [])):
                props = dict(node.get("props", {}))
                for field in fields:
                    value = predictions[field][li][ni]
                    if np.isfinite(value):
                        _assign_mass_payload(props, field, float(value))
                    else:
                        props[field] = None
                node["props"] = props
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(data), encoding="utf-8")


def output_path(out_dir: str | Path, graph_path: str | Path, suffix: str) -> Path:
    return Path(out_dir) / f"{graph_name(graph_path)}{suffix}"


def truth_predictions(graph: LayeredGraph, fields: list[str]) -> dict[str, list[np.ndarray]]:
    return {field: [extract_field(layer, field) for layer in graph.layers] for field in fields}
