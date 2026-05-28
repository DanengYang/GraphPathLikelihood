"""Layered graph loading, normalization, and split helpers."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Iterable

from .constants import HOST_EDGE_KINDS, TEMPORAL_EDGE_KINDS
from .cosmology import scale_to_redshift, snap_to_scale, snap_to_time


def _rank_from_path(path: str | Path) -> int | None:
    match = re.search(r"rank(\d+)", str(path))
    return int(match.group(1)) if match else None


def graph_name(path: str | Path) -> str:
    p = Path(path)
    return p.parent.name or p.stem


def discover_graphs(root: str | Path = "dataGraphs") -> list[Path]:
    return sorted(Path(root).glob("v2_graphs_rank*_cut1e9/*/layered_graph.json"), key=lambda p: (_rank_from_path(p) or 10**9, str(p)))


def write_default_splits(data_root: str | Path = "dataGraphs", out_dir: str | Path = ".") -> None:
    graphs = discover_graphs(data_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train = [p for p in graphs if (_rank_from_path(p) or 0) % 2 == 0]
    test = [p for p in graphs if (_rank_from_path(p) or 0) % 2 == 1]
    (out / "train_paths.txt").write_text("\n".join(str(p) for p in train) + "\n", encoding="utf-8")
    (out / "test_graphs.txt").write_text("\n".join(str(p) for p in test) + "\n", encoding="utf-8")
    (out / "allgraphs.txt").write_text("\n".join(str(p) for p in graphs) + "\n", encoding="utf-8")


def read_path_list(path: str | Path) -> list[Path]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [Path(line.strip()) for line in handle if line.strip()]


def _ensure_id2idx(layer: dict) -> None:
    layer["id2idx"] = {node["id"]: i for i, node in enumerate(layer.get("nodes", []))}


def _normalize_nodes_links(data: dict) -> tuple[dict, list[dict], str]:
    nodes = data.get("nodes", [])
    links = data.get("links", [])
    snaps = sorted({int(node["layer"]) for node in nodes})
    layers: list[dict] = []
    for snap in snaps:
        nodes_here = [copy.deepcopy(node) for node in nodes if int(node["layer"]) == snap]
        normalized_nodes = []
        for node in nodes_here:
            props = dict(node.get("weights", {}))
            for key in ("pos_ckpch", "mass_total", "is_central", "in_radius", "has_host", "has_time_edge"):
                if key in node:
                    props[key] = node[key]
            normalized_nodes.append({"id": node["id"], "props": props})
        layer = {
            "snap": snap,
            "scale_factor": snap_to_scale(snap),
            "redshift": scale_to_redshift(snap_to_scale(snap)),
            "time": snap_to_time(snap),
            "nodes": normalized_nodes,
            "host_edges": [],
            "time_edges": [],
        }
        _ensure_id2idx(layer)
        layers.append(layer)

    by_snap = {layer["snap"]: layer for layer in layers}
    for edge in links:
        kind = str(edge.get("kind", "")).lower()
        source = edge.get("source")
        target = edge.get("target")
        if source is None or target is None:
            continue
        layer_from = int(edge.get("layer_from"))
        layer_to = int(edge.get("layer_to"))
        if kind in HOST_EDGE_KINDS and layer_from == layer_to and layer_to in by_snap:
            by_snap[layer_to]["host_edges"].append((source, target))
        elif kind in TEMPORAL_EDGE_KINDS:
            later = max(layer_from, layer_to)
            if later not in by_snap or layer_from == layer_to:
                continue
            if layer_from < layer_to:
                by_snap[later]["time_edges"].append((source, target))
            else:
                by_snap[later]["time_edges"].append((target, source))
    return dict(data.get("meta", {})), layers, "nodes_links"


class LayeredGraph:
    """Normalized view of one layered graph JSON."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        with self.path.open("r", encoding="utf-8") as handle:
            self.raw = json.load(handle)
        if isinstance(self.raw, dict) and isinstance(self.raw.get("layers"), list):
            self.meta = dict(self.raw.get("meta", {}))
            self.layers = copy.deepcopy(self.raw["layers"])
            self.schema = "layers"
            for layer in self.layers:
                _ensure_id2idx(layer)
        elif isinstance(self.raw, dict) and isinstance(self.raw.get("nodes"), list):
            self.meta, self.layers, self.schema = _normalize_nodes_links(self.raw)
        else:
            raise ValueError(f"Unsupported graph schema: {self.path}")
        self.layers.sort(key=lambda layer: int(layer["snap"]))
        for layer in self.layers:
            if layer.get("time") is None:
                layer["time"] = snap_to_time(layer.get("snap"))
            if layer.get("redshift") is None:
                layer["redshift"] = scale_to_redshift(snap_to_scale(layer.get("snap")))
            _ensure_id2idx(layer)


def load_graphs(paths: Iterable[str | Path]) -> list[LayeredGraph]:
    return [LayeredGraph(path) for path in paths]
