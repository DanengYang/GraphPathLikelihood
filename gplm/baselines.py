"""Deterministic baseline painters."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .diffstar import DiffStarConfig, generate_diffstar_baseline, load_config
from .fields import extract_field
from .graph import LayeredGraph, read_path_list
from .io import export_predictions, output_path
from .transport import build_transport_index, transport_numpy


def generate_transport_baseline(graph: LayeredGraph, fields: list[str]) -> dict[str, list[np.ndarray]]:
    result = {field: [np.nan_to_num(extract_field(graph.layers[0], field), nan=0.0).astype(np.float32)] for field in fields}
    for idx in range(1, len(graph.layers)):
        curr = graph.layers[idx]
        tindex = build_transport_index(graph.layers[idx - 1], curr)
        for field in fields:
            truth = np.nan_to_num(extract_field(curr, field), nan=0.0)
            pred = transport_numpy(result[field][-1], tindex)
            if np.any(tindex.new_mask):
                pred[tindex.new_mask] = truth[tindex.new_mask]
            result[field].append(np.clip(pred, 0.0, None).astype(np.float32))
    return result


def paint_baselines(
    target_list: str | Path,
    fields: list[str],
    transport_dir: str | Path,
    diffstar_dir: str | Path | None = None,
    diffstar_json: str | Path | None = None,
) -> None:
    diffstar = load_config(diffstar_json) if diffstar_json else None
    for graph_path in read_path_list(target_list):
        graph = LayeredGraph(graph_path)
        transport = generate_transport_baseline(graph, fields)
        out = output_path(transport_dir, graph_path, "_transport.json")
        export_predictions(graph, transport, out)
        print(f"[baseline] wrote {out}", flush=True)
        if diffstar is not None and diffstar_dir is not None:
            ds = generate_diffstar_baseline(graph, fields, diffstar)
            out_ds = output_path(diffstar_dir, graph_path, "_diffstar.json")
            export_predictions(graph, ds, out_ds)
            print(f"[baseline] wrote {out_ds}", flush=True)
