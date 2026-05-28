"""Autoregressive GPLM inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .constants import DEFAULT_MASS_LOG_EPS
from .diffstar import DiffStarConfig
from .features import build_dynamic_tensors, prepare_step
from .fields import extract_field
from .graph import LayeredGraph, read_path_list
from .io import export_predictions, output_path
from .model import GPLMModel, ModelConfig


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[GPLMModel, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    model = GPLMModel(ModelConfig(**payload["model_config"]))
    model.load_state_dict(payload["model_state"])
    model.to(device)
    model.eval()
    return model, payload


@torch.no_grad()
def apply_model_to_graph(
    graph: LayeredGraph,
    model: GPLMModel,
    fields: list[str],
    diffstar: DiffStarConfig | None,
    device: torch.device,
    mass_log_eps: float = DEFAULT_MASS_LOG_EPS,
    ablate_host_edges: bool = False,
) -> dict[str, list[np.ndarray]]:
    predictions = {field: [np.nan_to_num(extract_field(graph.layers[0], field), nan=0.0).astype(np.float32)] for field in fields}
    for idx in range(1, len(graph.layers)):
        step = prepare_step(graph.layers[idx - 1], graph.layers[idx], fields, mass_log_eps=mass_log_eps, diffstar=diffstar)
        previous = {field: torch.as_tensor(predictions[field][-1], dtype=torch.float32, device=device) for field in fields}
        x, _, _, transported = build_dynamic_tensors(step, previous, mass_log_eps, device)
        temp_e = torch.as_tensor(step.temporal_edges, dtype=torch.long, device=device)
        temp_a = torch.as_tensor(step.temporal_attr, dtype=torch.float32, device=device)
        if ablate_host_edges:
            host_e = torch.zeros((2, 0), dtype=torch.long, device=device)
            host_a = torch.zeros((0, 4), dtype=torch.float32, device=device)
        else:
            host_e = torch.as_tensor(step.host_edges, dtype=torch.long, device=device)
            host_a = torch.as_tensor(step.host_attr, dtype=torch.float32, device=device)
        drift, _ = model(x, temp_e, temp_a, host_e, host_a)
        new_mask = torch.as_tensor(step.transport.new_mask, dtype=torch.bool, device=device)
        for fi, field in enumerate(fields):
            base = transported[field]
            log_pred = torch.log(torch.clamp(base, min=0.0) + mass_log_eps) + drift[:, fi] * step.dt
            pred = torch.clamp(torch.exp(log_pred) - mass_log_eps, min=0.0)
            truth = torch.as_tensor(step.curr_truth[field], dtype=torch.float32, device=device)
            pred = torch.where(new_mask, truth, pred)
            predictions[field].append(pred.detach().cpu().numpy())
    return predictions


def apply_checkpoint(
    checkpoint: str | Path,
    target_list: str | Path,
    out_dir: str | Path,
    device_name: str = "auto",
) -> None:
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else ("cpu" if device_name == "auto" else device_name))
    model, payload = load_checkpoint(checkpoint, device)
    train_cfg = payload["train_config"]
    diffstar = None if payload.get("diffstar") is None else DiffStarConfig.from_dict(payload["diffstar"])
    fields = list(train_cfg["fields"])
    ablate_host_edges = bool(train_cfg.get("ablate_host_edges", False))
    for graph_path in read_path_list(target_list):
        graph = LayeredGraph(graph_path)
        pred = apply_model_to_graph(
            graph,
            model,
            fields,
            diffstar,
            device,
            mass_log_eps=float(train_cfg["mass_log_eps"]),
            ablate_host_edges=ablate_host_edges,
        )
        out = output_path(out_dir, graph_path, "_gplm.json")
        export_predictions(graph, pred, out)
        print(f"[apply] wrote {out}", flush=True)
