"""Autoregressive GPLM inference with stochastic diffusion sampling."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from .constants import DEFAULT_MASS_LOG_EPS
from .diffstar import DiffStarConfig
from .features import build_dynamic_tensors, prepare_step
from .fields import extract_field
from .graph import LayeredGraph, read_path_list
from .io import export_predictions, output_path
from .inference import load_checkpoint
from .model import GPLMModel


def _sample_step(
    drift: torch.Tensor,
    diffusion: torch.Tensor,
    dt: float,
    sigma_floor: float,
    full_covariance: bool,
    generator: torch.Generator,
) -> torch.Tensor:
    if full_covariance:
        chol = diffusion.clone() * math.sqrt(max(float(dt), 1.0e-8))
        diag = torch.diagonal(chol, dim1=-2, dim2=-1)
        sign = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
        diag = torch.where(diag.abs() < float(sigma_floor), sign * float(sigma_floor), diag)
        chol.diagonal(dim1=-2, dim2=-1).copy_(diag)
        noise = torch.randn((drift.size(0), drift.size(1), 1), device=drift.device, generator=generator)
        return drift * float(dt) + torch.matmul(chol, noise).squeeze(-1)
    sigma2 = torch.exp(torch.clamp(diffusion, min=-6.0, max=6.0)) * float(dt)
    sigma2 = torch.clamp(sigma2, min=float(sigma_floor) ** 2)
    noise = torch.randn(drift.shape, device=drift.device, generator=generator)
    return drift * float(dt) + torch.sqrt(sigma2) * noise


@torch.no_grad()
def apply_model_to_graph_stochastic(
    graph: LayeredGraph,
    model: GPLMModel,
    fields: list[str],
    diffstar: DiffStarConfig | None,
    device: torch.device,
    *,
    mass_log_eps: float = DEFAULT_MASS_LOG_EPS,
    sigma_floor: float = 1.0e-3,
    full_covariance: bool = True,
    ablate_host_edges: bool = False,
    seed: int = 1234,
) -> dict[str, list[np.ndarray]]:
    predictions = {
        field: [np.nan_to_num(extract_field(graph.layers[0], field), nan=0.0).astype(np.float32)]
        for field in fields
    }
    torch_device_name = device.type if device.type != "cpu" else "cpu"
    generator = torch.Generator(device=torch_device_name)
    generator.manual_seed(int(seed))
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
        drift, diffusion = model(x, temp_e, temp_a, host_e, host_a)
        delta = _sample_step(drift, diffusion, step.dt, sigma_floor, full_covariance, generator)
        new_mask = torch.as_tensor(step.transport.new_mask, dtype=torch.bool, device=device)
        for fi, field in enumerate(fields):
            base = transported[field]
            log_pred = torch.log(torch.clamp(base, min=0.0) + mass_log_eps) + delta[:, fi]
            pred = torch.clamp(torch.exp(log_pred) - mass_log_eps, min=0.0)
            truth = torch.as_tensor(step.curr_truth[field], dtype=torch.float32, device=device)
            pred = torch.where(new_mask, truth, pred)
            predictions[field].append(pred.detach().cpu().numpy())
    return predictions


def apply_checkpoint_stochastic(
    checkpoint: str | Path,
    target_list: str | Path,
    out_dir: str | Path,
    device_name: str = "auto",
    seed: int = 1234,
) -> None:
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else ("cpu" if device_name == "auto" else device_name))
    model, payload = load_checkpoint(checkpoint, device)
    train_cfg = payload["train_config"]
    diffstar = None if payload.get("diffstar") is None else DiffStarConfig.from_dict(payload["diffstar"])
    fields = list(train_cfg["fields"])
    ablate_host_edges = bool(train_cfg.get("ablate_host_edges", False))
    sigma_floor = float(train_cfg.get("sigma_floor", 1.0e-3))
    full_covariance = bool(payload["model_config"].get("full_covariance", True))
    for graph_idx, graph_path in enumerate(read_path_list(target_list)):
        graph = LayeredGraph(graph_path)
        pred = apply_model_to_graph_stochastic(
            graph,
            model,
            fields,
            diffstar,
            device,
            mass_log_eps=float(train_cfg["mass_log_eps"]),
            sigma_floor=sigma_floor,
            full_covariance=full_covariance,
            ablate_host_edges=ablate_host_edges,
            seed=int(seed) + graph_idx * 1000,
        )
        out = output_path(out_dir, graph_path, "_gplm.json")
        export_predictions(graph, pred, out)
        print(f"[apply-stochastic] wrote {out}", flush=True)
