"""Autoregressive window training for the clean GPLM."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import random
import copy

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .constants import DEFAULT_FIELDS, DEFAULT_MASS_LOG_EPS
from .diffstar import DiffStarConfig, load_config
from .features import StepStatic, build_dynamic_tensors, prepare_step
from .fields import extract_field
from .graph import LayeredGraph, read_path_list
from .loss import mstar_mass_weights, om_loss
from .model import GPLMModel, ModelConfig


@dataclass
class TrainConfig:
    fields: list[str] = field(default_factory=lambda: list(DEFAULT_FIELDS))
    mass_log_eps: float = DEFAULT_MASS_LOG_EPS
    window_layers: int = 6
    window_stride: int = 1
    batch_size: int = 4
    epochs: int = 100
    lr: float = 1.0e-4
    weight_decay: float = 1.0e-4
    device: str = "auto"
    seed: int = 1234
    sigma_floor: float = 1.0e-3
    full_covariance: bool = True
    hidden_dim: int = 192
    message_layers: int = 5
    mlp_hidden: int = 192
    mlp_layers: int = 2
    dropout: float = 0.05
    mstar_lowmass_boost: float = 0.0
    mstar_highmass_weight: float = 1.0
    mstar_transition_code: float = 1.0e-2
    mstar_width_dex: float = 0.5
    lr_decay_epoch_1: int = 400
    lr_decay_epoch_2: int = 750
    lr_decay_gamma: float = 0.5
    ablate_host_edges: bool = False


@dataclass
class WindowSample:
    graph_index: int
    start: int
    stop: int


class WindowDataset(Dataset):
    def __init__(self, paths: list[str | Path], config: TrainConfig, diffstar: DiffStarConfig | None):
        self.graphs = [LayeredGraph(path) for path in paths]
        self.config = config
        self.diffstar = diffstar
        self.steps: list[list[StepStatic]] = []
        self.samples: list[WindowSample] = []
        for gi, graph in enumerate(self.graphs):
            graph_steps = [
                prepare_step(
                    graph.layers[i - 1],
                    graph.layers[i],
                    config.fields,
                    mass_log_eps=config.mass_log_eps,
                    diffstar=diffstar,
                )
                for i in range(1, len(graph.layers))
            ]
            self.steps.append(graph_steps)
            n_layers = len(graph.layers)
            eff = min(config.window_layers, n_layers)
            max_start = n_layers - eff
            for start in range(0, max_start + 1, config.window_stride):
                self.samples.append(WindowSample(gi, start, start + eff))
            if self.samples and self.samples[-1].graph_index == gi and self.samples[-1].start != max_start:
                self.samples.append(WindowSample(gi, max_start, max_start + eff))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> WindowSample:
        return self.samples[index]


def collate_windows(items: list[WindowSample]) -> list[WindowSample]:
    return items


def _offset_edges(edges: np.ndarray, offset: int, device: torch.device) -> torch.Tensor:
    if edges.size == 0:
        return torch.zeros((2, 0), dtype=torch.long, device=device)
    return torch.as_tensor(edges, dtype=torch.long, device=device) + offset


def _offset_attr(attr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(attr, dtype=torch.float32, device=device)


class Trainer:
    def __init__(self, train_paths: list[str | Path], config: TrainConfig, diffstar: DiffStarConfig | None):
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        self.config = config
        device_name = "cuda" if config.device == "auto" and torch.cuda.is_available() else ("cpu" if config.device == "auto" else config.device)
        self.device = torch.device(device_name)
        self.diffstar = diffstar
        self.dataset = WindowDataset(train_paths, config, diffstar)
        if len(self.dataset) == 0:
            raise ValueError("No training windows were created.")
        first = self.dataset.steps[0][0]
        init_layer = self.dataset.graphs[0].layers[0]
        prev_state = {field: torch.as_tensor(np.nan_to_num(extract_field(init_layer, field), nan=0.0), dtype=torch.float32) for field in config.fields}
        x, _, _, _ = build_dynamic_tensors(first, prev_state, config.mass_log_eps, torch.device("cpu"))
        model_config = ModelConfig(
            in_dim=x.size(1),
            n_fields=len(config.fields),
            hidden_dim=config.hidden_dim,
            message_layers=config.message_layers,
            mlp_hidden=config.mlp_hidden,
            mlp_layers=config.mlp_layers,
            dropout=config.dropout,
            full_covariance=config.full_covariance,
        )
        self.model = GPLMModel(model_config).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    def fit(self) -> dict:
        loader = DataLoader(self.dataset, batch_size=self.config.batch_size, shuffle=True, collate_fn=collate_windows)
        milestones = [epoch for epoch in (self.config.lr_decay_epoch_1, self.config.lr_decay_epoch_2) if 0 < int(epoch) < self.config.epochs]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, milestones=milestones, gamma=self.config.lr_decay_gamma)
        history = []
        best_loss = None
        best_epoch = 0
        best_state = None
        for epoch in range(1, self.config.epochs + 1):
            total = 0.0
            count = 0
            self.model.train()
            for windows in loader:
                loss = self._window_batch_loss(windows)
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                total += float(loss.detach().cpu())
                count += 1
            mean = total / max(count, 1)
            current_lr = float(self.optimizer.param_groups[0]["lr"])
            history.append({"epoch": epoch, "loss": mean, "lr": current_lr})
            if best_loss is None or mean < best_loss:
                best_loss = mean
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
            print(f"[train] epoch={epoch:04d} loss={mean:.6f} lr={current_lr:.3e}", flush=True)
            scheduler.step()
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return {"final_loss": history[-1]["loss"], "best_loss": best_loss, "best_epoch": best_epoch, "history": history}

    def _initial_state(self, graph: LayeredGraph, layer_index: int) -> dict[str, torch.Tensor]:
        layer = graph.layers[layer_index]
        return {
            field: torch.as_tensor(np.nan_to_num(extract_field(layer, field), nan=0.0), dtype=torch.float32, device=self.device)
            for field in self.config.fields
        }

    def _window_batch_loss(self, windows: list[WindowSample]) -> torch.Tensor:
        states: list[dict] = []
        for sample in windows:
            graph = self.dataset.graphs[sample.graph_index]
            states.append({"sample": sample, "state": self._initial_state(graph, sample.start)})
        max_steps = max(sample.stop - sample.start - 1 for sample in windows)
        losses: list[torch.Tensor] = []
        for offset in range(max_steps):
            xs: list[torch.Tensor] = []
            ys: list[torch.Tensor] = []
            masks: list[torch.Tensor] = []
            dts: list[torch.Tensor] = []
            truth_mstars: list[torch.Tensor] = []
            temporal_edges: list[torch.Tensor] = []
            temporal_attrs: list[torch.Tensor] = []
            host_edges: list[torch.Tensor] = []
            host_attrs: list[torch.Tensor] = []
            active: list[tuple[int, StepStatic, dict[str, torch.Tensor]]] = []
            node_offset = 0
            for si, state in enumerate(states):
                sample: WindowSample = state["sample"]
                curr_layer_idx = sample.start + offset + 1
                if curr_layer_idx >= sample.stop:
                    continue
                step = self.dataset.steps[sample.graph_index][curr_layer_idx - 1]
                x, y, mask, transported = build_dynamic_tensors(step, state["state"], self.config.mass_log_eps, self.device)
                xs.append(x)
                ys.append(y)
                masks.append(mask)
                dts.append(torch.full((x.size(0),), step.dt, dtype=torch.float32, device=self.device))
                truth_mstars.append(torch.as_tensor(step.curr_truth.get("M_star", np.zeros(x.size(0))), dtype=torch.float32, device=self.device))
                temporal_edges.append(_offset_edges(step.temporal_edges, node_offset, self.device))
                temporal_attrs.append(_offset_attr(step.temporal_attr, self.device))
                if self.config.ablate_host_edges:
                    host_edges.append(torch.zeros((2, 0), dtype=torch.long, device=self.device))
                    host_attrs.append(torch.zeros((0, 4), dtype=torch.float32, device=self.device))
                else:
                    host_edges.append(_offset_edges(step.host_edges, node_offset, self.device))
                    host_attrs.append(_offset_attr(step.host_attr, self.device))
                active.append((si, step, transported))
                node_offset += x.size(0)
            if not xs:
                continue
            x_all = torch.cat(xs, dim=0)
            y_all = torch.cat(ys, dim=0)
            mask_all = torch.cat(masks, dim=0)
            dt_all = torch.cat(dts, dim=0)
            temp_e = torch.cat(temporal_edges, dim=1) if temporal_edges else torch.zeros((2, 0), dtype=torch.long, device=self.device)
            temp_a = torch.cat(temporal_attrs, dim=0) if temporal_attrs else torch.zeros((0, 1), dtype=torch.float32, device=self.device)
            host_e = torch.cat(host_edges, dim=1) if host_edges else torch.zeros((2, 0), dtype=torch.long, device=self.device)
            host_a = torch.cat(host_attrs, dim=0) if host_attrs else torch.zeros((0, 4), dtype=torch.float32, device=self.device)
            drift, diffusion = self.model(x_all, temp_e, temp_a, host_e, host_a)
            field_weights = torch.ones_like(mask_all)
            if "M_star" in self.config.fields:
                star_idx = self.config.fields.index("M_star")
                truth_mstar = torch.cat(truth_mstars, dim=0)
                field_weights[:, star_idx] = mstar_mass_weights(
                    truth_mstar,
                    base=self.config.mstar_highmass_weight,
                    boost=self.config.mstar_lowmass_boost,
                    transition_code=self.config.mstar_transition_code,
                    width_dex=self.config.mstar_width_dex,
                )
            losses.append(
                om_loss(
                    drift,
                    diffusion,
                    y_all,
                    mask_all,
                    dt_all,
                    self.config.full_covariance,
                    field_weights=field_weights,
                    sigma_floor=self.config.sigma_floor,
                )
            )
            ptr = 0
            for si, step, transported in active:
                n = step.transport.n_curr
                drift_i = drift[ptr : ptr + n]
                updated: dict[str, torch.Tensor] = {}
                for fi, field in enumerate(self.config.fields):
                    base = transported[field]
                    log_pred = torch.log(torch.clamp(base, min=0.0) + self.config.mass_log_eps) + drift_i[:, fi] * step.dt
                    pred = torch.clamp(torch.exp(log_pred) - self.config.mass_log_eps, min=0.0)
                    new_mask = torch.as_tensor(step.transport.new_mask, dtype=torch.bool, device=self.device)
                    truth = torch.as_tensor(step.curr_truth[field], dtype=torch.float32, device=self.device)
                    updated[field] = torch.where(new_mask, truth, pred)
                states[si]["state"] = updated
                ptr += n
        if not losses:
            return torch.zeros((), device=self.device, requires_grad=True)
        return torch.stack(losses).mean()

    def save(self, path: str | Path, metrics: dict) -> None:
        payload = {
            "model_state": self.model.state_dict(),
            "model_config": self.model.config.to_dict(),
            "train_config": asdict(self.config),
            "diffstar": None if self.diffstar is None else self.diffstar.to_dict(),
            "metrics": metrics,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)


def train_from_files(train_list: str | Path, diffstar_json: str | Path | None, config: TrainConfig, out: str | Path) -> dict:
    diffstar = load_config(diffstar_json) if diffstar_json else None
    trainer = Trainer(read_path_list(train_list), config, diffstar)
    metrics = trainer.fit()
    trainer.save(out, metrics)
    return metrics
