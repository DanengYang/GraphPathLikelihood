"""Parity metrics and plots."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .fields import extract_field
from .graph import LayeredGraph, read_path_list, graph_name


def propagated_mask(graph: LayeredGraph, layer_index: int) -> np.ndarray:
    layer = graph.layers[layer_index]
    mask = np.zeros(len(layer["nodes"]), dtype=bool)
    if layer_index == 0:
        return mask
    prev_ids = graph.layers[layer_index - 1]["id2idx"]
    curr_ids = layer["id2idx"]
    for source, target in layer.get("time_edges", []):
        if source in prev_ids and target in curr_ids:
            mask[curr_ids[target]] = True
    return mask


def collect_parity(truth_list: str | Path, pred_dir: str | Path, suffix: str, field: str, exclude_seeded: bool = True) -> tuple[np.ndarray, np.ndarray]:
    truth_vals: list[np.ndarray] = []
    pred_vals: list[np.ndarray] = []
    for truth_path in read_path_list(truth_list):
        pred_path = Path(pred_dir) / f"{graph_name(truth_path)}{suffix}"
        if not pred_path.exists():
            continue
        truth_graph = LayeredGraph(truth_path)
        pred_graph = LayeredGraph(pred_path)
        for li, truth_layer in enumerate(truth_graph.layers):
            if li >= len(pred_graph.layers):
                continue
            mask = propagated_mask(truth_graph, li) if exclude_seeded else np.ones(len(truth_layer["nodes"]), dtype=bool)
            n = min(len(mask), len(pred_graph.layers[li]["nodes"]))
            mask = mask[:n]
            if not np.any(mask):
                continue
            truth_vals.append(extract_field(truth_layer, field)[:n][mask])
            pred_vals.append(extract_field(pred_graph.layers[li], field)[:n][mask])
    if not truth_vals:
        return np.asarray([]), np.asarray([])
    return np.concatenate(truth_vals), np.concatenate(pred_vals)


def metric_row(name: str, field: str, truth: np.ndarray, pred: np.ndarray, min_code: float, max_code: float) -> dict:
    mask = np.isfinite(truth) & np.isfinite(pred) & (truth >= min_code) & (truth <= max_code) & (pred >= min_code) & (pred <= max_code)
    if not np.any(mask):
        return {"model": name, "field": field, "n": 0, "rmse_dex": np.nan, "bias_dex": np.nan}
    residual = np.log10(pred[mask] * 1.0e10) - np.log10(truth[mask] * 1.0e10)
    return {"model": name, "field": field, "n": int(mask.sum()), "rmse_dex": float(np.sqrt(np.mean(residual**2))), "bias_dex": float(np.mean(residual))}


def write_metrics_and_plots(
    truth_list: str | Path,
    models: list[tuple[str, str | Path, str]],
    fields: list[str],
    out_csv: str | Path,
    out_prefix: str | Path,
    min_code: float = 1.0e-5,
    max_code: float = 10**2.1,
) -> None:
    rows: list[dict] = []
    for field in fields:
        fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.8), squeeze=False)
        for ax, (name, pred_dir, suffix) in zip(axes[0], models):
            truth, pred = collect_parity(truth_list, pred_dir, suffix, field)
            row = metric_row(name, field, truth, pred, min_code, max_code)
            rows.append(row)
            mask = np.isfinite(truth) & np.isfinite(pred) & (truth >= min_code) & (truth <= max_code) & (pred >= min_code) & (pred <= max_code)
            if np.any(mask):
                lt = np.log10(truth[mask] * 1.0e10)
                lp = np.log10(pred[mask] * 1.0e10)
                ax.hist2d(lt, lp, bins=60, cmap="cividis")
                lo = np.log10(min_code * 1.0e10)
                hi = np.log10(max_code * 1.0e10)
                ax.plot([lo, hi], [lo, hi], "k--", lw=1)
                ax.set_xlim(lo, hi)
                ax.set_ylim(lo, hi)
            if np.isfinite(row["rmse_dex"]):
                ax.set_title(f"{name}: {field}\nRMSE={row['rmse_dex']:.4f} dex")
            else:
                ax.set_title(f"{name}: {field}\nRMSE=n/a")
            ax.set_xlabel("truth log10(M)")
            ax.set_ylabel("pred log10(M)")
        fig.tight_layout()
        out = Path(f"{out_prefix}_{field}.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with Path(out_csv).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "field", "n", "rmse_dex", "bias_dex"])
        writer.writeheader()
        writer.writerows(rows)
