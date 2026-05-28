#!/usr/bin/env python3
"""Plot residual trajectories with a Brownian-growth envelope."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
MPL_CACHE = REPO_ROOT / "outputs" / ".matplotlib"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib.pyplot as plt
import numpy as np

from gplm.cosmology import scale_to_redshift, snap_to_scale
from gplm.fields import extract_field
from gplm.graph import LayeredGraph, graph_name, read_path_list

FIELDS = ("M_star", "M_gas")


def compute_entry_nodes(graph: LayeredGraph) -> dict[int, list[str]]:
    by_snap: dict[int, list[str]] = {}
    for li, layer in enumerate(graph.layers):
        snap = int(layer["snap"])
        ids = layer["id2idx"]
        if li == 0:
            by_snap[snap] = [str(nid) for nid in ids.keys()]
            continue
        prev_ids = graph.layers[li - 1]["id2idx"]
        seeded = []
        for nid in ids:
            has_prev = any(src in prev_ids and tgt == nid for src, tgt in layer.get("time_edges", []) or [])
            if not has_prev:
                seeded.append(str(nid))
        by_snap[snap] = seeded
    return by_snap


def build_descendant_maps(graph: LayeredGraph) -> dict[int, dict[str, str]]:
    maps: dict[int, dict[str, str]] = {}
    for li, layer in enumerate(graph.layers[1:], start=1):
        prev = graph.layers[li - 1]
        prev_ids = prev["id2idx"]
        curr_ids = layer["id2idx"]
        forward: dict[str, str] = {}
        for src, tgt in layer.get("time_edges", []) or []:
            if src in prev_ids and tgt in curr_ids:
                forward[str(src)] = str(tgt)
        maps[int(prev["snap"])] = forward
    return maps


def aligned_layer_maps(graph: LayeredGraph, other: LayeredGraph) -> dict[int, dict[str, int]]:
    other_by_snap = {int(layer["snap"]): layer for layer in other.layers}
    maps: dict[int, dict[str, int]] = {}
    for layer in graph.layers:
        snap = int(layer["snap"])
        other_layer = other_by_snap.get(snap)
        if other_layer is None:
            continue
        common = sorted(set(layer["id2idx"]).intersection(other_layer["id2idx"]))
        maps[snap] = {str(nid): int(other_layer["id2idx"][nid]) for nid in common}
    return maps


def residual(sampled: float, mean: float) -> float | None:
    if not (np.isfinite(sampled) and np.isfinite(mean) and sampled > 0.0 and mean > 0.0):
        return None
    return float(np.log10(sampled / mean))


def cohort_label(snap: int) -> str:
    z = scale_to_redshift(snap_to_scale(snap))
    return f"z={z:.0f}" if z is not None else f"snap {snap}"


def collect_trajectories(
    truth_list: Path,
    mean_dir: Path,
    sampled_dir: Path,
    suffix: str,
    cohort_snaps: list[int],
) -> tuple[list[int], np.ndarray, dict[str, dict[int, list[tuple[np.ndarray, np.ndarray]]]], dict[str, dict[int, float]]]:
    truth_paths = read_path_list(truth_list)
    timeline_snaps: list[int] | None = None
    elapsed: np.ndarray | None = None
    trajectories = {field: {cohort: [] for cohort in cohort_snaps} for field in FIELDS}
    first_step_scales = {field: {cohort: np.nan for cohort in cohort_snaps} for field in FIELDS}
    first_step_vals = {field: {cohort: [] for cohort in cohort_snaps} for field in FIELDS}

    for gi, truth_path in enumerate(truth_paths, start=1):
        mean_path = mean_dir / f"{graph_name(truth_path)}{suffix}"
        sampled_path = sampled_dir / f"{graph_name(truth_path)}{suffix}"
        if not mean_path.exists() or not sampled_path.exists():
            continue
        tg = LayeredGraph(truth_path)
        mg = LayeredGraph(mean_path)
        sg = LayeredGraph(sampled_path)
        entry_nodes = compute_entry_nodes(tg)
        desc = build_descendant_maps(tg)
        mmaps = aligned_layer_maps(tg, mg)
        smaps = aligned_layer_maps(tg, sg)
        mean_by_snap = {int(layer["snap"]): layer for layer in mg.layers}
        samp_by_snap = {int(layer["snap"]): layer for layer in sg.layers}
        if timeline_snaps is None:
            timeline_snaps = [int(layer["snap"]) for layer in tg.layers]
            times = np.array([float(layer["time"]) for layer in tg.layers], dtype=float)
            elapsed = times - times[0]
        snap_to_pos = {snap: i for i, snap in enumerate(timeline_snaps)}

        for cohort_snap in cohort_snaps:
            starts = entry_nodes.get(cohort_snap, [])
            if not starts:
                continue
            active_tracks = {f"track{i}": str(node_id) for i, node_id in enumerate(starts)}
            histories: dict[str, list[tuple[int, dict[str, float]]]] = {tid: [] for tid in active_tracks}
            for i in range(snap_to_pos[cohort_snap], len(timeline_snaps)):
                curr_snap = timeline_snaps[i]
                next_snap = timeline_snaps[i + 1] if i + 1 < len(timeline_snaps) else None
                next_candidates: list[tuple[str, str]] = []
                for track_id, curr_id in active_tracks.items():
                    mean_idx = mmaps.get(curr_snap, {}).get(curr_id)
                    samp_idx = smaps.get(curr_snap, {}).get(curr_id)
                    if mean_idx is None or samp_idx is None:
                        continue
                    res_map: dict[str, float] = {}
                    for field in FIELDS:
                        mean_vals = np.asarray(extract_field(mean_by_snap[curr_snap], field), dtype=float)
                        samp_vals = np.asarray(extract_field(samp_by_snap[curr_snap], field), dtype=float)
                        val = residual(samp_vals[samp_idx], mean_vals[mean_idx])
                        if val is not None:
                            res_map[field] = val
                    if res_map:
                        histories[track_id].append((curr_snap, res_map))
                    if next_snap is None:
                        continue
                    next_id = desc.get(curr_snap, {}).get(curr_id)
                    if next_id is None:
                        continue
                    if next_id not in mmaps.get(next_snap, {}) or next_id not in smaps.get(next_snap, {}):
                        continue
                    next_candidates.append((track_id, str(next_id)))
                if next_snap is None:
                    active_tracks = {}
                    continue
                counts: dict[str, int] = {}
                for _, nid in next_candidates:
                    counts[nid] = counts.get(nid, 0) + 1
                active_tracks = {track_id: nid for track_id, nid in next_candidates if counts[nid] == 1}

            for track_id, history in histories.items():
                if len(history) < 2:
                    continue
                if int(history[-1][0]) != int(timeline_snaps[-1]):
                    continue
                snap_arr = np.asarray([snap for snap, _ in history], dtype=int)
                t0 = float(elapsed[snap_to_pos[cohort_snap]])
                first_idx = snap_to_pos[int(snap_arr[1])]
                dt1 = float(elapsed[first_idx] - t0)
                if dt1 <= 0.0:
                    continue
                dt = elapsed[[snap_to_pos[int(s)] for s in snap_arr]] - t0
                for field in FIELDS:
                    vals = []
                    ok = True
                    for _, res_map in history:
                        if field not in res_map:
                            ok = False
                            break
                        vals.append(res_map[field])
                    if not ok:
                        continue
                    r = np.asarray(vals, dtype=float)
                    trajectories[field][cohort_snap].append((np.asarray(dt, dtype=float), r))
                    if r.size > 1 and np.isfinite(r[1]):
                        first_step_vals[field][cohort_snap].append(float(abs(r[1])))
        print(f"[traj-fan] processed {gi}/{len(truth_paths)}: {truth_path.parent.name}")

    if timeline_snaps is None or elapsed is None:
        raise SystemExit("No aligned graph triplets found.")
    for field in FIELDS:
        for cohort_snap in cohort_snaps:
            vals = np.asarray(first_step_vals[field][cohort_snap], dtype=float)
            if vals.size:
                first_step_scales[field][cohort_snap] = float(np.sqrt(np.mean(vals**2)))
    return timeline_snaps, elapsed, trajectories, first_step_scales


def write_csv(
    path: Path,
    trajectories: dict[str, dict[int, list[tuple[np.ndarray, np.ndarray]]]],
    first_step_scales: dict[str, dict[int, float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["field", "cohort_snap", "n_tracks", "first_step_rms"])
        for field in FIELDS:
            for cohort_snap, tracks in trajectories[field].items():
                writer.writerow([
                    field,
                    cohort_snap,
                    len(tracks),
                    "" if not np.isfinite(first_step_scales[field][cohort_snap]) else f"{first_step_scales[field][cohort_snap]:.6f}",
                ])


def plot(
    out: Path,
    timeline_snaps: list[int],
    elapsed: np.ndarray,
    trajectories: dict[str, dict[int, list[tuple[np.ndarray, np.ndarray]]]],
    first_step_scales: dict[str, dict[int, float]],
    cohort_snaps: list[int],
    alpha: float,
    max_time: float | None,
) -> None:
    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 16,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.2), sharey="row")
    colors = {"M_star": "#c62828", "M_gas": "#1565c0"}
    titles = {"M_star": r"$M_\star$", "M_gas": r"$M_{\rm gas}$"}

    ymax = 0.0
    for field in FIELDS:
        for cohort_snap in cohort_snaps:
            for dt, r in trajectories[field][cohort_snap]:
                mask = np.isfinite(dt) & np.isfinite(r)
                if np.any(mask):
                    ymax = max(ymax, float(np.nanpercentile(np.abs(r[mask]), 99.0)))
    ymax = max(0.45, min(1.6, 1.15 * ymax))

    for row, field in enumerate(FIELDS):
        color = colors[field]
        for col, cohort_snap in enumerate(cohort_snaps):
            ax = axes[row, col]
            cohort_tracks = trajectories[field][cohort_snap]
            pos0 = timeline_snaps.index(int(cohort_snap))
            layer_dt = np.asarray(elapsed[pos0:] - elapsed[pos0], dtype=float)
            panel_max = float(layer_dt[-1]) if layer_dt.size else 0.0
            x_max = float(max_time) if max_time is not None else panel_max
            if x_max <= 0.0:
                x_max = 1.0
            scale = first_step_scales[field][cohort_snap]
            if np.isfinite(scale) and scale > 0.0:
                dt1 = None
                for dt, r in cohort_tracks:
                    mask = np.isfinite(dt) & np.isfinite(r) & (dt > 0.0)
                    if np.any(mask):
                        dt1 = float(np.nanmin(dt[mask]))
                        break
                if dt1 is not None and dt1 > 0.0:
                    tref = np.linspace(0.0, x_max, 300)
                    band = scale * np.sqrt(np.clip(tref / dt1, a_min=0.0, a_max=None))
                    ax.fill_between(tref, -band, band, color="0.87", alpha=0.8, linewidth=0, zorder=1)
            for dt, r in cohort_tracks:
                mask = np.isfinite(dt) & np.isfinite(r) & (dt <= x_max)
                if np.any(mask):
                    ax.plot(dt[mask], r[mask], color=color, alpha=alpha, lw=0.65, zorder=2)
            if layer_dt.size:
                qdt = []
                q16 = []
                q50 = []
                q84 = []
                for t in layer_dt:
                    if t > x_max + 1.0e-9:
                        continue
                    vals = []
                    for dt, r in cohort_tracks:
                        for tt, vv in zip(dt, r):
                            if np.isfinite(tt) and np.isfinite(vv) and abs(float(tt) - t) < 1.0e-9:
                                vals.append(float(vv))
                    if vals:
                        arr = np.asarray(vals, dtype=float)
                        p16, p50, p84 = np.percentile(arr, [16.0, 50.0, 84.0])
                        qdt.append(t)
                        q16.append(float(p16))
                        q50.append(float(p50))
                        q84.append(float(p84))
                if qdt:
                    xq = np.asarray(qdt, dtype=float)
                    ax.fill_between(
                        xq,
                        np.asarray(q16, dtype=float),
                        np.asarray(q84, dtype=float),
                        color=color,
                        alpha=0.28,
                        linewidth=0,
                        zorder=3,
                    )
                    ax.plot(xq, np.asarray(q50, dtype=float), color=color, lw=2.0, zorder=4)
            ax.axhline(0.0, color="black", lw=1.0, ls="--")
            if row == 0:
                ax.set_title(cohort_label(cohort_snap))
            if row == 1:
                ax.set_xlabel("Elapsed Time [Gyr]")
            if col == 0:
                ax.set_ylabel(r"$\log_{10}(M_{{\rm sampled},k}/M_{{\rm mean},k})$")
            ax.text(
                0.04,
                0.92,
                titles[field],
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=12,
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "0.75", "alpha": 0.9},
            )
            ax.set_xlim(0.0, x_max)
            ax.set_ylim(-ymax, ymax)
            ax.grid(alpha=0.18)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--truth-list", default=str(REPO_ROOT / "test_graphs.txt"))
    ap.add_argument("--mean-dir", default=str(REPO_ROOT / "outputs" / "painted_gplm"))
    ap.add_argument("--sampled-dir", default=str(REPO_ROOT / "outputs_diffusion" / "painted_gplm"))
    ap.add_argument("--suffix", default="_gplm.json")
    ap.add_argument("--cohort-snaps", default="21,25,33")
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--max-time", type=float, default=None)
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs" / "residual_trajectory_fan.png"))
    ap.add_argument("--out-csv", default=str(REPO_ROOT / "outputs" / "residual_trajectory_fan.csv"))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cohort_snaps = [int(x.strip()) for x in args.cohort_snaps.split(",") if x.strip()]
    if len(cohort_snaps) != 3:
        raise SystemExit("Please provide exactly 3 cohort snapshots.")
    timeline_snaps, elapsed, trajectories, first_step_scales = collect_trajectories(
        Path(args.truth_list),
        Path(args.mean_dir),
        Path(args.sampled_dir),
        args.suffix,
        cohort_snaps,
    )
    write_csv(Path(args.out_csv), trajectories, first_step_scales)
    plot(Path(args.out), timeline_snaps, elapsed, trajectories, first_step_scales, cohort_snaps, args.alpha, args.max_time)
    print(f"[traj-fan] wrote {args.out}")
    print(f"[traj-fan] wrote {args.out_csv}")


if __name__ == "__main__":
    main()
