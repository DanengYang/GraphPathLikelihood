#!/usr/bin/env python3
"""Plot stacked parity figures and write RMSE metrics."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
MPL_CACHE = REPO_ROOT / "outputs" / ".matplotlib"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

from gplm.metrics import collect_parity, metric_row


FIELD_TITLE = {
    "M_star": r"M$_{\star}$",
    "M_gas": r"M$_{\rm gas}$",
}

MODEL_TITLE = {
    "transport": "Transport-only",
    "gplm": "GPLM",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth-list", default="test_graphs.txt")
    parser.add_argument("--fields", default="M_star,M_gas")
    parser.add_argument("--out-csv", default="outputs/parity_metrics.csv")
    parser.add_argument("--out-prefix", default="outputs/parity")
    parser.add_argument("--transport-dir", default="outputs/painted_transport")
    parser.add_argument("--gplm-dir", default="outputs/painted_gplm")
    parser.add_argument("--diffstar-dir", default="outputs/painted_diffstar")
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="Model triplet name:pred_dir:suffix. If provided, replaces built-in defaults.",
    )
    parser.add_argument("--min-code", type=float, default=1.0e-5)
    parser.add_argument("--max-code", type=float, default=10**2.1)
    parser.add_argument(
        "--plot-eps",
        type=float,
        default=0.0,
        help="Floor added before log10 in Msun. If <=0, uses min-code*1e10.",
    )
    return parser.parse_args()


def resolve_models(args: argparse.Namespace) -> list[tuple[str, str, str]]:
    if args.model:
        models: list[tuple[str, str, str]] = []
        for raw in args.model:
            parts = raw.split(":", 2)
            if len(parts) != 3:
                raise SystemExit(f"Invalid --model value {raw!r}; expected name:pred_dir:suffix")
            models.append((parts[0], parts[1], parts[2]))
        return models
    return [
        ("transport", args.transport_dir, "_transport.json"),
        ("gplm", args.gplm_dir, "_gplm.json"),
    ]


def _plot_one(
    ax: plt.Axes,
    truth_lin: np.ndarray,
    pred_lin: np.ndarray,
    title: str,
    lo_msun: float,
    hi_msun: float,
    plot_eps: float,
    vmax: float | None,
    title_fontsize: float = 22.0,
    label_fontsize: float = 16.0,
    tick_fontsize: float = 13.0,
) -> tuple[dict, object | None]:
    mask = np.isfinite(truth_lin) & np.isfinite(pred_lin)
    mask &= (truth_lin >= lo_msun) & (truth_lin <= hi_msun) & (pred_lin >= lo_msun) & (pred_lin <= hi_msun)
    if plot_eps > 0.0:
        mask &= (truth_lin > plot_eps) & (pred_lin > plot_eps)
    if not np.any(mask):
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center")
        ax.set_title(title, fontsize=title_fontsize, pad=10.0)
        ax.set_xlabel(r"truth: $\log_{10}(M/(\mathrm{M}_\odot/h))$", fontsize=label_fontsize)
        ax.set_ylabel(r"pred: $\log_{10}(M/(\mathrm{M}_\odot/h))$", fontsize=label_fontsize)
        ax.tick_params(axis="both", labelsize=tick_fontsize)
        return {"N": 0, "RMSE": np.nan}, None

    t = truth_lin[mask]
    p = pred_lin[mask]
    lt = np.log10(t + plot_eps)
    lp = np.log10(p + plot_eps)
    rmse = float(np.sqrt(np.mean((lp - lt) ** 2)))

    bins = 60
    xedges = np.linspace(np.log10(lo_msun), np.log10(hi_msun), bins + 1)
    yedges = np.linspace(np.log10(lo_msun), np.log10(hi_msun), bins + 1)
    hist, xedges, yedges = np.histogram2d(lt, lp, bins=[xedges, yedges])
    image = ax.imshow(
        hist.T,
        origin="lower",
        extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
        aspect="equal",
        cmap="cividis",
        vmin=0,
        vmax=vmax,
    )

    lims = (np.log10(lo_msun), np.log10(hi_msun))
    ax.plot(lims, lims, "--", color="k", lw=1.0)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(r"truth: $\log_{10}(M/(\mathrm{M}_\odot/h))$", fontsize=label_fontsize)
    ax.set_ylabel(r"pred: $\log_{10}(M/(\mathrm{M}_\odot/h))$", fontsize=label_fontsize)
    ax.set_title(title, fontsize=title_fontsize, pad=10.0)
    ax.tick_params(axis="both", labelsize=tick_fontsize)
    return {"N": int(mask.sum()), "RMSE": rmse}, image


def write_metrics(rows: list[dict], out_csv: str | Path) -> None:
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with Path(out_csv).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "field", "n", "rmse_dex", "bias_dex"])
        writer.writeheader()
        writer.writerows(rows)


def plot_field(
    truth_list: str | Path,
    models: list[tuple[str, str, str]],
    field: str,
    out_prefix: str | Path,
    min_code: float,
    max_code: float,
    plot_eps: float,
) -> list[dict]:
    rows: list[dict] = []
    lo_msun = min_code * 1.0e10
    hi_msun = max_code * 1.0e10
    fig = plt.figure(figsize=(11.2, 5.4))
    gs = GridSpec(1, len(models) + 1, figure=fig, width_ratios=[1.0] * len(models) + [0.055], wspace=0.18)
    axes = [fig.add_subplot(gs[0, i]) for i in range(len(models))]
    cax = fig.add_subplot(gs[0, len(models)])
    vmax = 500.0 if field == "M_star" else (200.0 if field == "M_gas" else None)

    images = []
    for idx, ((name, pred_dir, suffix), ax) in enumerate(zip(models, axes)):
        truth, pred = collect_parity(truth_list, pred_dir, suffix, field)
        row = metric_row(name, field, truth, pred, min_code, max_code)
        rows.append(row)
        truth *= 1.0e10
        pred *= 1.0e10
        title = f"{MODEL_TITLE.get(name, name.replace('_', '-').title())} ({FIELD_TITLE.get(field, field)})"
        stats, image = _plot_one(ax, truth, pred, title, lo_msun, hi_msun, plot_eps, vmax)
        if image is not None:
            images.append(image)
        line_break = r"\\" if plt.rcParams.get("text.usetex", False) else "\n"
        rmse_text = "n/a" if not np.isfinite(stats["RMSE"]) else f"{stats['RMSE']:.3f}"
        ax.text(
            0.02,
            0.98,
            f"N={stats['N']}{line_break}RMSE={rmse_text}",
            transform=ax.transAxes,
            fontsize=14.0,
            ha="left",
            va="top",
            multialignment="left",
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none"),
        )
        if idx > 0:
            ax.set_ylabel("")

    colorbar_image = images[-1] if images else None
    if colorbar_image is not None:
        cb = fig.colorbar(colorbar_image, cax=cax)
        cb.set_label("counts", fontsize=14.0)
        cb.ax.tick_params(labelsize=12.0)
    else:
        cax.set_axis_off()

    out = Path(f"{out_prefix}_{field}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[parity] wrote {out}")
    return rows


def main() -> None:
    args = parse_args()
    if args.plot_eps <= 0.0:
        args.plot_eps = args.min_code * 1.0e10
    models = resolve_models(args)
    fields = [field.strip() for field in args.fields.split(",") if field.strip()]
    rows: list[dict] = []
    for field in fields:
        rows.extend(plot_field(args.truth_list, models, field, args.out_prefix, args.min_code, args.max_code, args.plot_eps))
    write_metrics(rows, args.out_csv)


if __name__ == "__main__":
    main()
