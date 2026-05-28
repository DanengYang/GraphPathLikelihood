"""Compact DiffStar-like stellar-growth baseline used by GPLM."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.optimize import minimize
import torch

from .constants import MASS_ZERO_EPS
from .fields import extract_field
from .graph import LayeredGraph, read_path_list
from .transport import build_transport_index, transport_numpy

YEAR_PER_GYR = 1.0e9
DEFAULT_FB = 0.156
DEFAULT_H = 0.6774
DEFAULT_MASS_UNIT_TO_MSUN = 1.0e10 / DEFAULT_H
SFR_MIN = 1.0e-14
MASS_FLOOR = 1.0e-12
STAR_LOG_EPS = 0.05
INDX_K = 9.0
GAS_WIDTH_DEX = 0.75
# Windows chosen to preserve interpretability rather than enforce closeness to
# fiducial defaults. In particular:
# - indx_hi stays non-positive so the massive-end branch remains suppressive
# - qlglgdt stays negative so quenching width does not flip into an overly broad,
#   non-Diffstar-like regime
# - lg_drop and lg_rejuv stay negative so quenching/rejuvenation remain sub-unity
# - gas_alpha stays non-negative so gas-rich systems are not forced to suppress SFR
FIT_PARAM_BOUNDS = [
    (10.5, 13.2),    # lgmcrit
    (-11.5, -8.5),   # lgy_at_mcrit
    (0.0, 3.0),      # indx_lo
    (-3.0, 0.0),     # indx_hi
    (0.1, 1.2),      # lg_qt
    (-2.0, -0.01),   # qlglgdt
    (-3.0, -0.05),   # lg_drop
    (-2.5, -0.02),   # lg_rejuv; from_array still enforces lg_rejuv >= lg_drop
    (-3.5, -0.05),   # gas_logpivot
    (0.0, 0.5),      # gas_alpha
]


@dataclass
class DiffStarParams:
    lgmcrit: float = 12.0
    lgy_at_mcrit: float = -10.0
    indx_lo: float = 1.0
    indx_hi: float = -1.0
    lg_qt: float = 1.0
    qlglgdt: float = -0.50725
    lg_drop: float = -1.01773
    lg_rejuv: float = -0.212307
    gas_logpivot: float = -1.0
    gas_alpha: float = 0.0

    def to_array(self) -> np.ndarray:
        return np.asarray(list(asdict(self).values()), dtype=np.float64)

    @classmethod
    def from_array(cls, values: Iterable[float]) -> "DiffStarParams":
        vals = [float(v) for v in values]
        if len(vals) != 10:
            raise ValueError("DiffStarParams expects 10 values.")
        vals[7] = max(vals[7], vals[6])
        return cls(*vals)


@dataclass
class DiffStarConfig:
    mode: str = "transport_diffstar_gas"
    star_field: str = "M_star"
    gas_field: str = "M_gas"
    baryon_fraction: float = DEFAULT_FB
    mass_unit_to_msun: float = DEFAULT_MASS_UNIT_TO_MSUN
    sfr_floor: float = SFR_MIN
    params: DiffStarParams = field(default_factory=DiffStarParams)

    def to_dict(self) -> dict:
        out = asdict(self)
        out["params"] = asdict(self.params)
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "DiffStarConfig":
        params = DiffStarParams(**data.get("params", {}))
        return cls(
            mode=str(data.get("mode", "transport_diffstar_gas")),
            star_field=str(data.get("star_field", "M_star")),
            gas_field=str(data.get("gas_field", "M_gas")),
            baryon_fraction=float(data.get("baryon_fraction", DEFAULT_FB)),
            mass_unit_to_msun=float(data.get("mass_unit_to_msun", DEFAULT_MASS_UNIT_TO_MSUN)),
            sfr_floor=float(data.get("sfr_floor", SFR_MIN)),
            params=params,
        )


def _sigmoid(x: np.ndarray, x0: float, k: float, ymin: float, ymax: float) -> np.ndarray:
    return ymin + (ymax - ymin) / (1.0 + np.exp(-k * (x - x0)))


def _triweight_cdf(y: np.ndarray) -> np.ndarray:
    val = -5.0 * y**7 / 69984.0 + 7.0 * y**5 / 2592.0 - 35.0 * y**3 / 864.0 + 35.0 * y / 96.0 + 0.5
    return np.where(y < -3.0, 0.0, np.where(y > 3.0, 1.0, val))


def _quenching(log_t_gyr: np.ndarray, params: DiffStarParams) -> np.ndarray:
    lg_q_dt = 10.0 ** params.qlglgdt
    h = max(lg_q_dt / 12.0, 1.0e-6)
    y = (log_t_gyr - params.lg_qt) / h
    f1 = params.lg_drop
    f2 = params.lg_drop - params.lg_rejuv
    low = f1 * _triweight_cdf(y + 3.0)
    high = f1 - f2 * _triweight_cdf(y - 3.0)
    return np.power(10.0, np.where(y < 0.0, low, high))


def _triweight_cdf_torch(y: torch.Tensor) -> torch.Tensor:
    val = -5.0 * y**7 / 69984.0 + 7.0 * y**5 / 2592.0 - 35.0 * y**3 / 864.0 + 35.0 * y / 96.0 + 0.5
    return torch.where(y < -3.0, torch.zeros_like(y), torch.where(y > 3.0, torch.ones_like(y), val))


def _quenching_torch(log_t_gyr: torch.Tensor, params: DiffStarParams) -> torch.Tensor:
    lg_q_dt = 10.0 ** params.qlglgdt
    h = max(lg_q_dt / 12.0, 1.0e-6)
    y = (log_t_gyr - params.lg_qt) / h
    f1 = params.lg_drop
    f2 = params.lg_drop - params.lg_rejuv
    low = f1 * _triweight_cdf_torch(y + 3.0)
    high = f1 - f2 * _triweight_cdf_torch(y - 3.0)
    return torch.pow(torch.full_like(y, 10.0), torch.where(y < 0.0, low, high))


def gas_modulation_factor(
    transported_gas: np.ndarray | None,
    halo_mid: np.ndarray,
    params: DiffStarParams,
    baryon_fraction: float = DEFAULT_FB,
) -> np.ndarray:
    if transported_gas is None:
        return np.ones_like(halo_mid, dtype=np.float64)
    gas = np.clip(np.asarray(transported_gas, dtype=np.float64), MASS_FLOOR, None)
    halo_mid = np.clip(np.asarray(halo_mid, dtype=np.float64), MASS_FLOOR, None)
    baryon_mass = np.clip(baryon_fraction * halo_mid, MASS_FLOOR, None)
    log_ratio = np.log10(gas / baryon_mass)
    shape = np.tanh((log_ratio - params.gas_logpivot) / GAS_WIDTH_DEX)
    return np.power(10.0, params.gas_alpha * shape)


def gas_modulation_factor_torch(
    transported_gas: torch.Tensor | None,
    halo_mid: torch.Tensor,
    params: DiffStarParams,
    baryon_fraction: float = DEFAULT_FB,
) -> torch.Tensor:
    if transported_gas is None:
        return torch.ones_like(halo_mid)
    gas = torch.clamp(transported_gas, min=MASS_FLOOR)
    halo_mid = torch.clamp(halo_mid, min=MASS_FLOOR)
    baryon_mass = torch.clamp(halo_mid * float(baryon_fraction), min=MASS_FLOOR)
    log_ratio = torch.log10(gas / baryon_mass)
    shape = torch.tanh((log_ratio - float(params.gas_logpivot)) / GAS_WIDTH_DEX)
    return torch.pow(torch.full_like(shape, 10.0), float(params.gas_alpha) * shape)


def diffstar_sfr(
    halo_mass: np.ndarray,
    time_gyr: np.ndarray | float,
    params: DiffStarParams,
    baryon_fraction: float = DEFAULT_FB,
    mass_unit_to_msun: float = DEFAULT_MASS_UNIT_TO_MSUN,
    sfr_floor: float = SFR_MIN,
) -> np.ndarray:
    halo_mass = np.clip(np.asarray(halo_mass, dtype=np.float64), MASS_FLOOR, None)
    halo_phys = halo_mass * max(float(mass_unit_to_msun), 1.0)
    log_mhalo = np.log10(halo_phys)
    slope = _sigmoid(log_mhalo, params.lgmcrit, INDX_K, params.indx_lo, params.indx_hi)
    eff = params.lgy_at_mcrit + slope * (log_mhalo - params.lgmcrit)
    log_time = np.log10(np.clip(np.asarray(time_gyr, dtype=np.float64), 1.0e-6, None))
    sfr_phys = baryon_fraction * halo_phys * np.power(10.0, eff) * _quenching(log_time, params)
    return np.clip(sfr_phys / max(float(mass_unit_to_msun), 1.0), max(float(sfr_floor), 0.0), None)


def diffstar_sfr_torch(
    halo_mass: torch.Tensor,
    time_gyr: torch.Tensor,
    params: DiffStarParams,
    baryon_fraction: float = DEFAULT_FB,
    mass_unit_to_msun: float = DEFAULT_MASS_UNIT_TO_MSUN,
    sfr_floor: float = SFR_MIN,
) -> torch.Tensor:
    halo_mass = torch.clamp(halo_mass, min=MASS_FLOOR)
    halo_phys = halo_mass * max(float(mass_unit_to_msun), 1.0)
    log_mhalo = torch.log10(halo_phys)
    slope = params.indx_lo + (params.indx_hi - params.indx_lo) / (1.0 + torch.exp(-INDX_K * (log_mhalo - params.lgmcrit)))
    eff = params.lgy_at_mcrit + slope * (log_mhalo - params.lgmcrit)
    log_time = torch.log10(torch.clamp(time_gyr, min=1.0e-6))
    sfr_phys = float(baryon_fraction) * halo_phys * torch.pow(torch.full_like(eff, 10.0), eff) * _quenching_torch(log_time, params)
    return torch.clamp(sfr_phys / max(float(mass_unit_to_msun), 1.0), min=max(float(sfr_floor), 0.0))


def stellar_increment(
    transported_prev_halo: np.ndarray,
    current_halo: np.ndarray,
    t_prev: float,
    t_curr: float,
    config: DiffStarConfig,
    transported_gas: np.ndarray | None = None,
) -> np.ndarray:
    dt = max(float(t_curr) - float(t_prev), 0.0)
    if dt <= 0.0:
        return np.zeros_like(current_halo, dtype=np.float64)
    halo_mid = np.sqrt(np.clip(transported_prev_halo, MASS_FLOOR, None) * np.clip(current_halo, MASS_FLOOR, None))
    t_mid = 0.5 * (float(t_prev) + float(t_curr))
    sfr = diffstar_sfr(
        halo_mid,
        np.full_like(halo_mid, t_mid, dtype=np.float64),
        config.params,
        baryon_fraction=config.baryon_fraction,
        mass_unit_to_msun=config.mass_unit_to_msun,
        sfr_floor=config.sfr_floor,
    )
    return sfr * gas_modulation_factor(transported_gas, halo_mid, config.params, baryon_fraction=config.baryon_fraction) * dt * YEAR_PER_GYR


def stellar_increment_torch(
    transported_prev_halo: torch.Tensor,
    current_halo: torch.Tensor,
    t_prev: float,
    t_curr: float,
    config: DiffStarConfig,
    transported_gas: torch.Tensor | None = None,
) -> torch.Tensor:
    dt = max(float(t_curr) - float(t_prev), 0.0)
    if dt <= 0.0:
        return torch.zeros_like(current_halo)
    halo_mid = torch.sqrt(torch.clamp(transported_prev_halo, min=MASS_FLOOR) * torch.clamp(current_halo, min=MASS_FLOOR))
    t_mid = torch.full_like(halo_mid, 0.5 * (float(t_prev) + float(t_curr)))
    sfr = diffstar_sfr_torch(
        halo_mid,
        t_mid,
        config.params,
        baryon_fraction=config.baryon_fraction,
        mass_unit_to_msun=config.mass_unit_to_msun,
        sfr_floor=config.sfr_floor,
    )
    return sfr * gas_modulation_factor_torch(transported_gas, halo_mid, config.params, baryon_fraction=config.baryon_fraction) * dt * YEAR_PER_GYR


def generate_diffstar_baseline(graph: LayeredGraph, fields: list[str], config: DiffStarConfig) -> dict[str, list[np.ndarray]]:
    result = {field: [] for field in fields}
    first = graph.layers[0]
    for field in fields:
        result[field].append(np.clip(np.nan_to_num(extract_field(first, field), nan=0.0), 0.0, None))
    for idx in range(1, len(graph.layers)):
        prev = graph.layers[idx - 1]
        curr = graph.layers[idx]
        tindex = build_transport_index(prev, curr)
        prev_halo = extract_field(prev, "M_halo")
        curr_halo = np.nan_to_num(extract_field(curr, "M_halo"), nan=0.0)
        transported_gas = None
        if config.gas_field in result:
            transported_gas = transport_numpy(result[config.gas_field][-1], tindex)
        delta_star = stellar_increment(
            transport_numpy(prev_halo, tindex),
            curr_halo,
            prev["time"],
            curr["time"],
            config,
            transported_gas=transported_gas,
        )
        for field in fields:
            truth = np.nan_to_num(extract_field(curr, field), nan=0.0)
            pred = transport_numpy(result[field][-1], tindex)
            if field == config.star_field:
                pred = pred + delta_star
            if np.any(tindex.new_mask):
                pred = pred.copy()
                pred[tindex.new_mask] = truth[tindex.new_mask]
            result[field].append(np.clip(pred, 0.0, None))
    return result


def save_config(config: DiffStarConfig, path: str | Path, metrics: dict | None = None) -> None:
    payload = config.to_dict()
    if metrics is not None:
        payload["fit_metrics"] = metrics
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_config(path: str | Path) -> DiffStarConfig:
    return DiffStarConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _fit_objective(graphs: list[LayeredGraph], params: DiffStarParams) -> float:
    cfg = DiffStarConfig(params=params)
    sse = 0.0
    count = 0
    for graph in graphs:
        pred_star = np.clip(np.nan_to_num(extract_field(graph.layers[0], "M_star"), nan=0.0), 0.0, None)
        pred_gas = np.clip(np.nan_to_num(extract_field(graph.layers[0], cfg.gas_field), nan=0.0), 0.0, None)
        for idx in range(1, len(graph.layers)):
            prev = graph.layers[idx - 1]
            curr = graph.layers[idx]
            tindex = build_transport_index(prev, curr)
            transported_star = transport_numpy(pred_star, tindex)
            transported_gas = transport_numpy(pred_gas, tindex)
            curr_halo = np.nan_to_num(extract_field(curr, "M_halo"), nan=0.0)
            delta = stellar_increment(
                transport_numpy(extract_field(prev, "M_halo"), tindex),
                curr_halo,
                prev["time"],
                curr["time"],
                cfg,
                transported_gas=transported_gas,
            )
            pred_star = np.clip(transported_star + delta, 0.0, None)
            pred_gas = np.clip(transported_gas, 0.0, None)
            truth = np.nan_to_num(extract_field(curr, "M_star"), nan=0.0)
            if np.any(tindex.new_mask):
                pred_star[tindex.new_mask] = truth[tindex.new_mask]
                truth_gas = np.nan_to_num(extract_field(curr, cfg.gas_field), nan=0.0)
                pred_gas[tindex.new_mask] = truth_gas[tindex.new_mask]
            zero_pred = pred_star <= MASS_ZERO_EPS
            zero_truth = truth <= MASS_ZERO_EPS
            mask = (~tindex.new_mask) & np.isfinite(truth) & ~(zero_pred & zero_truth)
            if not np.any(mask):
                continue
            diff = np.log10(pred_star[mask] + STAR_LOG_EPS) - np.log10(truth[mask] + STAR_LOG_EPS)
            sse += float(np.sum(diff * diff))
            count += int(diff.size)
    return sse / max(count, 1)


def fit_diffstar(graph_paths: list[str | Path], maxiter: int = 200) -> tuple[DiffStarConfig, dict]:
    graphs = [LayeredGraph(path) for path in graph_paths]
    x0 = DiffStarParams().to_array()
    res = minimize(
        lambda x: _fit_objective(graphs, DiffStarParams.from_array(x)),
        x0,
        method="Powell",
        bounds=FIT_PARAM_BOUNDS,
        options={"maxiter": maxiter},
    )
    params = DiffStarParams.from_array(res.x)
    metrics = {
        "objective": float(_fit_objective(graphs, params)),
        "optimizer_success": bool(res.success),
        "optimizer_message": str(res.message),
        "optimizer_method": "Powell",
        "fit_param_bounds": FIT_PARAM_BOUNDS,
    }
    return DiffStarConfig(params=params), metrics


def fit_from_list(list_path: str | Path, maxiter: int = 200) -> tuple[DiffStarConfig, dict]:
    return fit_diffstar(read_path_list(list_path), maxiter=maxiter)
