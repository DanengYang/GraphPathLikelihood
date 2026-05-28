"""Snapshot-time utilities."""

from __future__ import annotations

import math

from .constants import SNAP_TO_A


def scale_to_redshift(scale_factor: float | None) -> float | None:
    if scale_factor is None or scale_factor <= 0.0:
        return None
    return 1.0 / scale_factor - 1.0


def cosmic_time_gyr(scale_factor: float | None, h: float = 0.6774, omega_m: float = 0.3089) -> float | None:
    """Flat LCDM cosmic time in Gyr for the tabulated TNG-like cosmology."""

    if scale_factor is None or scale_factor <= 0.0:
        return None
    omega_l = 1.0 - omega_m
    h0_inv_gyr = 9.778 / h
    root = math.sqrt(omega_l / max(omega_m, 1.0e-12))
    return (2.0 / (3.0 * math.sqrt(omega_l))) * h0_inv_gyr * math.asinh(root * scale_factor**1.5)


def snap_to_scale(snapshot: int | None) -> float | None:
    if snapshot is None:
        return None
    return SNAP_TO_A.get(int(snapshot))


def snap_to_time(snapshot: int | None) -> float | None:
    return cosmic_time_gyr(snap_to_scale(snapshot))
