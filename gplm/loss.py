"""Onsager-Machlup training loss."""

from __future__ import annotations

import torch


def mstar_mass_weights(truth_mstar: torch.Tensor, base: float = 0.5, boost: float = 4.0, transition_code: float = 1.0e-2, width_dex: float = 0.5) -> torch.Tensor:
    """Smoothly emphasize low stellar masses during fitting only."""

    logm = torch.log10(torch.clamp(truth_mstar, min=1.0e-12))
    center = torch.log10(torch.tensor(float(transition_code), dtype=truth_mstar.dtype, device=truth_mstar.device))
    low = torch.sigmoid((center - logm) / max(float(width_dex), 1.0e-3))
    return base + boost * low


def om_loss(
    drift: torch.Tensor,
    diffusion: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    dt: torch.Tensor,
    full_covariance: bool,
    field_weights: torch.Tensor | None = None,
    sigma_floor: float = 1.0e-3,
) -> torch.Tensor:
    residual = target - drift * dt.view(-1, 1)
    weights = torch.ones_like(mask) if field_weights is None else field_weights
    if not full_covariance:
        sigma2 = torch.exp(torch.clamp(diffusion, min=-6.0, max=6.0)) * dt.view(-1, 1)
        sigma2 = torch.clamp(sigma2, min=sigma_floor**2)
        value = 0.5 * (residual.pow(2) / sigma2 + torch.log(sigma2))
        denom = (mask * weights).sum().clamp(min=1.0)
        return ((value * mask * weights).sum() / denom)

    total = residual.new_zeros(())
    total_weight = residual.new_zeros(())
    sqrt_dt = torch.sqrt(dt.clamp(min=1.0e-8))
    all_obs = mask > 0.5
    full_obs = all_obs.all(dim=1)
    if torch.any(full_obs):
        res = residual[full_obs]
        L = diffusion[full_obs].clone() * sqrt_dt[full_obs].view(-1, 1, 1)
        diag = L.diagonal(dim1=-2, dim2=-1)
        sign = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
        diag_fixed = torch.where(diag.abs() < sigma_floor, sign * sigma_floor, diag)
        L.diagonal(dim1=-2, dim2=-1).copy_(diag_fixed)
        y = torch.linalg.solve_triangular(L, res.unsqueeze(-1), upper=False).squeeze(-1)
        logdet = 2.0 * torch.log(L.diagonal(dim1=-2, dim2=-1).abs().clamp(min=1.0e-8)).sum(dim=1)
        w = weights[full_obs].mean(dim=1)
        total = total + (0.5 * (y.pow(2).sum(dim=1) + logdet) * w).sum()
        total_weight = total_weight + (w * residual.size(1)).sum()
    for i in range(residual.size(0)):
        if full_obs[i]:
            continue
        obs = mask[i] > 0.5
        if not torch.any(obs):
            continue
        idx = torch.nonzero(obs, as_tuple=False).squeeze(1)
        res = residual[i, idx]
        L = diffusion[i].index_select(0, idx).index_select(1, idx).clone()
        L = L * sqrt_dt[i]
        diag = L.diagonal()
        sign = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
        L.diagonal().copy_(torch.where(diag.abs() < sigma_floor, sign * sigma_floor, diag))
        y = torch.linalg.solve_triangular(L, res[:, None], upper=False).squeeze(1)
        logdet = 2.0 * torch.log(L.diagonal().abs().clamp(min=1.0e-8)).sum()
        w = weights[i, idx].mean()
        total = total + 0.5 * (y.pow(2).sum() + logdet) * w
        total_weight = total_weight + w * idx.numel()
    return total / total_weight.clamp(min=1.0)
