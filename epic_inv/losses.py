"""Eqs. (23)–(37), operating in the units of the supplied sampling grid."""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class LossConfig:
    sigma: float = 0.0075
    tau: float = 1.0
    delta: float = 0.1
    huber_delta: float = 1.0
    reciprocal_floor: float = 1e-4
    outside: float = 1.0
    inside: float = 1.0
    weights: tuple = (1.0, 1.0, 1.0)

    def __post_init__(self):
        values = [self.sigma, self.tau, self.delta, self.huber_delta, self.reciprocal_floor,
                  self.outside, self.inside, *self.weights]
        if not all(math.isfinite(x) and x >= 0 for x in values):
            raise ValueError("loss settings must be finite and nonnegative")
        if min(self.tau, self.huber_delta, self.reciprocal_floor) == 0 or self.outside < self.inside:
            raise ValueError("require positive bandwidth, Huber delta and floor, and outside >= inside")
        if len(self.weights) != 3 or not any(self.weights):
            raise ValueError("expected three weights (physics, geometry, numerical), at least one positive")


def wave_residual(pred, field, spacing, cfg):
    """Centered observed-field derivatives, with the 1-voxel boundary excluded."""
    e = field.detach()
    steps = torch.as_tensor(spacing, device=e.device, dtype=e.dtype).reshape(-1, 3, 1, 1, 1)
    if steps.shape[0] not in (1, e.size(0)) or not torch.isfinite(steps).all() or (steps <= 0).any():
        raise ValueError("supply positive finite (dt,dx,dy) for each scan")
    dt, dx, dy = steps.split(1, dim=1)
    mid = e[:, :, 1:-1, 1:-1, 1:-1]
    tm, tp = e[:, :, :-2, 1:-1, 1:-1], e[:, :, 2:, 1:-1, 1:-1]
    tt = (tp - 2 * mid + tm) / dt.square()
    t = (tp - tm) / (2 * dt)
    xx = (e[:, :, 1:-1, 2:, 1:-1] - 2 * mid + e[:, :, 1:-1, :-2, 1:-1]) / dx.square()
    yy = (e[:, :, 1:-1, 1:-1, 2:] - 2 * mid + e[:, :, 1:-1, 1:-1, :-2]) / dy.square()
    eps = pred[:, :, 1:-1, 1:-1, 1:-1]
    safe = torch.where(eps.abs() >= cfg.reciprocal_floor, eps,
                       torch.copysign(torch.full_like(eps, cfg.reciprocal_floor), eps))
    return tt + (cfg.sigma * t - xx - yy) / safe


def loss_terms(pred, field, target, roi, center, spacing, cfg):
    if pred.shape != field.shape or target.shape != pred.shape or roi.shape != pred.shape:
        raise ValueError("field, prediction, target and calibrated ROI must share [B,1,T,X,Y]")
    if pred.ndim != 5 or pred.shape[1] != 1 or min(pred.shape[-3:]) < 3:
        raise ValueError("stencils require [B,1,T>=3,X>=3,Y>=3]")
    center = torch.as_tensor(center, device=pred.device, dtype=pred.dtype).reshape(-1, 1, 1, 1, 1)
    if center.size(0) != pred.size(0) or not ((center == 1) | (center == 81)).all():
        raise ValueError("each sample requires a dry (1) or saturated (81) reference")
    residual = wave_residual(pred, field, spacing, cfg)
    physics = F.huber_loss(residual, torch.zeros_like(residual), delta=cfg.huber_delta)
    roi = roi.to(pred.dtype)
    prob = (1 + ((pred - center) / cfg.tau).square()).reciprocal()
    axes = (1, 2, 3, 4)
    outside = ((1 - roi) * prob).sum(axes) / (prob.sum(axes) + 1e-8)
    inside = (roi * (1 - prob)).sum(axes) / (roi.sum(axes) + 1e-8)
    geometry = (cfg.outside * outside + cfg.inside * inside).mean()
    crack = (target - center).abs() <= cfg.delta
    counts = crack.sum(axes)
    if (counts == 0).any():
        raise ValueError("Eq. (37) requires at least one labeled crack voxel per sample")
    numerical = (((pred - target).abs() * crack).sum(axes) / counts).mean()
    return {"physics": physics, "geometry": geometry, "numerical": numerical}


def weighted_loss(terms, weights):
    return sum(w * terms[k] for w, k in zip(weights, ("physics", "geometry", "numerical")) if w)
