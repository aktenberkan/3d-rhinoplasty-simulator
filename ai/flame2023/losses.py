"""Robust IOD-normalized reprojection. Detector observations are 2D evidence."""

import torch


def residuals(prediction, target, normalizer):
    return torch.linalg.vector_norm((prediction - target) / normalizer[:, None, None], dim=-1)


def robust_loss(prediction, target, visible, normalizer, weights, delta=0.02):
    residual = residuals(prediction, target, normalizer)
    robust = delta**2 * (torch.sqrt(1 + (residual / delta).square()) - 1)
    weighted = visible * weights
    return (robust * weighted).sum() / weighted.sum().clamp_min(1)


def nme(prediction, target, visible, normalizer):
    values = residuals(prediction, target, normalizer)
    return ((values * visible).sum(-1) / visible.sum(-1).clamp_min(1)).detach()
