"""Experimental bounded local residual only; never enabled in production or trained on London pseudo-ground truth."""

import torch
from torch import nn


class BoundedResidual(nn.Module):
    def __init__(self, feature_count, taper, max_displacement):
        super().__init__()
        taper = torch.as_tensor(taper, dtype=torch.float32)
        if (
            taper.ndim != 1
            or not torch.isfinite(taper).all()
            or (taper < 0).any()
            or (taper > 1).any()
            or max_displacement <= 0
        ):
            raise ValueError("finite fixed [0,1] ROI and positive displacement bound required")
        self.register_buffer("taper", taper)
        self.max_displacement = float(max_displacement)
        self.linear = nn.Linear(feature_count, len(taper) * 3)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, features):
        raw = self.linear(features).reshape(*features.shape[:-1], len(self.taper), 3)
        delta = torch.tanh(raw) * self.max_displacement / (3**0.5)
        return delta * self.taper[:, None]


def residual_regularization(delta, edges):
    smooth = (delta[..., edges[:, 0], :] - delta[..., edges[:, 1], :]).square().mean()
    return dict(displacement=delta.square().mean(), edge_smoothness=smooth)
