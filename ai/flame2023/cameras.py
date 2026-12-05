"""Weak perspective, Y-up Z-forward to image Y-down; scale is uncalibrated."""

import torch


def project(vertices, log_scale, translation):
    xy = vertices[..., :2] * vertices.new_tensor([1.0, -1.0])
    return xy * log_scale.exp()[:, None, None] + translation[:, None, :]


def yaw_matrix(degrees):
    a = torch.as_tensor(degrees) * torch.pi / 180
    c, s = a.cos(), a.sin()
    z, one = torch.zeros_like(a), torch.ones_like(a)
    return torch.stack((c, z, s, z, one, z, -s, z, c), -1).reshape(*a.shape, 3, 3)
