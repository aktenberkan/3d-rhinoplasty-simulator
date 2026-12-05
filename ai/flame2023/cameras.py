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


def initialize_weak_camera(source_xy, target_xy, weights):
    """Positive isotropic LS scale/translation with a fixed observed rotation.

    Center X and Y independently. A flattened standard deviation incorrectly couples
    image translation to camera scale. This initializer does not infer physical scale.
    """
    if source_xy.shape != target_xy.shape or source_xy.ndim != 2 or source_xy.shape[1] != 2:
        raise ValueError("matching [landmarks,2] camera anchors required")
    if weights.shape != source_xy.shape[:1] or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("finite nonnegative camera weights required")
    if not torch.isfinite(source_xy).all() or not torch.isfinite(target_xy).all() or weights.sum() <= 0:
        raise ValueError("finite visible camera anchors required")
    source_center = (source_xy * weights[:, None]).sum(0) / weights.sum()
    target_center = (target_xy * weights[:, None]).sum(0) / weights.sum()
    source = source_xy - source_center
    target = target_xy - target_center
    energy = (source.square() * weights[:, None]).sum()
    if energy <= 1e-12:
        raise ValueError("degenerate_camera_anchors")
    scale = (source * target * weights[:, None]).sum() / energy
    if not torch.isfinite(scale) or scale <= 1e-8:
        raise ValueError("nonpositive_camera_scale_check_mapping_or_view")
    return scale.log(), target_center - scale * source_center
