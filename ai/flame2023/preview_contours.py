"""Experimental CPU-compatible 2D contour evidence; never enabled in production.

The caller must supply reviewed ordered contour observations and explicitly selected
visible surface points. This loss alone does not find a mesh's apparent contour.
"""

import math

import torch

PROFILE_ANCHORS = ("nose_root", "bridge", "supratip", "tip", "subnasale", "upper_lip", "chin")


def validate_annotation(document, *, image_sha256, working_size):
    if document.get("image_sha256") != image_sha256 or document.get("working_size") != list(working_size):
        raise ValueError("annotation_source_mismatch")
    if document.get("coordinate_frame") != "exif_transposed_working_pixels":
        raise ValueError("annotation_coordinate_frame_required")
    points = document.get("points", {})
    if set(points) != set(PROFILE_ANCHORS):
        raise ValueError("named_profile_anchors_required")
    width, height = working_size
    for point in points.values():
        value = torch.as_tensor(point, dtype=torch.float64)
        if value.shape != (2,) or not torch.isfinite(value).all():
            raise ValueError("finite_annotation_coordinates_required")
        if not (0 <= value[0] < width and 0 <= value[1] < height):
            raise ValueError("annotation_outside_image")
    ordered = torch.tensor([points[name] for name in PROFILE_ANCHORS], dtype=torch.float64)
    if torch.unique(ordered, dim=0).shape[0] != len(PROFILE_ANCHORS):
        raise ValueError("duplicate_annotation_points")
    return points


def polyline_contour_loss(projected_points, observed_polyline, normalizer, delta=0.02):
    """Robust point-to-polyline distance, differentiable wrt projected surface points.

    Closest segment switches are piecewise differentiable. Observations are detached;
    metric scale comes from an independent image-plane normalizer, never millimeters.
    """
    if (
        projected_points.ndim != 2
        or projected_points.shape[-1] != 2
        or len(projected_points) == 0
        or not torch.isfinite(projected_points).all()
    ):
        raise ValueError("finite_projected_contour_required")
    line = torch.as_tensor(
        observed_polyline, dtype=projected_points.dtype, device=projected_points.device
    ).detach()
    if line.ndim != 2 or line.shape[-1] != 2 or len(line) < 2 or not torch.isfinite(line).all():
        raise ValueError("finite_ordered_contour_required")
    scale = torch.as_tensor(normalizer, dtype=projected_points.dtype, device=projected_points.device).detach()
    if (
        scale.numel() != 1
        or not torch.isfinite(scale).all()
        or scale.item() <= 0
        or not math.isfinite(delta)
        or delta <= 0
    ):
        raise ValueError("positive_contour_normalizer_required")
    a, segment = line[:-1], line[1:] - line[:-1]
    length2 = segment.square().sum(-1)
    if (length2 <= 1e-12).any():
        raise ValueError("duplicate_contour_points")
    offset = projected_points[:, None, :] - a
    t = ((offset * segment).sum(-1) / length2).clamp(0, 1)
    distance2 = (offset - t[..., None] * segment).square().sum(-1).min(-1).values / scale.square()
    return (delta**2 * (torch.sqrt(1 + distance2 / delta**2) - 1)).mean()
