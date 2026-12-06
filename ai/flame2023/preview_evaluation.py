"""Private experiment evaluation: freeze identity while aligning held-out nuisance.

Held-out neutral captures estimate rigid head pose and weak camera only.
Expression, jaw, neck and gaze remain neutral; nuisance fitting cannot open the mouth.
They never update the training identity. These are consistency scores, not 3D truth.
"""

import math

import torch

from .cameras import initialize_weak_camera, project
from .losses import nme, robust_loss
from .parameters import SubjectParameters


def align_holdout(model, mapping, identity, target, visible, normalizer, yaw, *, steps=100):
    if target.shape != (1, len(mapping.names), 2) or not torch.isfinite(target).all():
        raise ValueError("finite single-view targets required")
    if (
        visible.shape != target.shape[:2]
        or not torch.isfinite(visible).all()
        or (visible < 0).any()
        or (visible > 1).any()
        or (visible > 0).sum() < 4
    ):
        raise ValueError("insufficient or invalid holdout visibility")
    if normalizer.shape != (1,) or not torch.isfinite(normalizer).all() or (normalizer <= 0).any():
        raise ValueError("positive independent normalizer required")
    target, visible, normalizer = [v.detach() for v in (target, visible, normalizer)]
    p = SubjectParameters(model, 1)
    with torch.no_grad():
        p.identity.copy_(identity.detach())
        p.pose[0, 0, 1] = yaw * torch.pi / 180
        points = mapping(model(p.identity, p.expression, p.pose))[0, :, :2] * target.new_tensor([1, -1])
        p.log_scale[0], p.translation[0] = initialize_weak_camera(points, target[0], visible[0])
    p.identity.requires_grad_(False)
    p.expression.requires_grad_(False)
    p.pose.requires_grad_(False)
    root_pose = torch.nn.Parameter(p.pose[:, :1].detach().clone())
    initial_pose, initial_scale = root_pose.detach().clone(), p.log_scale.detach().clone()
    optimizer = torch.optim.Adam([root_pose, p.log_scale, p.translation], lr=0.015)
    for _ in range(steps):
        optimizer.zero_grad()
        pose = torch.cat((root_pose, torch.zeros_like(p.pose[:, 1:])), dim=1)
        pred = project(mapping(model(p.identity, p.expression, pose)), p.log_scale, p.translation)
        loss = robust_loss(pred, target, visible, normalizer, torch.ones_like(visible[0]))
        loss = (
            loss
            + 5e-5 * (root_pose - initial_pose).square().mean()
            + 1e-5 * (p.log_scale - initial_scale).square().mean()
        )
        if not torch.isfinite(loss):
            raise ValueError("nonfinite_holdout_alignment")
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            root_pose.clamp_(-torch.pi, torch.pi)
            p.pose[:, :1].copy_(root_pose)
            p.log_scale.copy_(p.log_scale.clamp(initial_scale - 0.7, initial_scale + 0.7))
    assert torch.equal(p.identity.detach(), identity.detach())
    return p


def regional_scores(prediction, target, visible, normalizer, mapping):
    """Same dense evaluation mapping and binary geometric visibility for all variants."""
    groups = {"nose": mapping.nose, "non_nasal": ~mapping.nose}
    for region in ("eye", "cheek", "jaw", "ear_boundary"):
        prefixes = {
            "eye": ("eye_", "brow_"),
            "cheek": ("cheek_", "malar_"),
            "jaw": ("jaw_", "gonion_", "chin"),
            "ear_boundary": ("temple_", "zygoma_", "cheek_mid_", "jaw_upper_"),
        }[region]
        groups[region] = [n.startswith(prefixes) for n in mapping.names]
    result = {}
    for name, mask in groups.items():
        mask = torch.as_tensor(mask, dtype=torch.bool, device=target.device)
        count = (visible[:, mask] > 0).sum(-1).tolist()
        scores = nme(prediction[:, mask], target[:, mask], visible[:, mask], normalizer).tolist()
        result[name] = [float(s) if c >= 3 else None for s, c in zip(scores, count)]
    return result


def view_local_normalizer(xy, yaw_deg, crop_width, *, profile_crop_width=True):
    """Independent image-plane scale; never borrows another (possibly held-out) view.

    Profile scores use detected face-crop width at |yaw| >=55 degrees, because IOD
    foreshortens. Alignment can retain local IOD for legacy comparison, with the
    same crop-width fallback if IOD is invalid or <12% of crop width.
    """
    xy = torch.as_tensor(xy, dtype=torch.float64)
    if (
        xy.ndim != 2
        or xy.shape[0] < 264
        or xy.shape[1] != 2
        or not torch.isfinite(xy).all()
        or not math.isfinite(yaw_deg)
        or not math.isfinite(crop_width)
        or crop_width <= 0
    ):
        raise ValueError("finite_view_local_observations_required")
    iod = float(torch.linalg.vector_norm(xy[33] - xy[263]))
    if profile_crop_width and abs(yaw_deg) >= 55:
        return float(crop_width), "per_view_face_crop_width_profile"
    if iod <= 0 or iod < 0.12 * crop_width:
        return float(crop_width), "per_view_face_crop_width_iod_fallback"
    return iod, "per_view_iod"
