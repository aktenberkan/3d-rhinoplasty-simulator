"""Isolated experimental camera & constrained nasal refinement helpers for FLAME preview.

Keeps weak-perspective as the default while retaining fixed pinhole (``f_rel=1.15``)
and optional staged nasal refinement strictly as local preview options.
"""

from __future__ import annotations

import os
from dataclasses import asdict

import numpy as np
import torch

from .cameras import initialize_weak_camera
from .geometry_constraints import IdentityOrientationConstraint
from .losses import nme, robust_loss
from .parameters import SubjectParameters

CAMERA_MODELS = ("weak_perspective", "pinhole_fixed_f115")
FIXED_PINHOLE_F_REL = 1.15


def resolve_camera_model(camera_model: str | None = None) -> str:
    mode = (camera_model if camera_model is not None else os.getenv("FLAME_PREVIEW_CAMERA_MODEL", "weak_perspective")).strip()
    if mode not in CAMERA_MODELS:
        raise ValueError(f"camera_model must be one of {CAMERA_MODELS}, got {mode!r}")
    return mode


def _inv_softplus(y: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.expm1(torch.clamp(y, min=1e-4)))


def pinhole_project(
    vertices: torch.Tensor,
    f_rel: float | torch.Tensor,
    tx_ty: torch.Tensor,
    tz: torch.Tensor,
    centers: torch.Tensor,
) -> torch.Tensor:
    """Project FLAME (Y-up, Z-forward) vertices through a pinhole camera to image XY (Y-down)."""
    depth = torch.clamp(tz[:, None] - vertices[..., 2], min=0.20)
    f_t = torch.as_tensor(f_rel, device=vertices.device, dtype=vertices.dtype)
    if f_t.ndim == 0:
        f_b = f_t
    elif f_t.ndim == 1:
        f_b = f_t[:, None]
    else:
        f_b = f_t
    x = f_b * (vertices[..., 0] + tx_ty[:, 0:1]) / depth + centers[:, 0:1]
    y = f_b * (-vertices[..., 1] + tx_ty[:, 1:2]) / depth + centers[:, 1:2]
    return torch.stack((x, y), dim=-1)


def fit_preview_pinhole(
    model,
    mapping,
    targets: torch.Tensor,
    visible: torch.Tensor,
    normalizer: torch.Tensor,
    *,
    yaw_degrees: list[float],
    centers: torch.Tensor,
    config,
    f_rel: float = FIXED_PINHOLE_F_REL,
):
    """Fit shared identity with a fixed-focal pinhole camera initialized from weak perspective."""
    torch.manual_seed(config.seed)
    targets = targets.detach()
    visible = visible.detach()
    normalizer = normalizer.detach()
    centers = centers.detach()

    n_views = len(targets)
    p = SubjectParameters(model, n_views).to(targets.device)
    tz_min = 0.45
    with torch.no_grad():
        p.pose[:, 0, 1] = torch.as_tensor(yaw_degrees, device=targets.device, dtype=targets.dtype) * torch.pi / 180.0
        pts0 = mapping(model(p.identity, p.expression, p.pose))[..., :2] * targets.new_tensor([1.0, -1.0])
        for v in range(n_views):
            p.log_scale[v], p.translation[v] = initialize_weak_camera(pts0[v], targets[v], visible[v])
        initial_scale = p.log_scale.detach().clone()
        initial_pose = p.pose.detach().clone()
        scale0 = initial_scale.exp()
        tz0 = f_rel / scale0
        tx0 = (p.translation[:, 0] - centers[:, 0]) / scale0
        ty0 = (p.translation[:, 1] - centers[:, 1]) / scale0

    cam_tx_ty = torch.nn.Parameter(torch.stack((tx0, ty0), dim=-1))
    cam_raw_tz = torch.nn.Parameter(_inv_softplus(torch.clamp(tz0 - tz_min, min=0.1)))

    def current_tz() -> torch.Tensor:
        return tz_min + torch.nn.functional.softplus(cam_raw_tz)

    def predict(verts_or_pts: torch.Tensor) -> torch.Tensor:
        return pinhole_project(verts_or_pts, f_rel, cam_tx_ty, current_tz(), centers)

    geometry = IdentityOrientationConstraint(model, config.geometry_min_ratio)
    weights = torch.ones(targets.shape[1], device=targets.device, dtype=targets.dtype)
    constrained_steps = 0
    history = []

    for stage, steps in [("alignment", config.alignment_steps), ("shape", config.shape_steps)]:
        if not steps:
            continue
        p.identity.requires_grad_(stage != "alignment")
        opt_params = [v for v in (p.expression, p.pose, p.identity) if v.requires_grad] + [cam_tx_ty, cam_raw_tz]
        optimizer = torch.optim.Adam(opt_params, lr=config.learning_rate)
        for iteration in range(steps):
            optimizer.zero_grad()
            pred = predict(mapping(model(p.identity, p.expression, p.pose)))
            loss = robust_loss(pred, targets, visible, normalizer, weights)
            loss = loss + config.shape_prior * p.identity.square().mean() + config.expression_prior * p.expression.square().mean()
            eff_log_scale = torch.log(f_rel / current_tz())
            loss = loss + config.pose_prior * (p.pose - initial_pose).square().mean() + config.camera_prior * (eff_log_scale - initial_scale).square().mean()
            loss = loss + config.geometry_barrier_weight * geometry.barrier(p.identity)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite_pinhole_fit_loss")
            loss.backward()
            prev_id = p.identity.detach().clone()
            optimizer.step()
            with torch.no_grad():
                p.identity.clamp_(-config.coefficient_bound, config.coefficient_bound)
                safe_id, frac = geometry.constrain(prev_id, p.identity, config.geometry_backtracking_steps)
                p.identity.copy_(safe_id)
                constrained_steps += frac < 1.0
                p.expression.clamp_(-config.coefficient_bound, config.coefficient_bound)
                p.pose.clamp_(-torch.pi, torch.pi)
            history.append(dict(stage=stage, iteration=iteration, loss=float(loss.detach()), identity_step_fraction=float(frac)))

    with torch.no_grad():
        tz_final = current_tz()
        p.log_scale.copy_(torch.log(f_rel / tz_final))
        posed = model(p.identity, p.expression, p.pose)
        projected_xy_norm = predict(posed).cpu().numpy()
        pred = predict(mapping(posed))
        per_view_nme = [float(x) for x in nme(pred, targets, visible, normalizer)]
        nose = torch.as_tensor(mapping.nose, device=targets.device)
        face = ~nose
        report = dict(
            config=asdict(config),
            camera_model="pinhole_fixed_f115",
            f_rel=float(f_rel),
            tz_template_units=[round(float(x), 4) for x in tz_final.cpu().tolist()],
            loss_history=history,
            nose_rollback=False,
            constrained_steps=int(constrained_steps),
            per_view_nme=per_view_nme,
            mean_nme=float(np.mean(per_view_nme)),
            face_nme=float(nme(pred[:, face], targets[:, face], visible[:, face], normalizer).mean()),
            nose_nme=float(nme(pred[:, nose], targets[:, nose], visible[:, nose], normalizer).mean()),
            shape_norm=float(p.identity.norm()),
            expression_norm=float(p.expression.norm()),
        )
        cam_meta = {
            "model": "pinhole_fixed_f115",
            "f_rel": float(f_rel),
            "tz_template_units": [round(float(x), 4) for x in tz_final.cpu().tolist()],
            "tx_ty_template_units": [[round(float(a), 4), round(float(b), 4)] for a, b in cam_tx_ty.detach().cpu().tolist()],
            "centers_norm": [[round(float(a), 4), round(float(b), 4)] for a, b in centers.cpu().tolist()],
        }
    return p, report, cam_meta, projected_xy_norm


def fit_preview_staged_nasal(
    model,
    mapping,
    base_params: SubjectParameters,
    targets: torch.Tensor,
    visible: torch.Tensor,
    normalizer: torch.Tensor,
    config,
    *,
    project_fn,
    steps: int = 40,
    lr: float = 0.012,
    identity_anchor_weight: float = 0.08,
    non_nose_surface_weight: float = 25.0,
) -> tuple[SubjectParameters, dict]:
    """Optional constrained local nasal refinement keeping non-nasal facial surface tightly anchored."""
    nose = torch.as_tensor(mapping.nose, device=targets.device)
    face = ~nose
    p = SubjectParameters(model, len(targets)).to(targets.device)
    p.load_state_dict({k: v.detach().clone() for k, v in base_params.state_dict().items()})
    p.pose.requires_grad_(False)
    p.log_scale.requires_grad_(False)
    p.translation.requires_grad_(False)
    p.identity.requires_grad_(True)
    p.expression.requires_grad_(True)

    with torch.no_grad():
        base_id = base_params.identity.detach().clone()
        base_expr = base_params.expression.detach().clone()
        base_canon = model(base_id, torch.zeros_like(base_expr[:1]), torch.zeros_like(p.pose[:1]))[0].detach()
        nose_anchor_verts = np.unique(mapping.triangles[mapping.nose].ravel())
        nose_pts_template = model.v_template[nose_anchor_verts]
        dist_to_nose = torch.cdist(model.v_template.unsqueeze(0), nose_pts_template.unsqueeze(0))[0].min(dim=1).values
        nose_zone_mask = dist_to_nose <= 0.025
        non_nose_zone_mask = ~nose_zone_mask

        base_pred = project_fn(mapping(model(p.identity, p.expression, p.pose)), p)
        base_face_nme = float(nme(base_pred[:, face], targets[:, face], visible[:, face], normalizer).mean())
        base_nose_nme = float(nme(base_pred[:, nose], targets[:, nose], visible[:, nose], normalizer).mean())

    geometry = IdentityOrientationConstraint(model, config.geometry_min_ratio)
    optimizer = torch.optim.Adam([p.identity, p.expression], lr=lr)
    nose_weights = nose.to(dtype=targets.dtype)

    for _ in range(steps):
        optimizer.zero_grad()
        pred = project_fn(mapping(model(p.identity, p.expression, p.pose)), p)
        loss = robust_loss(pred, targets, visible, normalizer, nose_weights)
        loss = loss + identity_anchor_weight * (p.identity - base_id).square().mean()
        loss = loss + 0.05 * (p.expression - base_expr).square().mean()
        canon_cur = model(p.identity, torch.zeros_like(base_expr[:1]), torch.zeros_like(p.pose[:1]))[0]
        loss = loss + non_nose_surface_weight * (canon_cur[non_nose_zone_mask] - base_canon[non_nose_zone_mask]).square().mean()
        loss = loss + config.geometry_barrier_weight * geometry.barrier(p.identity)
        if not torch.isfinite(loss):
            p.load_state_dict({k: v.detach().clone() for k, v in base_params.state_dict().items()})
            return p, dict(applied=False, rollback=True, reason="nonfinite_loss")
        loss.backward()
        prev_id = p.identity.detach().clone()
        optimizer.step()
        with torch.no_grad():
            p.identity.clamp_(-config.coefficient_bound, config.coefficient_bound)
            safe_id, _ = geometry.constrain(prev_id, p.identity, config.geometry_backtracking_steps)
            p.identity.copy_(safe_id)
            p.expression.clamp_(-config.coefficient_bound, config.coefficient_bound)

    with torch.no_grad():
        after_pred = project_fn(mapping(model(p.identity, p.expression, p.pose)), p)
        after_face_nme = float(nme(after_pred[:, face], targets[:, face], visible[:, face], normalizer).mean())
        after_nose_nme = float(nme(after_pred[:, nose], targets[:, nose], visible[:, nose], normalizer).mean())
        rollback = after_face_nme > base_face_nme + min(float(config.face_nme_budget), 0.015)
        if rollback:
            p.load_state_dict({k: v.detach().clone() for k, v in base_params.state_dict().items()})
            after_face_nme = base_face_nme
            after_nose_nme = base_nose_nme
        final_canon = model(p.identity, torch.zeros_like(base_expr[:1]), torch.zeros_like(p.pose[:1]))[0]
        nose_rms = float(torch.sqrt((final_canon[nose_zone_mask] - base_canon[nose_zone_mask]).square().sum(-1).mean()))
        non_nose_rms = float(torch.sqrt((final_canon[non_nose_zone_mask] - base_canon[non_nose_zone_mask]).square().sum(-1).mean()))

    return p, {
        "applied": not rollback,
        "rollback": bool(rollback),
        "steps": int(steps),
        "base_face_nme": round(base_face_nme, 6),
        "after_face_nme": round(after_face_nme, 6),
        "base_nose_nme": round(base_nose_nme, 6),
        "after_nose_nme": round(after_nose_nme, 6),
        "nose_zone_vertex_rms_template_units": round(nose_rms, 6),
        "non_nose_vertex_rms_template_units": round(non_nose_rms, 6),
    }
