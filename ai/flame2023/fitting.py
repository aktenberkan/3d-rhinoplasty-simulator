"""One shared identity fitted only on training views. Holdout targets are scoring-only.

No optimizer has access to held-out observations. A holdout camera/pose must be
supplied separately and its estimation policy documented by the benchmark.
"""

from __future__ import annotations

import copy
from dataclasses import asdict

import torch

from .cameras import initialize_weak_camera, project
from .config import FitConfig
from .geometry_constraints import IdentityOrientationConstraint
from .losses import nme, robust_loss
from .parameters import SubjectParameters


def require_static_surface_mapping(mapping):
    if any(row.get("region") == "gaze" for row in getattr(mapping, "document", {}).get("points", [])):
        raise ValueError("gaze_correspondences_require_separate_pose_only_stage")


def fit(model, mapping, targets, visible, normalizer, *, yaw_degrees=None, config=None, nose_aware=True):
    require_static_surface_mapping(mapping)
    config = config or FitConfig()
    if config.shape_steps + (config.nose_steps if nose_aware else 0) <= 0:
        raise ValueError("identity_optimization_budget_required")
    if targets.ndim != 3 or targets.shape[-1] != 2 or not torch.isfinite(targets).all():
        raise ValueError("finite [views,landmarks,2] targets required")
    if (
        visible.shape != targets.shape[:2]
        or not torch.isfinite(visible).all()
        or (visible < 0).any()
        or (visible > 1).any()
    ):
        raise ValueError("valid per-view visibility required")
    if normalizer.shape != (len(targets),) or not torch.isfinite(normalizer).all() or (normalizer <= 0).any():
        raise ValueError("positive independent per-view normalizer required")
    if (visible.sum(1) < 4).any():
        raise ValueError("insufficient visible alignment landmarks")
    torch.manual_seed(config.seed)
    # Break any graph to external observations; never optimize detector targets.
    targets, visible, normalizer = [x.detach() for x in (targets, visible, normalizer)]
    p = SubjectParameters(model, len(targets))
    with torch.no_grad():
        if yaw_degrees is not None:
            p.pose[:, 0, 1] = torch.as_tensor(yaw_degrees, device=targets.device) * torch.pi / 180
        points = mapping(model(p.identity, p.expression, p.pose))[..., :2] * targets.new_tensor([1, -1])
        for v in range(len(targets)):
            p.log_scale[v], p.translation[v] = initialize_weak_camera(points[v], targets[v], visible[v])
    initial_scale = p.log_scale.detach().clone()
    initial_pose = p.pose.detach().clone()

    def predictions():
        return project(mapping(model(p.identity, p.expression, p.pose)), p.log_scale, p.translation)

    nose = torch.as_tensor(mapping.nose, device=targets.device)
    face = ~nose
    if face.sum() < 4 or nose.sum() < 1:
        raise ValueError("reviewed face anchors and nasal correspondences required")
    if ((visible[:, face] > 0).sum(1) < 3).any():
        raise ValueError("insufficient_visible_whole_face_anchors")
    geometry = IdentityOrientationConstraint(model, config.geometry_min_ratio)
    constrained_steps = 0
    history = []
    rollback = False
    checkpoint = None
    baseline_face = None
    for stage, steps in [
        ("alignment", config.alignment_steps),
        ("shape", config.shape_steps),
        ("nose", config.nose_steps if nose_aware else 0),
    ]:
        if not steps:
            continue
        p.identity.requires_grad_(stage != "alignment")
        optimizer = torch.optim.Adam([v for v in p.parameters() if v.requires_grad], lr=config.learning_rate)
        weights = torch.ones(targets.shape[1], device=targets.device)
        if stage == "nose":
            checkpoint = copy.deepcopy(p.state_dict())
            baseline_face = (
                nme(predictions()[:, face], targets[:, face], visible[:, face], normalizer).mean().item()
            )
            weights[nose] = config.nose_weight
        for iteration in range(steps):
            optimizer.zero_grad()
            pred = predictions()
            loss = robust_loss(pred, targets, visible, normalizer, weights)
            loss = (
                loss
                + config.shape_prior * p.identity.square().mean()
                + config.expression_prior * p.expression.square().mean()
            )
            loss = (
                loss
                + config.pose_prior * (p.pose - initial_pose).square().mean()
                + config.camera_prior * (p.log_scale - initial_scale).square().mean()
            )
            loss = loss + config.geometry_barrier_weight * geometry.barrier(p.identity)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite_fit_loss")
            loss.backward()
            if any(v.grad is not None and not torch.isfinite(v.grad).all() for v in p.parameters()):
                raise ValueError("nonfinite_fit_gradient")
            previous_identity = p.identity.detach().clone()
            optimizer.step()
            with torch.no_grad():
                p.identity.clamp_(-config.coefficient_bound, config.coefficient_bound)
                safe_identity, fraction = geometry.constrain(
                    previous_identity, p.identity, config.geometry_backtracking_steps
                )
                p.identity.copy_(safe_identity)
                constrained_steps += fraction < 1.0
                p.expression.clamp_(-config.coefficient_bound, config.coefficient_bound)
                p.pose.clamp_(-torch.pi, torch.pi)
                p.log_scale.copy_(
                    torch.maximum(torch.minimum(p.log_scale, initial_scale + 0.7), initial_scale - 0.7)
                )
            history.append(
                dict(
                    stage=stage,
                    iteration=iteration,
                    loss=float(loss.detach()),
                    identity_step_fraction=fraction,
                )
            )
        if stage == "nose":
            after = nme(predictions()[:, face], targets[:, face], visible[:, face], normalizer).mean().item()
            if after > baseline_face + config.face_nme_budget:
                p.load_state_dict(checkpoint)
                rollback = True
    with torch.no_grad():
        pred = predictions()
        report = dict(
            config=asdict(config),
            loss_history=history,
            nose_rollback=rollback,
            nose_stage_face_nme_before=baseline_face,
            rollback_reason="whole_face_nme_budget" if rollback else None,
            face_nme=nme(pred[:, face], targets[:, face], visible[:, face], normalizer).tolist(),
            nose_nme=nme(pred[:, nose], targets[:, nose], visible[:, nose], normalizer).tolist(),
            shape_norm=float(p.identity.norm()),
            geometry_guard=dict(
                minimum_projected_area_ratio=float(geometry.ratios(p.identity).min()),
                required_ratio=config.geometry_min_ratio,
                constrained_steps=constrained_steps,
                method="identity_basis_barrier_and_backtracking",
            ),
            mm_to_world=None,
            camera_initializer="centered_positive_isotropic_least_squares_v2",
            convergence="fixed_budget_not_certified",
            reference_kind="2d_reprojection",
        )
    return p, report


@torch.no_grad()
def score_holdout(
    model, mapping, identity, *, expression, pose, log_scale, translation, target, visible, normalizer
):
    require_static_surface_mapping(mapping)
    predicted = project(mapping(model(identity.detach(), expression, pose)), log_scale, translation)
    nose = torch.as_tensor(mapping.nose, device=target.device)
    if not torch.isfinite(normalizer).all() or (normalizer <= 0).any():
        raise ValueError("positive holdout normalizer required")

    def measured(mask):
        counts = (visible[:, mask] > 0).sum(-1).cpu().tolist()
        values = nme(predicted[:, mask], target[:, mask], visible[:, mask], normalizer).tolist()
        return [value if count >= 3 else None for value, count in zip(values, counts)]

    return dict(
        minimum_visible_points_per_metric=3,
        face_nme=measured(~nose),
        nose_nme=measured(nose),
        face_visible_counts=(visible[:, ~nose] > 0).sum(-1).cpu().tolist(),
        nose_visible_counts=(visible[:, nose] > 0).sum(-1).cpu().tolist(),
        policy="scoring_only_no_gradients; external nuisance parameters",
        reference_kind="2d_reprojection",
    )
