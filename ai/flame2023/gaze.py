"""Pose-only iris registration; default requires separate reviewed gaze correspondence."""

import math

import torch

from .cameras import project
from .losses import robust_loss


def gaze_rows(model, mapping, *, allow_unverified=False):
    document = mapping.document
    if not allow_unverified and (
        mapping.experimental_unverified
        or document.get("gaze_review_status") != "approved"
        or not document.get("gaze_reviewer")
    ):
        raise ValueError("gaze_correspondence_review_required")
    rows = [i for i, row in enumerate(document["points"]) if row.get("region") == "gaze"]
    if len(rows) != 2:
        raise ValueError("two gaze correspondences required")
    joints = []
    for i in rows:
        joint = document["points"][i].get("joint_index")
        if type(joint) is not int or not 0 < joint < len(model.parents):
            raise ValueError("gaze joint index invalid")
        triangle = torch.as_tensor(mapping.triangles[i], dtype=torch.long, device=model.weights.device)
        if not torch.all(model.weights[triangle, joint] > 0.999):
            raise ValueError("gaze correspondence must lie on its rigid joint component")
        joints.append(joint)
    if len(set(joints)) != 2:
        raise ValueError("independent gaze joints required")
    return rows, joints


def refine_gaze(
    model,
    mapping,
    parameters,
    targets,
    visible,
    normalizer,
    *,
    allow_unverified=False,
    steps=120,
    learning_rate=0.03,
    max_angle_deg=55.0,
    prior=1e-5,
):
    """Return a new pose; identity/expression/camera/non-gaze pose remain fixed.

    Iris centers constrain pitch/yaw only. Roll is intentionally unchanged. Hidden
    gaze slots remain bit-identical; no target visibility is inferred here.
    """
    rows, joints = gaze_rows(model, mapping, allow_unverified=allow_unverified)
    if type(steps) is not int or steps < 1:
        raise ValueError("positive gaze step budget required")
    if any(
        isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
        for x in (learning_rate, max_angle_deg, prior)
    ) or not (learning_rate > 0 and 0 < max_angle_deg < 85 and prior >= 0):
        raise ValueError("invalid gaze optimization configuration")
    count = len(parameters.expression)
    if targets.shape != (count, 2, 2) or not torch.isfinite(targets).all():
        raise ValueError("finite [views,2,2] iris targets required")
    if (
        visible.shape != (count, 2)
        or not torch.isfinite(visible).all()
        or (visible < 0).any()
        or (visible > 1).any()
        or visible.sum() <= 0
    ):
        raise ValueError("explicit nonempty iris visibility required")
    if normalizer.shape != (count,) or not torch.isfinite(normalizer).all() or (normalizer <= 0).any():
        raise ValueError("positive per-view iris normalizer required")
    pose = parameters.pose.detach().clone()
    base = pose[:, joints].clone()
    limit = math.radians(max_angle_deg)
    if not torch.isfinite(base).all() or (base.norm(dim=-1) > limit).any():
        raise ValueError("initial gaze outside angular bound")
    identity, expression, scale, translation = [
        a.detach()
        for a in (parameters.identity, parameters.expression, parameters.log_scale, parameters.translation)
    ]
    targets, visible, normalizer = [a.detach() for a in (targets, visible, normalizer)]
    angles = torch.nn.Parameter(base[..., :2].clone())
    active = visible > 0
    budget = torch.sqrt(torch.clamp(limit**2 - base[..., 2].square(), min=0))

    def pose_with_angles():
        result = pose.clone()
        for slot, joint in enumerate(joints):
            result[:, joint, :2] = angles[:, slot]
        return result

    def prediction():
        vertices = model(identity, expression, pose_with_angles())
        return project(mapping(vertices)[:, rows], scale, translation)

    def data_loss():
        return robust_loss(prediction(), targets, visible, normalizer, torch.ones(2, device=targets.device))

    optimizer = torch.optim.Adam([angles], lr=learning_rate)
    with torch.no_grad():
        before = torch.linalg.vector_norm(prediction() - targets, dim=-1)
        best_loss = float(data_loss())
    initial_loss = best_loss
    best = angles.detach().clone()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = data_loss() + prior * (angles - base[..., :2]).square().mean()
        if not torch.isfinite(loss):
            raise ValueError("nonfinite_gaze_loss")
        loss.backward()
        if angles.grad is None or not torch.isfinite(angles.grad).all():
            raise ValueError("nonfinite_gaze_gradient")
        optimizer.step()
        with torch.no_grad():
            norm = angles.norm(dim=-1)
            angles.mul_(torch.minimum(torch.ones_like(norm), budget / norm.clamp_min(1e-12))[..., None])
            angles[~active] = base[..., :2][~active]
            value = float(data_loss())
            if value < best_loss:
                best_loss, best = value, angles.detach().clone()
    with torch.no_grad():
        angles.copy_(best)
        result = pose_with_angles().detach()
        after = torch.linalg.vector_norm(prediction() - targets, dim=-1)
    return result, dict(
        review_status="unverified"
        if mapping.experimental_unverified or document_unreviewed(mapping)
        else "reviewed_correspondence_only",
        production_allowed=False,
        geometry_identity_unchanged=True,
        expression_camera_unchanged=True,
        roll_unchanged=True,
        hidden_gaze_unchanged=True,
        optimized_joint_indices=joints,
        steps=steps,
        max_angle_deg=max_angle_deg,
        initial_data_loss=initial_loss,
        final_data_loss=best_loss,
        iris_error_before_normalized_image=before.cpu().tolist(),
        iris_error_after_normalized_image=after.cpu().tolist(),
        visibility=visible.cpu().tolist(),
        reference_kind="iris_2d_registration_not_3d_truth",
        caveat="Training-view iris registration only; no holdout, likeness or anatomy acceptance",
    )


def document_unreviewed(mapping):
    return mapping.document.get("gaze_review_status") != "approved" or not mapping.document.get(
        "gaze_reviewer"
    )
