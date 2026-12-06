"""Experimental photo-derived profile contour; no generated/3D targets.

Semantic seeds and image color refine an observed boundary. This is restricted to
verified profile photographs; clothing/unknown regions are rejected. Never production.
"""

from __future__ import annotations

import cv2
import numpy as np


def extract_profile_contour(rgb, probabilities, box, role):
    if role not in {"right_profile", "left_profile"}:
        raise ValueError("profile_role_required")
    if (
        rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
        or probabilities.shape != (*rgb.shape[:2], 6)
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError("matching_source_rgb_and_semantics_required")
    h, w = rgb.shape[:2]
    x, y, bw, bh = [float(box[k]) for k in ["x", "y", "width", "height"]]
    if bw <= 0 or bh <= 0:
        raise ValueError("positive_detector_box_required")
    yy, xx = np.mgrid[:h, :w]
    roi = (xx >= x - 0.2 * bw) & (xx <= x + 1.2 * bw) & (yy >= y - 0.15 * bh) & (yy <= y + 1.15 * bh)
    skin = probabilities[..., 2] + probabilities[..., 3]
    foreground = np.maximum(skin, probabilities[..., 1])
    mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    mask[(foreground > 0.3) & roi] = cv2.GC_PR_FGD
    mask[(foreground > 0.9) & roi] = cv2.GC_FGD
    mask[
        (probabilities[..., 0] > 0.97)
        | (~roi)
        | (probabilities[..., 4] > 0.5)
        | (probabilities[..., 5] > 0.6)
    ] = cv2.GC_BGD
    if np.count_nonzero(mask == cv2.GC_FGD) < 100:
        raise ValueError("insufficient_profile_skin_seeds")
    cv2.setRNGSeed(20261206)
    cv2.grabCut(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        mask,
        None,
        np.zeros((1, 65)),
        np.zeros((1, 65)),
        2,
        cv2.GC_INIT_WITH_MASK,
    )
    fg = np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD]) & roi
    count, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8))
    if count < 2:
        raise ValueError("no_profile_foreground_component")
    selected = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    fg = labels == selected
    low = max(0, int(y + 0.10 * bh))
    high = min(h, int(y + 0.82 * bh))
    points = []
    for row in range(low, high, 2):
        columns = np.flatnonzero(fg[row])
        if len(columns):
            points.append([float(columns[-1] if role == "right_profile" else columns[0]), float(row)])
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 30:
        raise ValueError("insufficient_profile_boundary")
    # No interpolation of missing anatomy. Only smooth small raster sampling jitter.
    points[:, 0] = cv2.medianBlur(points[:, 0].astype(np.float32).reshape(-1, 1), 5).ravel()
    return (
        points,
        fg.astype(np.uint8),
        dict(
            method="semantic_seeded_source_color_grabcut_leading_profile_boundary",
            role=role,
            source_size=[w, h],
            box=box,
            source_y_band=[low, high],
            production_allowed=False,
            ground_truth_3d=False,
            caveat="photo boundary only; segmentation/ROI errors require manual QA",
        ),
    )


def refine_with_profile_contours(
    model, mapping, base, targets, visible, normalizers, profiles, config, *, steps=60
):
    """Isolated shared-PCA experiment with real photo contour observations.

    Cameras align on the training profiles with identity frozen, then remain fixed.
    Only shared identity changes; original expression/pose/cameras stay bit-identical.
    This is NOT a local vertex residual or a reviewed anatomical ROI.
    """
    import torch

    from .cameras import project
    from .geometry_constraints import IdentityOrientationConstraint
    from .losses import nme, robust_loss
    from .parameters import SubjectParameters
    from .preview_contours import polyline_contour_loss

    if not profiles:
        return base, dict(applied=False, reason="no_training_profile_contours")
    p = SubjectParameters(model, len(targets))
    p.load_state_dict(base.state_dict())
    for value in p.parameters():
        value.requires_grad_(False)
    ridge_names = {
        "nasion",
        "nose_bridge_upper",
        "nose_rhinion",
        "nose_dorsum_lower",
        "nose_supratip",
        "nose_tip_apex",
        "pronasale",
        "columella",
        "subnasale",
    }
    ridge = torch.tensor([name in ridge_names for name in mapping.names], dtype=torch.bool)
    face = torch.tensor(~mapping.nose, dtype=torch.bool)
    base_identity = p.identity.detach().clone()
    with torch.no_grad():
        canonical_base = model(
            base_identity, torch.zeros_like(p.expression[:1]), torch.zeros_like(p.pose[:1])
        )[0]
        before_pred = project(mapping(model(p.identity, p.expression, p.pose)), p.log_scale, p.translation)
        face_before = float(nme(before_pred[:, face], targets[:, face], visible[:, face], normalizers).mean())
        template_points = model.v_template[np.unique(mapping.triangles[mapping.nose].ravel())]
        outside = torch.cdist(model.v_template[None], template_points[None])[0].min(1).values > 0.025
    cameras = []
    for profile in profiles:
        pose = torch.zeros_like(p.pose[:1])
        pose[0, 0, 1] = profile["yaw_prior_deg"] * torch.pi / 180
        with torch.no_grad():
            points = mapping(model(base_identity, torch.zeros_like(p.expression[:1]), pose))[0]
            xy = points[:, :2] * points.new_tensor([1.0, -1.0])
            low, high = xy.min(0).values, xy.max(0).values
            box = profile["box"]
            scale = box["height"] / float(high[1] - low[1])
            initial_translation = (
                points.new_tensor([box["x"] + box["width"] / 2, box["y"] + box["height"] / 2])
                - (low + high) / 2 * scale
            )
        log_scale = torch.nn.Parameter(torch.tensor([np.log(scale)], dtype=torch.float32))
        translation = torch.nn.Parameter(initial_translation[None].clone())
        initial_log = log_scale.detach().clone()
        initial_t = translation.detach().clone()
        line = torch.tensor(profile["points"], dtype=torch.float32)
        optimizer = torch.optim.Adam([log_scale, translation], lr=0.01)
        for _ in range(60):
            optimizer.zero_grad()
            projected = project(points[None, ridge], log_scale, translation)[0]
            loss = (
                polyline_contour_loss(projected, line, box["height"])
                + 0.001 * (log_scale - initial_log).square().mean()
                + 0.03 * (translation - initial_t).square().mean()
            )
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                log_scale.clamp_(initial_log - 0.25, initial_log + 0.25)
        cameras.append(
            dict(
                pose=pose,
                log_scale=log_scale.detach(),
                translation=translation.detach(),
                line=line,
                normalizer=box["height"],
                role=profile["role"],
                image_sha256=profile["image_sha256"],
            )
        )

    def contour_loss(identity):
        terms = []
        for camera in cameras:
            points = mapping(model(identity, torch.zeros_like(p.expression[:1]), camera["pose"]))
            points = project(points[:, ridge], camera["log_scale"], camera["translation"])[0]
            terms.append(polyline_contour_loss(points, camera["line"], camera["normalizer"]))
        return torch.stack(terms).mean()

    baseline_contour = float(contour_loss(base_identity).detach())
    p.identity.requires_grad_(True)
    constraint = IdentityOrientationConstraint(model, config.geometry_min_ratio)
    optimizer = torch.optim.Adam([p.identity], lr=0.012)
    for _ in range(steps):
        optimizer.zero_grad()
        pred = project(mapping(model(p.identity, p.expression, p.pose)), p.log_scale, p.translation)
        canonical = model(p.identity, torch.zeros_like(p.expression[:1]), torch.zeros_like(p.pose[:1]))[0]
        loss = (
            robust_loss(pred, targets, visible, normalizers, torch.ones(targets.shape[1]))
            + 0.5 * contour_loss(p.identity)
            + 0.003 * (p.identity - base_identity).square().mean()
            + 25.0 * (canonical[outside] - canonical_base[outside]).square().mean()
            + config.geometry_barrier_weight * constraint.barrier(p.identity)
        )
        if not torch.isfinite(loss):
            return base, dict(applied=False, reason="nonfinite_profile_contour_fit")
        loss.backward()
        previous = p.identity.detach().clone()
        optimizer.step()
        with torch.no_grad():
            p.identity.clamp_(-config.coefficient_bound, config.coefficient_bound)
            safe, _ = constraint.constrain(previous, p.identity, config.geometry_backtracking_steps)
            p.identity.copy_(safe)
    proposed = p.identity.detach().clone()
    fraction = 1.0
    with torch.no_grad():
        for _ in range(12):
            p.identity.copy_(base_identity + fraction * (proposed - base_identity))
            pred = project(mapping(model(p.identity, p.expression, p.pose)), p.log_scale, p.translation)
            after = float(nme(pred[:, face], targets[:, face], visible[:, face], normalizers).mean())
            if after <= face_before * 1.02 + 1e-8:
                break
            fraction *= 0.5
        else:
            return base, dict(applied=False, reason="non_nasal_training_regression")
    return p, dict(
        applied=True,
        method="photo_contour_constrained_shared_PCA_not_local_offsets",
        steps=steps,
        training_profiles=[dict(role=c["role"], image_sha256=c["image_sha256"]) for c in cameras],
        face_nme_before=face_before,
        face_nme_after=after,
        identity_step_fraction=fraction,
        contour_loss_before=baseline_contour,
        contour_loss_after=float(contour_loss(p.identity).detach()),
        production_allowed=False,
        ground_truth_3d=False,
    )
