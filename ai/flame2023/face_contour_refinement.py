"""Isolated experimental non-nasal 2D facial silhouette/contour refinement for FLAME preview.

Uses reliable photo-space face-skin boundaries (excluding hair, clothes, background, ears,
and the nasal profile) to constrain cheek, jaw, chin, and temple shape while explicitly
preserving the baseline nasal geometry and keeping all production gates untouched.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .cameras import project
from .geometry_constraints import IdentityOrientationConstraint
from .losses import nme, robust_loss
from .parameters import SubjectParameters
from .preview_segmentation import (
    IDX_BACKGROUND,
    IDX_BODY_SKIN,
    IDX_CLOTHES,
    IDX_FACE_SKIN,
    IDX_HAIR,
    IDX_OTHERS,
    SURFACE_REGION_FACE,
)

# MediaPipe FaceMesh oval indices (outer facial contour).
FACE_OVAL_INDICES = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)
NOSE_EXCLUDE_INDICES = (168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 129, 358)
CONTOUR_REGIONS = ("forehead_temple", "cheek", "jaw", "chin")


@dataclass
class ContourBoundaryObservation:
    points_norm: np.ndarray  # (N, 2) in isotropic xy_norm coordinates
    weights: np.ndarray      # (N,) confidence in (0, 1]
    regions: list[str]       # len N, each in CONTOUR_REGIONS
    center_norm: np.ndarray  # (2,) face center in isotropic xy_norm coordinates
    view_confidence: float


def _dilate_max(arr: np.ndarray, ksize: int) -> np.ndarray:
    if ksize <= 1:
        return arr
    kernel = np.ones((ksize, ksize), dtype=np.uint8)
    return cv2.dilate(arr.astype(np.float32), kernel)


def _point_to_polyline_dist(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    a = poly[:-1]
    seg = poly[1:] - a
    len2 = np.maximum((seg * seg).sum(axis=1), 1e-12)
    diff = points[:, None, :] - a[None, :, :]
    t = np.clip((diff * seg[None, :, :]).sum(axis=2) / len2[None, :], 0.0, 1.0)
    proj = a[None, :, :] + t[:, :, None] * seg[None, :, :]
    return np.linalg.norm(points[:, None, :] - proj, axis=2).min(axis=1)


def extract_reliable_face_boundary(
    image_shape: tuple[int, int] | tuple[int, int, int],
    mp_landmarks: np.ndarray,
    selfie_probs: np.ndarray,
    *,
    yaw_deg: float,
    normalizer: float,
    norm_extent: float,
    max_points: int = 160,
) -> ContourBoundaryObservation | None:
    """Extract reliable non-nasal facial skin boundary points from one photo view."""
    h, w = int(image_shape[0]), int(image_shape[1])
    pts = np.asarray(mp_landmarks, dtype=np.float32)[:, :2]
    probs = np.asarray(selfie_probs, dtype=np.float32)
    if h <= 0 or w <= 0 or len(pts) < 468 or probs.shape[:2] != (h, w) or probs.shape[2] < 6:
        return None
    iod_px = float(normalizer) * float(norm_extent)
    if not np.isfinite(iod_px) or iod_px <= 4.0:
        return None

    face_skin = probs[..., IDX_FACE_SKIN]
    body_skin = probs[..., IDX_BODY_SKIN]
    hair = probs[..., IDX_HAIR]
    bad = probs[..., IDX_BACKGROUND] + probs[..., IDX_CLOTHES] + probs[..., IDX_OTHERS]

    skin_bin = ((face_skin >= 0.50) & (bad < 0.45)).astype(np.uint8)
    k3 = np.ones((3, 3), dtype=np.uint8)
    skin_bin = cv2.morphologyEx(skin_bin, cv2.MORPH_CLOSE, k3)
    skin_bin = cv2.morphologyEx(skin_bin, cv2.MORPH_OPEN, k3)
    n_comp, labels = cv2.connectedComponents(skin_bin)
    if n_comp <= 1:
        return None
    nose_xy = np.rint(pts[4]).astype(int)
    nx = int(np.clip(nose_xy[0], 0, w - 1))
    ny = int(np.clip(nose_xy[1], 0, h - 1))
    target_label = int(labels[ny, nx])
    if target_label <= 0:
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        target_label = int(np.argmax(counts))
        if counts[target_label] == 0:
            return None
    fg = (labels == target_label).astype(np.uint8)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    main_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(main_contour) < 0.25 * iod_px * iod_px:
        return None
    xy_px = main_contour[:, 0, :].astype(np.float32)

    hair_near = _dilate_max(hair, 7)
    clothes_near = _dilate_max(probs[..., IDX_CLOTHES], 7)
    others_near = _dilate_max(probs[..., IDX_OTHERS], 7)
    body_near = _dilate_max(body_skin, 9)
    ix = np.clip(np.rint(xy_px[:, 0]).astype(int), 0, w - 1)
    iy = np.clip(np.rint(xy_px[:, 1]).astype(int), 0, h - 1)

    y_brow = float(min(pts[105, 1], pts[334, 1], pts[70, 1], pts[300, 1]))
    y_chin = float(pts[152, 1])
    y_nose_base = float(pts[2, 1])
    y_mouth = float(0.5 * (pts[13, 1] + pts[14, 1]))
    y_nasion = float(pts[168, 1])

    keep = np.ones(len(xy_px), dtype=bool)
    keep &= hair_near[iy, ix] <= 0.25
    keep &= clothes_near[iy, ix] <= 0.20
    keep &= others_near[iy, ix] <= 0.25
    keep &= face_skin[iy, ix] >= 0.40

    # Near-side face/neck junction on oblique views is a skin-on-skin boundary, not a 3D silhouette.
    # On front view, restrict to lateral cheek/jaw/temple silhouette (chin height is constrained by chin landmarks).
    if abs(yaw_deg) >= 18.0:
        near_side = (xy_px[:, 0] < pts[4, 0]) if yaw_deg > 0 else (xy_px[:, 0] > pts[4, 0])
        keep &= ~(near_side & (body_near[iy, ix] > 0.12))
    else:
        keep &= body_near[iy, ix] <= np.maximum(face_skin[iy, ix], 0.35)
        keep &= xy_px[:, 1] <= (y_mouth + 0.35 * iod_px)

    keep &= xy_px[:, 1] >= (y_brow - 0.24 * iod_px)
    keep &= xy_px[:, 1] <= (y_chin + 0.08 * iod_px)

    oval_poly = np.vstack([pts[list(FACE_OVAL_INDICES)], pts[FACE_OVAL_INDICES[0]]])
    oval_dist = _point_to_polyline_dist(xy_px, oval_poly)
    keep &= oval_dist <= 0.42 * iod_px

    # On oblique views, exclude the near-side ear (posterior to tragus) and the far-side nasal profile.
    center_px = pts[list(FACE_OVAL_INDICES)].mean(axis=0)
    if yaw_deg >= 18.0:
        # Right 45°: subject's right side is on image left (smaller x); near ear is left of tragus 234.
        tragus_x = float(pts[234, 0])
        keep &= xy_px[:, 0] >= (tragus_x + 0.04 * iod_px)
    elif yaw_deg <= -18.0:
        # Left 45°: subject's left side is on image right (larger x); near ear is right of tragus 454.
        tragus_x = float(pts[454, 0])
        keep &= xy_px[:, 0] <= (tragus_x - 0.04 * iod_px)

    if abs(yaw_deg) >= 15.0:
        nose_pts = pts[list(NOSE_EXCLUDE_INDICES)]
        nose_dist = np.linalg.norm(xy_px[:, None, :] - nose_pts[None, :, :], axis=2).min(axis=1)
        keep &= nose_dist >= 0.24 * iod_px
        # Also exclude points between nasion and subnasale on the nasal-facing side of the face.
        in_nose_y = (xy_px[:, 1] >= y_nasion - 0.05 * iod_px) & (xy_px[:, 1] <= y_nose_base + 0.08 * iod_px)
        if yaw_deg > 0:
            keep &= ~(in_nose_y & (xy_px[:, 0] >= pts[4, 0] - 0.35 * iod_px))
        else:
            keep &= ~(in_nose_y & (xy_px[:, 0] <= pts[4, 0] + 0.35 * iod_px))

    xy_kept = xy_px[keep]
    if len(xy_kept) < 16:
        return None
    ix_k = ix[keep]
    iy_k = iy[keep]
    conf = np.clip(
        face_skin[iy_k, ix_k] * (1.0 - np.maximum(hair_near[iy_k, ix_k], bad[iy_k, ix_k])),
        0.15,
        1.0,
    ).astype(np.float32)

    if len(xy_kept) > max_points:
        pick = np.linspace(0, len(xy_kept) - 1, max_points, dtype=int)
        xy_kept = xy_kept[pick]
        conf = conf[pick]

    regions: list[str] = []
    chin_half_w = 0.42 * iod_px
    for x_p, y_p in xy_kept:
        if y_p < y_nasion + 0.15 * iod_px:
            regions.append("forehead_temple")
        elif y_p < y_nose_base + 0.12 * iod_px:
            regions.append("cheek")
        elif y_p >= y_mouth + 0.10 * iod_px and abs(float(x_p) - float(pts[152, 0])) <= chin_half_w:
            regions.append("chin")
        else:
            regions.append("jaw")

    yaw_factor = 1.0 if abs(yaw_deg) < 12.0 else (0.85 if abs(yaw_deg) < 55.0 else 0.55)
    return ContourBoundaryObservation(
        points_norm=(xy_kept / float(norm_extent)).astype(np.float32),
        weights=conf,
        regions=regions,
        center_norm=(center_px / float(norm_extent)).astype(np.float32),
        view_confidence=yaw_factor,
    )


def build_non_nasal_contour_candidates(
    v_template: np.ndarray,
    faces: np.ndarray,
    face_regions: np.ndarray,
    mapping,
) -> dict:
    """Precompute FLAME non-nasal face silhouette edges and protected nasal vertices."""
    v = np.asarray(v_template, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    regions = np.asarray(face_regions, dtype=np.int32)
    n_verts = len(v)

    # Build vertex adjacency and mark nasal vertices (3-ring around mapped nasal points + template nose box).
    adj: list[set[int]] = [set() for _ in range(n_verts)]
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi, tri in enumerate(f):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            adj[a].add(b)
            adj[b].add(a)
            key = (int(a), int(b)) if a < b else (int(b), int(a))
            edge_faces.setdefault(key, []).append(fi)

    nose_seed = set(np.asarray(mapping.triangles[mapping.nose]).ravel().tolist())
    # Expand 3 rings around mapped nasal vertices to protect the entire nasal dorsum/tip/alae.
    frontier = set(nose_seed)
    nose_verts = set(nose_seed)
    for _ in range(3):
        nxt = set()
        for vid in frontier:
            nxt.update(adj[vid])
        nxt -= nose_verts
        nose_verts.update(nxt)
        frontier = nxt
    box_nose = (
        (np.abs(v[:, 0]) < 0.028)
        & (v[:, 1] > -0.025)
        & (v[:, 1] < 0.032)
        & (v[:, 2] > 0.042)
    )
    nose_verts.update(int(i) for i in np.flatnonzero(box_nose))
    nose_mask = np.zeros(n_verts, dtype=bool)
    nose_mask[sorted(nose_verts)] = True

    # Exclude eye-socket / eyelid contour vertices so orbital creases never match outer face contours.
    eye_indices = [
        i for i, row in enumerate(mapping.document.get("points", [])) if row.get("region") == "eye"
    ]
    eye_seed = set(np.asarray(mapping.triangles[eye_indices]).ravel().tolist()) if eye_indices else set()
    eye_frontier = set(eye_seed)
    eye_verts = set(eye_seed)
    for _ in range(4):
        nxt = set()
        for vid in eye_frontier:
            nxt.update(adj[vid])
        nxt -= eye_verts
        eye_verts.update(nxt)
        eye_frontier = nxt
    eye_mask = np.zeros(n_verts, dtype=bool)
    if eye_verts:
        eye_mask[sorted(eye_verts)] = True
    # Also exclude central-face interior orbital region on template.
    eye_mask |= (
        (np.abs(v[:, 0]) > 0.008)
        & (np.abs(v[:, 0]) < 0.064)
        & (v[:, 1] > -0.008)
        & (v[:, 1] < 0.036)
        & (v[:, 2] > 0.020)
    )

    # Exclude eyeball components and internal mouth/nostril cavity faces.
    parent = list(range(n_verts))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edge_faces:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    comp_sizes: dict[int, int] = {}
    for i in range(n_verts):
        r = find(i)
        comp_sizes[r] = comp_sizes.get(r, 0) + 1
    main_comp = max(comp_sizes, key=comp_sizes.__getitem__)
    main_vert = np.array([find(i) == main_comp for i in range(n_verts)], dtype=bool)

    tri_centers = v[f].mean(axis=1)
    edge1 = v[f[:, 1]] - v[f[:, 0]]
    edge2 = v[f[:, 2]] - v[f[:, 0]]
    fn = np.cross(edge1, edge2)
    fn_norm = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    mouth_cavity = (
        (np.abs(tri_centers[:, 0]) < 0.036)
        & (tri_centers[:, 1] > -0.056)
        & (tri_centers[:, 1] < -0.025)
        & ((tri_centers[:, 2] < 0.044) | (fn_norm[:, 2] < 0.15))
    )
    valid_face = (regions == SURFACE_REGION_FACE) & main_vert[f].all(axis=1) & (~mouth_cavity)
    # Exclude forehead hairline edge sawtooths and jaw-neck edge sawtooths.
    valid_face &= (tri_centers[:, 1] <= 0.066)

    edges = []
    adj_f0 = []
    adj_f1 = []
    for (a, b), flist in edge_faces.items():
        if len(flist) != 2:
            continue
        f0, f1 = flist
        if not (valid_face[f0] and valid_face[f1]):
            continue
        if nose_mask[a] or nose_mask[b] or eye_mask[a] or eye_mask[b]:
            continue
        edges.append((a, b))
        adj_f0.append(f0)
        adj_f1.append(f1)

    return dict(
        nose_verts=np.flatnonzero(nose_mask).astype(np.int64),
        edges=np.asarray(edges, dtype=np.int64),
        edge_f0=np.asarray(adj_f0, dtype=np.int64),
        edge_f1=np.asarray(adj_f1, dtype=np.int64),
    )


@torch.no_grad()
def extract_view_contour_vertices(
    vertices_view: np.ndarray,
    faces: np.ndarray,
    candidates: dict,
    proj_xy: np.ndarray,
    obs: ContourBoundaryObservation,
    normalizer: float,
) -> np.ndarray:
    """Select view-specific non-nasal occluding contour vertices matching reliable observed sectors."""
    v = np.asarray(vertices_view, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    e1 = v[f[:, 1]] - v[f[:, 0]]
    e2 = v[f[:, 2]] - v[f[:, 0]]
    nz = np.cross(e1, e2)[:, 2]
    f0 = candidates["edge_f0"]
    f1 = candidates["edge_f1"]
    sil_mask = (nz[f0] * nz[f1]) <= 0.0
    if not sil_mask.any():
        return np.empty(0, dtype=np.int64)
    verts = np.unique(candidates["edges"][sil_mask].ravel())
    if len(verts) == 0:
        return verts

    p_cand = proj_xy[verts]
    # Keep only contour vertices whose outward direction and location correspond to a reliable observed sector.
    dmat = np.linalg.norm(p_cand[:, None, :] - obs.points_norm[None, :, :], axis=2)
    nn_idx = np.argmin(dmat, axis=1)
    nn_dist = dmat[np.arange(len(verts)), nn_idx]

    u_cand = p_cand - obs.center_norm[None, :]
    u_cand /= np.maximum(np.linalg.norm(u_cand, axis=1, keepdims=True), 1e-8)
    u_obs = obs.points_norm[nn_idx] - obs.center_norm[None, :]
    u_obs /= np.maximum(np.linalg.norm(u_obs, axis=1, keepdims=True), 1e-8)
    dir_ok = (u_cand * u_obs).sum(axis=1) > 0.45

    # Also drop far-interior points (e.g., nasolabial/lip creases far inside the face oval).
    r_cand = np.linalg.norm(p_cand - obs.center_norm[None, :], axis=1)
    r_obs = np.linalg.norm(obs.points_norm[nn_idx] - obs.center_norm[None, :], axis=1)
    radial_ok = r_cand >= 0.72 * r_obs

    keep = dir_ok & radial_ok & (nn_dist <= 0.55 * float(normalizer))
    return verts[keep]


def _charbonnier(dist2: torch.Tensor, delta: float) -> torch.Tensor:
    return (delta**2) * (torch.sqrt(1.0 + dist2 / (delta**2)) - 1.0)


def measure_contour_errors(
    model,
    params: SubjectParameters,
    candidates: dict,
    boundary_obs: list[ContourBoundaryObservation | None],
    normalizer: torch.Tensor,
    norm_extents: list[float],
    proj_fn,
) -> dict:
    """Measure per-view and regional contour alignment error (IOD-normalized and pixels)."""
    faces_np = model.faces.detach().cpu().numpy()
    per_view = {}
    region_dists: dict[str, list[float]] = {r: [] for r in CONTOUR_REGIONS}
    with torch.no_grad():
        posed = model(params.identity, params.expression, params.pose)
        proj_all = proj_fn(posed, params).cpu().numpy()
        posed_np = posed.cpu().numpy()

    for vi, obs in enumerate(boundary_obs):
        if obs is None:
            continue
        norm_val = float(normalizer[vi].item())
        extent = float(norm_extents[vi])
        verts = extract_view_contour_vertices(posed_np[vi], faces_np, candidates, proj_all[vi], obs, norm_val)
        if len(verts) < 4:
            continue
        p_mod = proj_all[vi, verts]
        dmat = np.linalg.norm(obs.points_norm[:, None, :] - p_mod[None, :, :], axis=2)
        o2m = dmat.min(axis=1) / norm_val
        m2o = dmat.min(axis=0) / norm_val
        sym_iod = 0.5 * (float(np.average(o2m, weights=obs.weights)) + float(np.mean(m2o)))
        sym_px = sym_iod * norm_val * extent
        per_reg = {}
        for reg in CONTOUR_REGIONS:
            sel = np.array([r == reg for r in obs.regions], dtype=bool)
            if sel.any():
                val = float(np.average(o2m[sel], weights=obs.weights[sel]))
                per_reg[reg] = round(val, 5)
                region_dists[reg].extend(o2m[sel].tolist())
            else:
                per_reg[reg] = None
        per_view[vi] = dict(
            symmetric_iod=round(sym_iod, 5),
            symmetric_px=round(sym_px, 2),
            o2m_iod=round(float(np.average(o2m, weights=obs.weights)), 5),
            m2o_iod=round(float(np.mean(m2o)), 5),
            model_contour_verts=int(len(verts)),
            obs_points=int(len(obs.points_norm)),
            regions_iod=per_reg,
        )

    regional_summary = {
        reg: (round(float(np.mean(vals)), 5) if vals else None)
        for reg, vals in region_dists.items()
    }
    mean_sym_iod = float(np.mean([v["symmetric_iod"] for v in per_view.values()])) if per_view else None
    mean_sym_px = float(np.mean([v["symmetric_px"] for v in per_view.values()])) if per_view else None
    return dict(
        mean_symmetric_iod=round(mean_sym_iod, 5) if mean_sym_iod is not None else None,
        mean_symmetric_px=round(mean_sym_px, 2) if mean_sym_px is not None else None,
        regional_iod=regional_summary,
        per_view_index=per_view,
    )


def refine_non_nasal_contours(
    model,
    mapping,
    params_base: SubjectParameters,
    targets: torch.Tensor,
    visible: torch.Tensor,
    normalizer: torch.Tensor,
    boundary_obs: list[ContourBoundaryObservation | None],
    norm_extents: list[float],
    candidates: dict,
    config,
    *,
    steps: int = 100,
    lr: float = 0.008,
    contour_weight: float = 0.25,
    nose_preserve_weight: float = 15.0,
    jaw_twist_weight: float = 0.015,
    delta: float = 0.02,
    proj_fn=None,
    freeze_nuisance: bool = False,
) -> tuple[SubjectParameters, dict]:
    """Refine non-nasal FLAME identity contours with explicit nasal preservation."""
    if proj_fn is None:
        def proj_fn(pts, prms):
            return project(pts, prms.log_scale, prms.translation)

    p = copy.deepcopy(params_base)
    valid_views = [vi for vi, obs in enumerate(boundary_obs) if obs is not None]
    if not valid_views or steps <= 0 or contour_weight <= 0:
        return p, dict(enabled=False, applied=False, reason="no_reliable_contour_observations")

    device = targets.device
    nose_mask = torch.as_tensor(mapping.nose, device=device)
    face_mask = ~nose_mask
    nose_verts_t = torch.as_tensor(candidates["nose_verts"], dtype=torch.long, device=device)
    faces_np = model.faces.detach().cpu().numpy()

    before_metrics = measure_contour_errors(model, params_base, candidates, boundary_obs, normalizer, norm_extents, proj_fn)
    with torch.no_grad():
        pred_base = proj_fn(mapping(model(params_base.identity, params_base.expression, params_base.pose)), params_base)
        nose_nme_before = nme(pred_base[:, nose_mask], targets[:, nose_mask], visible[:, nose_mask], normalizer).mean().item()
        face_nme_before = nme(pred_base[:, face_mask], targets[:, face_mask], visible[:, face_mask], normalizer).mean().item()
        v_base_nose = model.neutral_identity(params_base.identity)[nose_verts_t].detach()
        nose_span = max(float((v_base_nose.max(0).values - v_base_nose.min(0).values).norm().item()), 1e-3)
        initial_pose = params_base.pose.detach().clone()
        initial_scale = params_base.log_scale.detach().clone()

    obs_tensors = {}
    for vi in valid_views:
        obs = boundary_obs[vi]
        assert obs is not None
        obs_tensors[vi] = (
            torch.as_tensor(obs.points_norm, dtype=torch.float32, device=device).detach(),
            torch.as_tensor(obs.weights, dtype=torch.float32, device=device).detach(),
            float(obs.view_confidence),
        )

    torch.manual_seed(config.seed)
    p.identity.requires_grad_(True)
    p.expression.requires_grad_(not freeze_nuisance)
    p.pose.requires_grad_(not freeze_nuisance)
    p.log_scale.requires_grad_(not freeze_nuisance)
    p.translation.requires_grad_(not freeze_nuisance)

    optimizer = torch.optim.Adam([v for v in p.parameters() if v.requires_grad], lr=lr)
    lm_weights = torch.ones(targets.shape[1], device=device)
    for li, name in enumerate(mapping.names):
        if nose_mask[li]:
            lm_weights[li] = 6.0
        elif name.startswith(("eye_", "mouth_", "lip_")):
            lm_weights[li] = 1.5
    if freeze_nuisance:
        lm_weights[face_mask] *= 4.0
    geometry = IdentityOrientationConstraint(model, config.geometry_min_ratio)

    contour_vert_cache: dict[int, torch.Tensor] = {}
    constrained_steps = 0
    for it in range(steps):
        optimizer.zero_grad()
        posed = model(p.identity, p.expression, p.pose)
        proj_all = proj_fn(posed, p)
        if it % 5 == 0:
            with torch.no_grad():
                posed_np = posed.detach().cpu().numpy()
                proj_np = proj_all.detach().cpu().numpy()
                for vi in valid_views:
                    obs = boundary_obs[vi]
                    assert obs is not None
                    idx = extract_view_contour_vertices(
                        posed_np[vi], faces_np, candidates, proj_np[vi], obs, float(normalizer[vi].item())
                    )
                    contour_vert_cache[vi] = torch.as_tensor(idx, dtype=torch.long, device=device)

        pred_lm = proj_fn(mapping(posed), p)
        loss = robust_loss(pred_lm, targets, visible, normalizer, lm_weights)

        c_losses = []
        for vi in valid_views:
            idx_t = contour_vert_cache.get(vi)
            if idx_t is None or len(idx_t) < 4:
                continue
            obs_pts, obs_w, v_conf = obs_tensors[vi]
            p_mod = proj_all[vi, idx_t]
            scale_2 = normalizer[vi].square()
            d2 = ((p_mod[:, None, :] - obs_pts[None, :, :]).square().sum(-1)) / scale_2
            # Cap correspondences at 0.5 * IOD so outliers cannot drag the face.
            m2o_d2 = d2.min(dim=1).values
            m2o_mask = (m2o_d2 <= 0.25).float()
            l_m2o = (_charbonnier(m2o_d2, delta) * m2o_mask).sum() / torch.clamp(m2o_mask.sum(), min=1.0)
            o2m_d2 = d2.min(dim=0).values
            o2m_w = obs_w * (o2m_d2 <= 0.25).float()
            l_o2m = (_charbonnier(o2m_d2, delta) * o2m_w).sum() / torch.clamp(o2m_w.sum(), min=1e-6)
            c_losses.append(v_conf * 0.5 * (l_m2o + l_o2m))
        if c_losses:
            loss = loss + contour_weight * torch.stack(c_losses).mean()

        v_canon_nose = model.neutral_identity(p.identity)[nose_verts_t]
        nose_drift_loss = (v_canon_nose - v_base_nose).square().mean() / (nose_span**2)
        loss = loss + nose_preserve_weight * nose_drift_loss

        # Gently regularize jaw joint yaw/roll twisting without overwhelming landmark gradients.
        if p.pose.shape[1] >= 3:
            loss = loss + jaw_twist_weight * p.pose[:, 2, 1:].square().mean() + 0.003 * p.pose[:, 2, 0].square().mean()

        loss = (
            loss
            + config.shape_prior * p.identity.square().mean()
            + max(float(config.expression_prior), 0.01) * p.expression.square().mean()
            + config.pose_prior * (p.pose - initial_pose).square().mean()
            + config.camera_prior * (p.log_scale - initial_scale).square().mean()
            + config.geometry_barrier_weight * geometry.barrier(p.identity)
        )
        if not torch.isfinite(loss):
            raise ValueError("nonfinite_contour_refine_loss")
        loss.backward()
        if any(v.grad is not None and not torch.isfinite(v.grad).all() for v in p.parameters()):
            raise ValueError("nonfinite_contour_refine_gradient")
        prev_id = p.identity.detach().clone()
        optimizer.step()
        with torch.no_grad():
            p.identity.clamp_(-config.coefficient_bound, config.coefficient_bound)
            safe_id, frac = geometry.constrain(prev_id, p.identity, config.geometry_backtracking_steps)
            p.identity.copy_(safe_id)
            constrained_steps += frac < 1.0
            p.expression.clamp_(-config.coefficient_bound, config.coefficient_bound)
            p.pose.clamp_(-torch.pi, torch.pi)
            p.log_scale.copy_(
                torch.maximum(torch.minimum(p.log_scale, initial_scale + 0.7), initial_scale - 0.7)
            )

    after_metrics = measure_contour_errors(model, p, candidates, boundary_obs, normalizer, norm_extents, proj_fn)
    with torch.no_grad():
        pred_after = proj_fn(mapping(model(p.identity, p.expression, p.pose)), p)
        nose_nme_after = nme(pred_after[:, nose_mask], targets[:, nose_mask], visible[:, nose_mask], normalizer).mean().item()
        face_nme_after = nme(pred_after[:, face_mask], targets[:, face_mask], visible[:, face_mask], normalizer).mean().item()
        v_after_nose = model.neutral_identity(p.identity)[nose_verts_t]
        nose_drift = (v_after_nose - v_base_nose).norm(dim=-1)
        nose_mean_drift_rel = float(nose_drift.mean().item() / nose_span)
        nose_max_drift_rel = float(nose_drift.max().item() / nose_span)
        nasal_projection_drift_px = (
            (pred_after[:, nose_mask] - pred_base[:, nose_mask]).norm(dim=-1)
            * torch.as_tensor(norm_extents, device=device)[:, None]
        ).max().item()

    nose_rel_change_pct = ((nose_nme_after - nose_nme_before) / max(nose_nme_before, 1e-8)) * 100.0
    report = dict(
        enabled=True,
        applied=True,
        steps=int(steps),
        nuisance_variables_frozen=freeze_nuisance,
        contour_weight=float(contour_weight),
        nose_preserve_weight=float(nose_preserve_weight),
        jaw_twist_weight=float(jaw_twist_weight),
        views_with_contours=[int(vi) for vi in valid_views],
        before_contour=before_metrics,
        after_contour=after_metrics,
        nose_nme_before=round(float(nose_nme_before), 6),
        nose_nme_after=round(float(nose_nme_after), 6),
        nose_nme_relative_change_pct=round(float(nose_rel_change_pct), 3),
        face_nme_before=round(float(face_nme_before), 6),
        face_nme_after=round(float(face_nme_after), 6),
        nose_canon_mean_drift_rel=round(nose_mean_drift_rel, 5),
        nose_canon_max_drift_rel=round(nose_max_drift_rel, 5),
        nose_projection_max_drift_working_px=round(float(nasal_projection_drift_px), 5),
        constrained_steps=int(constrained_steps),
        shape_norm_before=round(float(params_base.identity.norm().item()), 5),
        shape_norm_after=round(float(p.identity.norm().item()), 5),
    )
    return p, report
