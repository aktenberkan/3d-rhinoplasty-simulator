"""Numerical ROI candidates; topology consistency never grants anatomical approval."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree, distance

from geometry.nose_regions import MASK_NAMES, RegionMasks, mesh_arrays, mesh_identity

from .nose_regions import ANATOMY


def reflection_candidates(vertices, centerline_x=0):
    """Nearest-self midline hypothesis plus one-to-one reflected lateral assignment."""
    v = np.asarray(vertices, dtype=float)
    reflected = v.copy()
    reflected[:, 0] = 2 * centerline_x - v[:, 0]
    nearest = cKDTree(v).query(reflected)[1]
    fixed = nearest == np.arange(len(v))
    x = v[:, 0] - centerline_x
    left, right = np.flatnonzero((x > 0) & ~fixed), np.flatnonzero((x < 0) & ~fixed)
    if len(left) != len(right) or np.any((x == 0) & ~fixed):
        raise ValueError("unbalanced reflected topology candidates")
    a, b = linear_sum_assignment(distance.cdist(reflected[left], v[right], "sqeuclidean"))
    pairs = np.column_stack((left[a], right[b]))
    mirror = np.arange(len(v))
    mirror[pairs[:, 0]], mirror[pairs[:, 1]] = pairs[:, 1], pairs[:, 0]
    return mirror, pairs, np.flatnonzero(fixed)


def _oriented_key(face):
    a, b, c = map(int, face)
    return min((a, b, c), (b, c, a), (c, a, b))


def verify_local_mirror(faces, mirror, active):
    """Require reflected, winding-reversed counterparts throughout active vertex stars."""
    keys = {_oriented_key(face) for face in faces}
    selected = faces[np.any(active[faces], axis=1)]
    missing = sum(_oriented_key(mirror[face][::-1]) not in keys for face in selected)
    if missing:
        raise ValueError(f"active support mirror topology mismatch: {missing}/{len(selected)} faces")
    return len(selected)


def _smooth(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def compile_candidates(vertices, faces, raw_weights, landmark_vertices, *, centerline_x=0):
    """Preserve baseline coordinates and emit only UNVERIFIED engineering candidates.

    Gates along the candidate nasion→tip axis and across alare width separate
    tip/bridge/alar supports smoothly. These are reviewable design assumptions,
    not a trained anatomical segmentation or metric calibration.
    """
    v, f = mesh_arrays(vertices, faces)
    if set(raw_weights) != set(MASK_NAMES):
        raise ValueError("five raw masks required")
    raw = {k: np.asarray(a, dtype=float) for k, a in raw_weights.items()}
    if any(
        a.shape != (len(v),) or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)) for a in raw.values()
    ):
        raise ValueError("raw weights must be finite (N,) in [0,1]")
    if not np.isfinite(centerline_x):
        raise ValueError("finite centerline required")
    if any(name not in landmark_vertices for name in ANATOMY):
        raise ValueError("six candidate anatomical references required")
    lm = {name: landmark_vertices[name] for name in ANATOMY}
    if any(
        isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or i < 0 or i >= len(v)
        for i in lm.values()
    ):
        raise ValueError("candidate landmark index invalid")
    if len(set(lm.values())) != len(lm):
        raise ValueError("candidate anatomical references must be distinct")
    mirror, pairs, fixed = reflection_candidates(v, centerline_x)

    def symmetric(a):
        return (a + a[mirror]) * 0.5

    nasion, tip = v[lm["nasion"]], v[lm["pronasale"]]
    axis = tip - nasion
    axis2 = float(axis @ axis)
    halfwidth = float(np.mean(np.abs(v[[lm["alare_left"], lm["alare_right"]], 0] - centerline_x)))
    if axis2 <= 1e-20 or halfwidth <= 1e-10:
        raise ValueError("degenerate candidate reference frame")
    along = symmetric((v - nasion) @ axis / axis2)
    lateral = symmetric(np.abs(v[:, 0] - centerline_x)) / halfwidth
    tip_gate = _smooth((along - 0.70) / 0.25) * (1 - _smooth((lateral - 0.40) / 0.30))
    # Preserve candidate subnasale and alare points, plus reflected counterparts.
    for name in ("subnasale", "alare_left", "alare_right"):
        d = np.linalg.norm(v - v[lm[name]], axis=1)
        tip_gate *= _smooth(np.minimum(d, d[mirror]) / (halfwidth * 0.25))
    bridge_gate = 1 - _smooth((along - 0.45) / 0.20)
    alar = symmetric(raw["alar_left"] + raw["alar_right"]) * _smooth((lateral - 0.70) / 0.30)
    alar[fixed] = 0
    x = v[:, 0] - centerline_x
    weights = {
        "dorsal_hump": symmetric(raw["dorsal_hump"]),
        "tip": symmetric(raw["tip"]) * tip_gate,
        "bridge": symmetric(raw["bridge"]) * bridge_gate,
        "alar_left": np.where(x > 0, alar, 0),
        "alar_right": np.where(x < 0, alar, 0),
    }
    # Sum of non-overlapping left/right raw masks is <= 1; reject overlap inflation.
    if any(np.any(a > 1) for a in weights.values()):
        raise ValueError("compiled mask exceeds unit influence")
    active = np.any(np.stack(list(weights.values())) > 0, axis=0)
    checked_faces = verify_local_mirror(f, mirror, active)
    paired_active = active[pairs].any(axis=1)
    pairs = pairs[paired_active]
    fixed = fixed[active[fixed]]
    vh, th = mesh_identity(v, f)
    masks = RegionMasks(
        v,
        f,
        weights,
        pivot=v[lm["subnasale"]],
        centerline_x=centerline_x,
        vertex_order_hash=vh,
        topology_id=th,
        width_pairs=pairs,
        width_fixed_vertices=fixed,
    )
    for name in MASK_NAMES:
        if not np.any(masks[name]):
            raise ValueError("empty compiled mask: " + name)
    for a in (weights["tip"], weights["bridge"], weights["alar_left"] + weights["alar_right"]):
        if not np.any(a[pairs[:, 0]] > 0):
            raise ValueError("compiled width tool lacks lateral influence")
    metadata = dict(
        protocol_version="flame-nose-regions-candidate-v2",
        review_status="unverified",
        reviewer=None,
        production_allowed=False,
        numeric_contract_valid=True,
        anatomical_correspondence_verified=False,
        mm_to_world=None,
        centerline_x=float(centerline_x),
        landmark_vertices=lm,
        width_pairs=pairs.tolist(),
        width_fixed_vertices=fixed.tolist(),
        local_mirror_faces_checked=checked_faces,
        mirror_method="nearest_self_midline_hypothesis_and_Hungarian_reflection; local_oriented_face_check",
        template_vertex_order_hash=vh,
        template_topology_id=th,
        support_counts={k: int(np.count_nonzero(a)) for k, a in weights.items()},
        gate_policy=dict(
            tip_axis=[0.70, 0.95],
            bridge_axis=[0.45, 0.65],
            tip_lateral=[0.40, 0.70],
            alar_lateral=[0.70, 1.0],
            anchor_taper_halfwidth=0.25,
        ),
    )
    return masks, metadata
