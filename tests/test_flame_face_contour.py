"""Focused tests for experimental non-nasal face contour refinement and production isolation."""

# ruff: noqa: E402
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ai.flame2023.config import FitConfig
from ai.flame2023.face_contour_refinement import (
    FACE_OVAL_INDICES,
    NOSE_EXCLUDE_INDICES,
    build_non_nasal_contour_candidates,
    extract_reliable_face_boundary,
    extract_view_contour_vertices,
    refine_non_nasal_contours,
)
from ai.flame2023.fitting import fit
from ai.flame2023.landmarks import SurfaceLandmarks
from ai.flame2023.model import FlameModel
from ai.flame2023.preview_segmentation import (
    IDX_BACKGROUND,
    IDX_BODY_SKIN,
    IDX_CLOTHES,
    IDX_FACE_SKIN,
    IDX_HAIR,
    flame_surface_regions,
)


def _synthetic_head():
    # Build a small closed icosphere-like head mesh with nose protrusion on +Z.
    import trimesh

    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.09)
    v = sphere.vertices.astype(np.float32).copy()
    f = sphere.faces.astype(np.int64).copy()
    # Add a small nasal bump at (0, 0, +0.09) so nasal vertices are distinct.
    nose_region = (np.abs(v[:, 0]) < 0.020) & (v[:, 1] > -0.022) & (v[:, 1] < 0.010) & (v[:, 2] > 0.072)
    v[nose_region, 2] += 0.018

    # 3 identity components: (0) global X width, (1) global Y height, (2) nose Z protrusion.
    shapedirs = np.zeros((len(v), 3, 4), dtype=np.float32)
    shapedirs[:, 0, 0] = v[:, 0] * 0.25
    shapedirs[:, 1, 1] = v[:, 1] * 0.25
    shapedirs[nose_region, 2, 2] = 0.02
    shapedirs[:, 2, 3] = v[:, 2] * 0.05  # expression

    arrays = dict(
        v_template=v,
        shapedirs=shapedirs,
        posedirs=np.zeros((len(v), 3, 36), dtype=np.float32),
        J_regressor=np.full((5, len(v)), 1.0 / len(v), dtype=np.float32),
        weights=np.column_stack([np.ones(len(v), dtype=np.float32), np.zeros((len(v), 4), dtype=np.float32)]),
        f=f,
        parents=np.array([-1, 0, 1, 1, 1], dtype=np.int64),
    )
    model = FlameModel(arrays, identity_components=3, basis_layout_source="synthetic_test")
    return arrays, model


def _synthetic_mapping(v, f):
    # Pick 6 face-front triangles including 1 nose triangle and 5 outer face triangles.
    centers = v[f].mean(axis=1)
    front_faces = np.flatnonzero(centers[:, 2] > 0.05)
    nose_tri = int(front_faces[np.argmax(centers[front_faces, 2])])
    left_tri = int(front_faces[np.argmin(centers[front_faces, 0])])
    right_tri = int(front_faces[np.argmax(centers[front_faces, 0])])
    top_tri = int(front_faces[np.argmax(centers[front_faces, 1])])
    bot_tri = int(front_faces[np.argmin(centers[front_faces, 1])])
    eye_l = int(front_faces[np.argmin(np.linalg.norm(centers[front_faces] - [-0.03, 0.02, 0.07], axis=1))])
    eye_r = int(front_faces[np.argmin(np.linalg.norm(centers[front_faces] - [0.03, 0.02, 0.07], axis=1))])
    pts = [
        dict(name="pronasale", face_index=nose_tri, barycentric=[1 / 3, 1 / 3, 1 / 3], detector_index=4, region="nose"),
        dict(name="eye_outer_left", face_index=eye_l, barycentric=[1 / 3, 1 / 3, 1 / 3], detector_index=263, region="eye"),
        dict(name="eye_outer_right", face_index=eye_r, barycentric=[1 / 3, 1 / 3, 1 / 3], detector_index=33, region="eye"),
        dict(name="temple_left", face_index=left_tri, barycentric=[1 / 3, 1 / 3, 1 / 3], detector_index=234, region="cheek"),
        dict(name="temple_right", face_index=right_tri, barycentric=[1 / 3, 1 / 3, 1 / 3], detector_index=454, region="cheek"),
        dict(name="forehead_center", face_index=top_tri, barycentric=[1 / 3, 1 / 3, 1 / 3], detector_index=10, region="forehead"),
        dict(name="chin", face_index=bot_tri, barycentric=[1 / 3, 1 / 3, 1 / 3], detector_index=152, region="jaw"),
    ]
    doc = dict(model_sha256="0" * 64, protocol_version="test", points=pts)
    return SurfaceLandmarks(doc, f, "0" * 64, allow_unverified=True)


def test_reliable_face_boundary_rejects_hair_clothes_and_background():
    h, w = 256, 256
    probs = np.zeros((h, w, 6), dtype=np.float32)
    probs[:, :, IDX_BACKGROUND] = 1.0
    # Face skin ellipse in center
    yy, xx = np.mgrid[:h, :w]
    face_mask = (((xx - 128) / 48.0) ** 2 + ((yy - 128) / 64.0) ** 2) <= 1.0
    probs[face_mask, :] = 0.0
    probs[face_mask, IDX_FACE_SKIN] = 1.0
    # Hair covering forehead top (y < 92)
    hair_band = face_mask & (yy < 92)
    probs[hair_band, IDX_FACE_SKIN] = 0.0
    probs[hair_band, IDX_HAIR] = 1.0
    # Clothes on bottom chin edge (y > 180)
    clothes_band = (yy > 180) & (np.abs(xx - 128) < 80)
    probs[clothes_band, :] = 0.0
    probs[clothes_band, IDX_CLOTHES] = 1.0
    # Body skin neck below chin
    neck_band = (yy >= 175) & (yy <= 180) & (np.abs(xx - 128) < 30)
    probs[neck_band, :] = 0.0
    probs[neck_band, IDX_BODY_SKIN] = 1.0

    mp = np.zeros((478, 2), dtype=np.float32)
    angles = np.linspace(0, 2 * np.pi, len(FACE_OVAL_INDICES), endpoint=False)
    for idx, ang in zip(FACE_OVAL_INDICES, angles):
        mp[idx] = [128.0 + 48.0 * np.cos(ang), 128.0 + 64.0 * np.sin(ang)]
    mp[4] = [128.0, 132.0]
    mp[168] = [128.0, 108.0]
    mp[2] = [128.0, 144.0]
    mp[13] = [128.0, 156.0]
    mp[14] = [128.0, 160.0]
    mp[152] = [128.0, 190.0]
    mp[105] = [108.0, 100.0]
    mp[334] = [148.0, 100.0]
    mp[70] = [96.0, 102.0]
    mp[300] = [160.0, 102.0]
    mp[33] = [108.0, 114.0]
    mp[263] = [148.0, 114.0]
    mp[234] = [82.0, 128.0]
    mp[454] = [174.0, 128.0]
    for ni in NOSE_EXCLUDE_INDICES:
        mp[ni] = [128.0, 132.0]

    obs = extract_reliable_face_boundary(
        (h, w), mp, probs, yaw_deg=0.0, normalizer=40.0 / 256.0, norm_extent=256.0
    )
    assert obs is not None
    assert len(obs.points_norm) >= 16
    assert np.all((obs.points_norm >= 0.0) & (obs.points_norm <= 1.0))
    # Hair band (y < 92 -> y_norm < 0.359) and clothes band (y > 180 -> y_norm > 0.703) must be excluded.
    assert float(obs.points_norm[:, 1].min()) >= 90.0 / 256.0
    assert float(obs.points_norm[:, 1].max()) <= 180.0 / 256.0
    # Missing/empty probabilities must return None without fabricating points.
    assert (
        extract_reliable_face_boundary(
            (h, w), mp, np.zeros_like(probs), yaw_deg=0.0, normalizer=40.0 / 256.0, norm_extent=256.0
        )
        is None
    )


def test_view_dependent_contour_and_nose_preservation():
    arrays, model = _synthetic_head()
    v, f = arrays["v_template"], arrays["f"]
    mapping = _synthetic_mapping(v, f)
    regions = flame_surface_regions(v, f)
    candidates = build_non_nasal_contour_candidates(v, f, regions, mapping)
    assert len(candidates["edges"]) > 0
    assert len(candidates["nose_verts"]) > 0

    # Generate ground truth with wider face (identity[0] = +1.5) and unchanged nose (identity[2] = 0).
    gt_id = torch.tensor([1.5, 0.0, 0.0])
    expr = torch.zeros((2, 1))
    pose = torch.zeros((2, 5, 3))
    pose[1, 0, 1] = 0.65
    with torch.no_grad():
        gt_posed = model(gt_id, expr, pose)
        gt_lm = mapping(gt_posed)[..., :2] * torch.tensor([1.0, -1.0]) * 2.5 + 0.5
        gt_all = gt_posed[..., :2] * torch.tensor([1.0, -1.0]) * 2.5 + 0.5
    visible = torch.ones((2, len(mapping.names)))
    normalizer = torch.tensor([0.15, 0.14])
    cfg = FitConfig(alignment_steps=25, shape_steps=40, nose_steps=0, shape_prior=1e-4)

    params_base, _ = fit(
        model, mapping, gt_lm, visible, normalizer, yaw_degrees=[0.0, 37.0], config=cfg, nose_aware=False
    )
    # Build observed boundary points from ground-truth view-dependent occluding contour.
    obs_list = []
    for vi in range(2):
        pts_v = gt_all[vi].numpy()
        center = pts_v.mean(axis=0)
        rad = float(np.linalg.norm(pts_v - center, axis=1).max())
        angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        from ai.flame2023.face_contour_refinement import ContourBoundaryObservation

        dummy_obs = ContourBoundaryObservation(
            points_norm=np.column_stack((center[0] + rad * np.cos(angles), center[1] + rad * np.sin(angles))).astype(np.float32),
            weights=np.ones(48, dtype=np.float32),
            regions=["cheek"] * 48,
            center_norm=center.astype(np.float32),
            view_confidence=1.0,
        )
        sil_idx = extract_view_contour_vertices(gt_posed[vi].numpy(), f, candidates, pts_v, dummy_obs, float(normalizer[vi]))
        assert len(sil_idx) > 4
        obs_list.append(
            ContourBoundaryObservation(
                points_norm=pts_v[sil_idx].astype(np.float32),
                weights=np.ones(len(sil_idx), dtype=np.float32),
                regions=["cheek"] * len(sil_idx),
                center_norm=center.astype(np.float32),
                view_confidence=1.0,
            )
        )

    # Verify view-dependent contour sets differ across yaw angles.
    with torch.no_grad():
        base_posed = model(params_base.identity, params_base.expression, params_base.pose)
        base_proj = (base_posed[..., :2] * torch.tensor([1.0, -1.0]) * params_base.log_scale.exp()[:, None, None] + params_base.translation[:, None, :]).numpy()
    idx_v0 = extract_view_contour_vertices(base_posed[0].numpy(), f, candidates, base_proj[0], obs_list[0], float(normalizer[0]))
    idx_v1 = extract_view_contour_vertices(base_posed[1].numpy(), f, candidates, base_proj[1], obs_list[1], float(normalizer[1]))
    assert not np.array_equal(idx_v0, idx_v1)

    refined, report = refine_non_nasal_contours(
        model,
        mapping,
        params_base,
        gt_lm,
        visible,
        normalizer,
        obs_list,
        [512.0, 512.0],
        candidates,
        cfg,
        steps=40,
        contour_weight=0.35,
    )
    assert report["applied"] is True
    assert report["nose_canon_mean_drift_rel"] < 0.02
    assert torch.isfinite(refined.identity).all()


def test_contour_module_isolated_from_production_compose_ai():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, services.api.compose_ai; assert 'ai.flame2023.face_contour_refinement' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
