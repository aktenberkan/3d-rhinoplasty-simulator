"""Focused tests for P2 hole repair and P3 region-aware synthetic texture completion."""

from __future__ import annotations

import subprocess
import sys

import numpy as np

from ai.flame2023.preview_segmentation import (
    IDX_BACKGROUND,
    SURFACE_REGION_EARS,
    SURFACE_REGION_FACE,
    SURFACE_REGION_NECK,
    SURFACE_REGION_SCALP,
)
from ai.flame2023.texture_completion import (
    PROV_ALTERNATE_VIEW,
    PROV_OBSERVED,
    PROV_PROTECTED_UNOBSERVED,
    PROV_SYNTHETIC,
    complete_texture_atlas,
    flame_protected_feature_faces,
)
from ai.flame2023.texture_projection import bake, triangle_atlas


def _build_region_test_mesh():
    # Build 6 disconnected-or-connected triangles representing:
    # face observed(0), face unobserved small hole(1), scalp hair observed(2),
    # scalp unseen back(3), neck unseen(4), eyeball/protected component(5).
    v = np.array(
        [
            # 0: face observed
            [-0.03, 0.00, 0.06], [0.00, 0.00, 0.06], [-0.015, 0.03, 0.06],
            # 1: face hole adjacent to face 0 (shares vertices 1 and 2 via face indices)
            [0.03, 0.00, 0.06],
            # 2: scalp observed hair
            [-0.03, 0.09, 0.01], [0.00, 0.09, 0.01], [-0.015, 0.11, 0.01],
            # 3: scalp unseen back (shares edge 5,6)
            [-0.015, 0.11, -0.05],
            # 4: neck unseen (shares vertex 0, 1? keep connected to face via 0,1)
            [-0.015, -0.09, 0.02],
            # 5: separate eyeball component (protected, placed outside oblique mask so unobserved)
            [0.045, 0.02, 0.03], [0.055, 0.02, 0.03], [0.050, 0.03, 0.03],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],    # 0: face observed
            [1, 3, 2],    # 1: face hole (adjacent to 0)
            [4, 5, 6],    # 2: scalp observed hair
            [5, 7, 6],    # 3: scalp unseen back (adjacent to 2)
            [0, 8, 1],    # 4: neck unseen (adjacent to 0)
            [2, 4, 5],    # 5: forehead-to-scalp bridge (connects scalp to main head component)
            [9, 10, 11],  # 6: eyeball (separate connected component -> protected)
        ],
        dtype=np.int64,
    )
    face_regions = np.array(
        [
            SURFACE_REGION_FACE,
            SURFACE_REGION_FACE,
            SURFACE_REGION_SCALP,
            SURFACE_REGION_SCALP,
            SURFACE_REGION_NECK,
            SURFACE_REGION_FACE,
            SURFACE_REGION_FACE,
        ],
        dtype=np.int32,
    )
    return v, faces, face_regions


def test_texture_completion_preserves_observed_separates_donors_and_protects_features():
    v, faces, face_regions = _build_region_test_mesh()
    prot = flame_protected_feature_faces(v, faces)
    # Main head component has 9 verts (faces 0..5), eyeball has 3 verts (face 6) -> only face 6 is protected.
    assert bool(prot[6]) is True
    assert not prot[:6].any()

    # Project into 64x64 views:
    # View 0 ("front") sees face 0 (warm peach skin) and face 2 (dark brown hair),
    # while face 1 is masked out in view 0, and bright blue clothes sit nearby in view 0.
    h, w = 64, 64
    projected = np.zeros((len(v), 3), dtype=np.float64)
    projected[:, 0] = (v[:, 0] + 0.06) * 450.0 + 4.0
    projected[:, 1] = (-v[:, 1] + 0.12) * 240.0 + 4.0
    projected[:, 2] = v[:, 2]

    img0 = np.full((h, w, 3), [250, 250, 250], dtype=np.uint8)  # bright white bg
    img0[20:42, 10:42] = [215, 165, 140]  # peach skin on face 0
    img0[4:18, 10:36] = [45, 30, 20]      # dark brown hair on scalp 2
    img0[46:, :] = [15, 65, 220]          # bright blue clothes at bottom (must be rejected)

    probs0 = np.zeros((h, w, 6), dtype=np.float32)
    probs0[:, :, IDX_BACKGROUND] = 1.0
    probs0[20:42, 10:42] = [0, 0, 0, 1, 0, 0]  # face-skin
    probs0[4:18, 10:36] = [0, 1, 0, 0, 0, 0]   # hair
    probs0[46:, :] = [0, 0, 0, 0, 1, 0]        # clothes

    # Mask face 1 out of view 0 via region_masks, and provide view 1 ("oblique") that sees face 1!
    rm0 = {
        SURFACE_REGION_FACE: np.where((np.arange(h)[:, None] >= 20) & (np.arange(w)[None, :] < 31), 1.0, 0.0),
        SURFACE_REGION_SCALP: np.where(np.arange(h)[:, None] < 18, 1.0, 0.0),
        SURFACE_REGION_NECK: np.zeros((h, w)),
        SURFACE_REGION_EARS: np.zeros((h, w)),
    }
    img1 = img0.copy()
    rm1 = {
        SURFACE_REGION_FACE: np.where((np.arange(h)[:, None] >= 20) & (np.arange(w)[None, :] >= 31) & (np.arange(w)[None, :] < 48), 1.0, 0.0),
        SURFACE_REGION_SCALP: np.zeros((h, w)),
        SURFACE_REGION_NECK: np.zeros((h, w)),
        SURFACE_REGION_EARS: np.zeros((h, w)),
    }
    views = [
        dict(name="front", image=img0, vertices=v, projected=projected, region_masks=rm0, selfie_probs=probs0, weight=4.0),
        dict(name="oblique", image=img1, vertices=v, projected=projected, region_masks=rm1, selfie_probs=probs0, weight=1.6),
    ]
    uv, ef, source, size = triangle_atlas(faces)
    v_before = v.copy()
    raw_tex, raw_cov, diag = bake(
        faces, uv, ef, size, views, face_regions=face_regions, return_diagnostics=True, min_normal_z=0.1
    )
    comp = complete_texture_atlas(
        raw_tex, faces, v, uv, ef, face_regions, views, diag, enable_synthetic_completion=True
    )

    # 1. Zero geometry change in texture-only completion.
    np.testing.assert_array_equal(v, v_before)

    # 2. Originally observed texels remain byte-for-byte unchanged.
    yy, xx, sourced = diag["yy"], diag["xx"], diag["sourced"]
    assert np.array_equal(comp["completed_atlas"][yy[sourced], xx[sourced]], raw_tex[yy[sourced], xx[sourced]])

    # 3. Protected eyeball face 6 must never be filled by completion.
    face_ids = diag["face_ids"]
    prot_tex = face_ids == 6
    assert np.all(comp["provenance_map"][yy[prot_tex], xx[prot_tex]] == PROV_PROTECTED_UNOBSERVED)
    assert np.all(comp["completed_atlas"][yy[prot_tex], xx[prot_tex]] == 128)

    # 4. Empty atlas background outside triangle tiles must stay untouched (neutral 128).
    unused = diag["ids"] < 0
    # Check far corner outside any 16x16 padded tile.
    assert np.all(comp["completed_atlas"][-1, -1] == 128)
    assert unused.any()

    # 5. Alternate view filled face 1, and synthetic completed scalp 3 & neck 4 with strict donor separation.
    summary = comp["summary"]
    assert summary["synthetic_texture"] is True
    assert summary["observed_texels"] > 0
    assert summary["alternate_view_texels"] > 0
    assert summary["synthetic_texels"] > 0
    assert summary["skin_donor_pixels"] > 0
    assert summary["hair_donor_pixels"] > 0

    scalp_unseen = (face_ids == 3) & (~sourced)
    neck_unseen = (face_ids == 4) & (~sourced)
    scalp_rgb = comp["completed_atlas"][yy[scalp_unseen], xx[scalp_unseen]].mean(axis=0)
    neck_rgb = comp["completed_atlas"][yy[neck_unseen], xx[neck_unseen]].mean(axis=0)
    # Scalp hair must stay dark brown (close to [45, 30, 20]), never peach skin or blue clothes!
    assert scalp_rgb.mean() < 90.0
    assert scalp_rgb[2] < scalp_rgb[0]
    # Neck skin must stay warm peach (close to [215, 165, 140]), never hair dark brown or blue clothes!
    assert neck_rgb[0] > 160.0 and neck_rgb[0] > neck_rgb[2]
    neck_prov = comp["provenance_map"][yy[neck_unseen], xx[neck_unseen]]
    assert np.all(np.isin(neck_prov, [PROV_ALTERNATE_VIEW, PROV_SYNTHETIC]))
    assert np.any(neck_prov == PROV_SYNTHETIC)
    assert np.all(comp["provenance_map"][yy[sourced], xx[sourced]] == PROV_OBSERVED)


def test_missing_segmenter_graceful_fallback():
    v, faces, face_regions = _build_region_test_mesh()
    h, w = 64, 64
    projected = np.zeros((len(v), 3), dtype=np.float64)
    projected[:, 0] = (v[:, 0] + 0.06) * 450.0 + 4.0
    projected[:, 1] = (-v[:, 1] + 0.12) * 240.0 + 4.0
    projected[:, 2] = v[:, 2]
    img = np.full((h, w, 3), [200, 155, 130], dtype=np.uint8)
    mask = np.where((np.arange(h)[:, None] >= 18) & (np.arange(h)[:, None] <= 44), 1.0, 0.0)
    views = [dict(name="front", image=img, vertices=v, projected=projected, mask=mask)]
    uv, ef, _, size = triangle_atlas(faces)
    raw_tex, _, diag = bake(faces, uv, ef, size, views, face_regions=face_regions, return_diagnostics=True)
    comp = complete_texture_atlas(raw_tex, faces, v, uv, ef, face_regions, views, diag, enable_synthetic_completion=True)
    assert comp["summary"]["hair_donor_status"] == "insufficient_hair_donor_fallback"
    assert comp["summary"]["observed_fraction"] > 0.0


def test_texture_completion_isolated_from_production_compose_ai():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, services.api.compose_ai; assert 'ai.flame2023.texture_completion' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_native_2048_triangle_atlas_and_coverage_image():
    v, faces, face_regions = _build_region_test_mesh()
    uv, ef, _, size = triangle_atlas(faces, cell=20, atlas_size=2048)
    assert size == 2048
    h, w = 64, 64
    projected = np.zeros((len(v), 3), dtype=np.float64)
    projected[:, 0] = (v[:, 0] + 0.06) * 450.0 + 4.0
    projected[:, 1] = (-v[:, 1] + 0.12) * 240.0 + 4.0
    projected[:, 2] = v[:, 2]
    img = np.full((h, w, 3), [210, 165, 140], dtype=np.uint8)
    mask = np.where((np.arange(h)[:, None] >= 18) & (np.arange(h)[:, None] <= 44), 1.0, 0.0)
    views = [dict(name="front", image=img, vertices=v, projected=projected, mask=mask)]
    raw_tex, _, diag = bake(faces, uv, ef, size, views, face_regions=face_regions, return_diagnostics=True)
    comp = complete_texture_atlas(
        raw_tex, faces, v, uv, ef, face_regions, views, diag, enable_synthetic_completion=True
    )
    assert comp["completed_atlas"].shape == (2048, 2048, 3)
    assert comp["provenance_image"].shape == (2048, 2048, 3)
    assert comp["coverage_image"].shape == (2048, 2048, 3)
    yy, xx, sourced = diag["yy"], diag["xx"], diag["sourced"]
    assert np.array_equal(comp["completed_atlas"][yy[sourced], xx[sourced]], raw_tex[yy[sourced], xx[sourced]])
