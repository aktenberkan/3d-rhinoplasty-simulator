"""Synthetic geometry/UV tests, no person reconstruction assertions."""

import numpy as np
import pytest

pytest.importorskip("torch")
from ai.flame2023.mesh_export import export_checked
from ai.flame2023.texture_projection import bake, triangle_atlas
from ai.flame2023.visibility import rasterize
from geometry.export import load_editable_glb


def test_zbuffer_barycentric_and_occlusion():
    v = np.array([[1, 1, 0], [8, 1, 0], [1, 8, 0], [1, 1, 1], [8, 1, 1], [1, 8, 1]], float)
    depth, ids, bary = rasterize(v, np.array([[0, 1, 2], [3, 4, 5]]), 10, 10)
    assert ids[2, 2] == 1 and depth[2, 2] == 1
    assert np.allclose(bary[2, 2].sum(), 1)
    assert np.allclose(bary[2, 2] @ v[[3, 4, 5]], [2, 2, 1])
    assert ids[9, 9] == -1


def test_photo_coverage_uv_orientation_and_glb_roundtrip(tmp_path):
    faces = np.array([[0, 1, 2]])
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    projected = np.array([[2.0, 2.0, 0.0], [20.0, 2.0, 0.0], [2.0, 20.0, 0.0]])
    image = np.zeros((24, 24, 3), np.uint8)
    image[:, :12] = [250, 10, 20]
    image[:, 12:] = [10, 200, 30]
    uv, ef, source, size = triangle_atlas(faces)
    texture, coverage = bake(
        faces, uv, ef, size, [dict(image=image, vertices=v, projected=projected, name="front")]
    )
    assert coverage["photo_fraction"] > 0.9
    assert coverage["photo_fraction"] + coverage["fallback_fraction"] == pytest.approx(1)
    assert np.max(texture[:, :, 0]) > 200 and np.max(texture[:, :, 1]) >= 128
    path = tmp_path / "fixture.glb"
    report = export_checked(path, v[source], ef, uv, texture)
    _, mesh = load_editable_glb(path)
    assert report["vertex_count"] == 3
    from services.api.schemas import validate_contract

    validate_contract(
        "model",
        dict(
            schema_version="1.0",
            model_id="SYNTHETIC_UV_TEST",
            subject_id="synthetic",
            coordinate_system="RH_Y_UP_Z_FORWARD",
            mesh=dict(url="fixture.glb", format="glb", **report),
            texture=dict(url=None, source="projected_user_photos"),
            landmarks=dict(url=None),
            scale=dict(unit="mm_estimated", mm_to_world=None, source="pending_calibration"),
        ),
    )
    assert np.array_equal(mesh.faces, ef)
    tex = np.asarray(mesh.visual.material.baseColorTexture)
    assert np.array_equal(tex, texture)


def test_occluded_layer_gets_no_photo_and_fallback_is_counted():
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]], float)
    projected = v * np.array([20, 20, 1]) + np.array([2, 2, 0])
    uv, ef, _, size = triangle_atlas(faces)
    tex, coverage = bake(
        faces,
        uv,
        ef,
        size,
        [dict(image=np.full((25, 25, 3), 200), vertices=v, projected=projected, name="front")],
    )
    assert 0.4 < coverage["photo_fraction"] < 0.6
    assert coverage["fallback_fraction"] > 0.4


def test_gltf_texel_centers_reproduce_analytic_photo_gradient():
    from ai.flame2023.texture_projection import bilinear

    faces = np.array([[0, 1, 2]])
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    projected = np.array([[2.0, 2.0, 0.0], [25.0, 2.0, 0.0], [2.0, 25.0, 0.0]])
    y, x = np.mgrid[:32, :32]
    image = np.stack((8 * x, 8 * y, np.zeros_like(x)), axis=-1).astype(np.uint8)
    uv, ef, _, size = triangle_atlas(faces)
    texture, _ = bake(
        faces, uv, ef, size, [dict(image=image, vertices=vertices, projected=projected, name="front")]
    )
    bary = np.array([5 / 11, 3 / 11, 3 / 11])
    expected = bilinear(image, (bary @ projected)[None, :2])[0]
    # Independent glTF LINEAR convention: pixel coordinate = normalized UV * size - 0.5.
    actual = bilinear(texture, ((bary @ uv) * size - 0.5)[None])[0]
    np.testing.assert_allclose(actual, expected, atol=1)


def test_reserved_tiles_do_not_bleed_or_inflate_photo_coverage():
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    vertices = np.array([[0.0, 0.0, 0.0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0], [2, 1, 0]])
    projected = vertices * [8, 8, 1] + [2, 2, 0]
    image = np.full((16, 32, 3), 210, np.uint8)
    image[:, 16:] = 35
    uv, ef, _, size = triangle_atlas(faces)
    texture, coverage = bake(
        faces, uv, ef, size, [dict(image=image, vertices=vertices, projected=projected, name="front")]
    )
    np.testing.assert_array_equal(texture[:16, :16], np.full((16, 16, 3), 210))
    np.testing.assert_array_equal(texture[:16, 16:32], np.full((16, 16, 3), 35))
    assert coverage["occupied_texels"] < 2 * 16 * 16
    assert coverage["photo_fraction"] == 1


def test_export_declares_linear_sampler_for_independent_triangle_charts(tmp_path):
    import json
    import struct

    faces = np.array([[0, 1, 2]])
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    uv, ef, source, size = triangle_atlas(faces)
    path = tmp_path / "sampler.glb"
    export_checked(path, v[source], ef, uv, np.full((size, size, 3), 140, np.uint8))
    payload = path.read_bytes()
    length = struct.unpack_from("<I", payload, 12)[0]
    tree = json.loads(payload[20 : 20 + length])
    sampler = tree["samplers"][tree["textures"][0]["sampler"]]
    assert sampler == dict(minFilter=9729, magFilter=9729, wrapS=33071, wrapT=33071)


def test_normal_weight_power_has_analytic_effect_without_changing_coverage():
    faces = np.array([[0, 1, 2]])
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    angle = np.pi / 4
    rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    projected = np.array([[2.0, 2.0, 0.0], [20.0, 2.0, 0.0], [2.0, 20.0, 0.0]])
    views = [
        dict(
            name="front",
            image=np.full((25, 25, 3), [240, 0, 0], np.uint8),
            vertices=vertices,
            projected=projected,
        ),
        dict(
            name="oblique",
            image=np.full((25, 25, 3), [0, 0, 240], np.uint8),
            vertices=vertices @ rotation.T,
            projected=projected,
        ),
    ]
    uv, ef, _, size = triangle_atlas(faces)
    fractions = []
    for power in (2, 8):
        texture, report = bake(faces, uv, ef, size, views, normal_power=power)
        ratio = np.cos(angle) ** power
        np.testing.assert_allclose(texture[5, 5], [240 / (1 + ratio), 0, 240 * ratio / (1 + ratio)], atol=1)
        fractions.append(report["photo_fraction"])
        assert report["normal_weight_power"] == power
    assert fractions[0] == fractions[1] == 1


@pytest.mark.parametrize("power", [True, 0, -1, 17, float("nan"), float("inf")])
def test_invalid_normal_weight_power_rejected(power):
    with pytest.raises(ValueError, match="normal_weight_power"):
        bake(None, None, None, None, None, normal_power=power)


def test_face_skin_mask_keeps_interior_and_blocks_exterior():
    from ai.flame2023.texture_projection import face_skin_mask

    landmarks = np.array([[20.0, 20.0], [80.0, 20.0], [80.0, 80.0], [20.0, 80.0]])
    mask = face_skin_mask((100, 100, 3), landmarks)
    assert mask.shape == (100, 100)
    assert mask[50, 50] == pytest.approx(1.0)
    assert mask[2, 2] == 0.0
    assert mask[95, 95] == 0.0


def test_bake_mask_gates_off_mask_background_and_reports_coverage():
    faces = np.array([[0, 1, 2]])
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    projected = np.array([[2.0, 2.0, 0.0], [26.0, 2.0, 0.0], [2.0, 26.0, 0.0]])
    image = np.full((32, 32, 3), [220, 40, 40], np.uint8)
    mask = np.zeros((32, 32), dtype=float)
    mask[:, :14] = 1.0
    uv, ef, _, size = triangle_atlas(faces)
    tex, cov = bake(
        faces,
        uv,
        ef,
        size,
        [dict(name="front", image=image, vertices=vertices, projected=projected, mask=mask)],
    )
    assert cov["photo_space_masking"] is True
    assert 0.4 < cov["photo_fraction"] < 0.9
    # Masked-out right portion falls back to neutral gray 128 rather than bright red.
    assert np.any(tex[:, :, 0] > 200)
    assert np.min(tex[:, :, 0]) == 128


def test_bake_min_normal_z_and_dominant_ratio_suppress_conflicts():
    faces = np.array([[0, 1, 2]])
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rot_75 = np.array(
        [[np.cos(np.deg2rad(75)), 0, np.sin(np.deg2rad(75))], [0, 1, 0], [-np.sin(np.deg2rad(75)), 0, np.cos(np.deg2rad(75))]]
    )
    rot_40 = np.array(
        [[np.cos(np.deg2rad(40)), 0, np.sin(np.deg2rad(40))], [0, 1, 0], [-np.sin(np.deg2rad(40)), 0, np.cos(np.deg2rad(40))]]
    )
    projected = np.array([[2.0, 2.0, 0.0], [20.0, 2.0, 0.0], [2.0, 20.0, 0.0]])
    uv, ef, _, size = triangle_atlas(faces)

    # Grazing view at 75 deg (nz ~ 0.259) is completely rejected when min_normal_z=0.3.
    _, cov_grazing = bake(
        faces,
        uv,
        ef,
        size,
        [dict(name="grazing", image=np.full((25, 25, 3), 200, np.uint8), vertices=vertices @ rot_75.T, projected=projected)],
        min_normal_z=0.3,
    )
    assert cov_grazing["photo_fraction"] == 0.0

    # Strong front view suppresses weaker conflicting oblique view when dominant_ratio=0.8.
    views = [
        dict(name="front", image=np.full((25, 25, 3), [240, 20, 20], np.uint8), vertices=vertices, projected=projected, weight=2.0),
        dict(name="oblique", image=np.full((25, 25, 3), [20, 20, 240], np.uint8), vertices=vertices @ rot_40.T, projected=projected, weight=1.0),
    ]
    tex_dom, cov_dom = bake(faces, uv, ef, size, views, normal_power=4.0, dominant_ratio=0.8)
    np.testing.assert_allclose(tex_dom[5, 5], [240, 20, 20], atol=1)
    assert cov_dom["view_contributions"]["front"] > 0
    assert cov_dom["view_contributions"]["oblique"] == 0
    assert cov_dom["dominant_view_ratio"] == pytest.approx(0.8)


@pytest.mark.parametrize("bad", [-0.1, 1.0, float("nan"), True])
def test_invalid_min_normal_z_rejected(bad):
    with pytest.raises(ValueError, match="min_normal_z"):
        bake(None, None, None, None, [], min_normal_z=bad)


@pytest.mark.parametrize("bad", [0.0, -0.2, 1.1, float("inf"), True])
def test_invalid_dominant_ratio_rejected(bad):
    with pytest.raises(ValueError, match="dominant_ratio"):
        bake(None, None, None, None, [], dominant_ratio=bad)


def test_photometric_max_rgb_diff_rejects_incompatible_ghost_view():
    faces = np.array([[0, 1, 2]])
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    projected = np.array([[2.0, 2.0, 0.0], [20.0, 2.0, 0.0], [2.0, 20.0, 0.0]])
    uv, ef, _, size = triangle_atlas(faces)
    views = [
        dict(name="front", image=np.full((25, 25, 3), [210, 170, 145], np.uint8), vertices=vertices, projected=projected, weight=2.0),
        dict(name="side", image=np.full((25, 25, 3), [25, 40, 240], np.uint8), vertices=vertices, projected=projected, weight=1.5),
    ]
    tex, cov, diag = bake(
        faces,
        uv,
        ef,
        size,
        views,
        dominant_ratio=0.35,
        photometric_max_rgb_diff=45.0,
        return_diagnostics=True,
    )
    np.testing.assert_allclose(tex[5, 5], [210, 170, 145], atol=1)
    assert cov["view_contributions"]["front"] > 0
    assert cov["view_contributions"]["side"] == 0
    assert cov["multi_view_conflict_texels"] == 0
    assert not diag["conflict_mask"].any()


def test_hybrid_mask_composition_gating_clothing_rejection_and_ear_neutral_fallback():
    from ai.flame2023.preview_segmentation import (
        SURFACE_REGION_EARS,
        SURFACE_REGION_FACE,
        SURFACE_REGION_NECK,
        SURFACE_REGION_SCALP,
        compose_hybrid_region_masks,
        flame_surface_regions,
    )

    # Synthetic template triangles covering face, scalp, neck, left ear, and unobserved right ear.
    v = np.array(
        [
            [-0.02, 0.01, 0.05], [0.02, 0.01, 0.05], [0.0, 0.03, 0.05],       # face (0)
            [-0.02, 0.09, -0.01], [0.02, 0.09, -0.01], [0.0, 0.11, -0.01],    # scalp (2)
            [0.02, -0.10, -0.01], [-0.02, -0.10, -0.01], [0.0, -0.12, -0.01], # neck (3), +Z normal
            [0.08, 0.00, -0.05], [0.09, 0.00, -0.05], [0.085, 0.02, -0.05],   # unobserved ear (1)
        ],
        dtype=float,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], dtype=np.int32)
    regions = flame_surface_regions(v, faces)
    assert list(regions) == [SURFACE_REGION_FACE, SURFACE_REGION_SCALP, SURFACE_REGION_NECK, SURFACE_REGION_EARS]

    # Low-resolution (64x64) probabilities upsampled to (128x128) source image.
    probs = np.zeros((64, 64, 6), dtype=np.float32)
    probs[:, :, 0] = 1.0  # background everywhere initially
    # Face skin patch in upper-left/center, hair patch top, neck body-skin bottom, clothes on right half.
    probs[18:42, 16:40, :] = [0, 0, 0, 1, 0, 0]     # face-skin
    probs[6:18, 16:40, :] = [0, 1, 0, 0, 0, 0]      # hair
    probs[42:56, 16:40, :] = [0, 0, 1, 0, 0, 0]     # body-skin (neck)
    probs[:, 40:, :] = [0, 0, 0, 0, 1, 0]           # clothes on right side must be strictly rejected

    landmarks = np.array([[36.0, 38.0], [74.0, 38.0], [74.0, 78.0], [36.0, 78.0]], dtype=np.float32)
    rm = compose_hybrid_region_masks((128, 128), landmarks, probs)

    # Clothes and background regions are rejected across all surface masks.
    for rid in (SURFACE_REGION_FACE, SURFACE_REGION_EARS, SURFACE_REGION_SCALP, SURFACE_REGION_NECK):
        assert rm[rid].shape == (128, 128)
        assert float(rm[rid][:, 86:].max()) == 0.0  # clothes
        assert float(rm[rid][0:6, :].max()) == 0.0  # background

    # Face preserves interior high-res tessellation/skin, scalp gets hair, neck gets body-skin.
    assert float(rm[SURFACE_REGION_FACE][58, 55]) > 0.7
    assert float(rm[SURFACE_REGION_SCALP][24, 55]) > 0.7
    assert float(rm[SURFACE_REGION_NECK][96, 55]) > 0.7
    # Neck refuses scalp hair in lower clothing/background zone.
    assert float(rm[SURFACE_REGION_NECK][118, 55]) == 0.0

    # Project face/scalp/neck into left image half; project unobserved ear off-canvas -> remains neutral gray 128.
    projected = np.array(
        [
            [42, 42, 0.1], [70, 42, 0.1], [56, 72, 0.1],       # face -> face-skin region
            [42, 20, 0.1], [70, 20, 0.1], [56, 32, 0.1],       # scalp -> hair region
            [70, 92, 0.1], [42, 92, 0.1], [56, 104, 0.1],      # neck -> body-skin region
            [140, 60, 0.1], [150, 60, 0.1], [145, 70, 0.1],    # ear outside frame -> unobserved neutral gray
        ],
        dtype=float,
    )
    img = np.full((128, 128, 3), [30, 60, 220], np.uint8)  # distinct blue on right side (clothes/bg)
    img[:, :78] = [210, 175, 150]
    uv, ef, _, size = triangle_atlas(faces)
    tex, cov = bake(
        faces,
        uv,
        ef,
        size,
        [dict(name="front", image=img, vertices=v, projected=projected, region_masks=rm)],
        face_regions=regions,
    )
    assert cov["region_gated_masking"] is True
    assert cov["region_coverage"]["face"] > 0.5
    assert cov["region_coverage"]["scalp"] > 0.5
    assert cov["region_coverage"]["neck"] > 0.5
    assert cov["region_coverage"]["ears"] == 0.0
    # Unobserved ear chart (face index 3 -> tile col=1, row=1 -> pixels 16..32, 16..32) stays neutral gray 128.
    np.testing.assert_array_equal(tex[16:32, 16:32], np.full((16, 16, 3), 128, np.uint8))


def test_original_photo_sampling_uses_pixel_center_transform_without_changing_visibility():
    from ai.flame2023.texture_projection import bilinear

    faces = np.array([[0, 1, 2]])
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    projected = np.array([[2., 2., 0.], [25., 2., 0.], [2., 25., 0.]])
    working = np.zeros((32, 32, 3), dtype=np.uint8)
    y, x = np.mgrid[:64, :64]
    original = np.stack((3 * x, 3 * y, np.full_like(x, 23)), -1).astype(np.uint8)
    uv, exported, _, size = triangle_atlas(faces)
    view = dict(image=working, vertices=vertices, projected=projected, name='front')
    old, old_coverage = bake(faces, uv, exported, size, [view])
    updated, new_coverage = bake(faces, uv, exported, size, [dict(view, source_image=original)])
    assert old_coverage == new_coverage
    bary = np.array([5 / 11, 3 / 11, 3 / 11])
    xy = (bary @ projected)[:2]
    expected = bilinear(original, ((xy + .5) * 2 - .5)[None])[0]
    actual = bilinear(updated, ((bary @ uv) * size - .5)[None])[0]
    np.testing.assert_allclose(actual, expected, atol=1.1)
    assert not np.array_equal(old, updated)
