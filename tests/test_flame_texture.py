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
