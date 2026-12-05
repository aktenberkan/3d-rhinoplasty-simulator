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
