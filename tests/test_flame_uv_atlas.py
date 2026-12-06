"""Connected unwrap and padding regression gates; no private assets required."""
import numpy as np
import pytest

pytest.importorskip('xatlas')
import trimesh

from ai.flame2023.texture_projection import bake, pad_atlas
from ai.flame2023.uv_atlas import connected_atlas


def test_unwrap_keeps_small_geometry_face_order_and_shared_chart_edges():
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.0001)
    (uv, faces, source, size), report, _ = connected_atlas(mesh.vertices, mesh.faces, size=512)
    np.testing.assert_array_equal(source[faces], mesh.faces)
    assert len(source) < faces.size / 2
    assert report['chart_count'] < len(faces) / 4
    assert report['uv_area_min'] > 0
    assert np.isfinite(uv).all() and uv.min() >= 0 and uv.max() <= 1
    assert size == 512


def test_adjacent_triangles_retain_analytic_texture_and_padding_never_overwrites():
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    uv = np.array([[4.5, 4.5], [27.5, 4.5], [4.5, 27.5], [27.5, 27.5]]) / 32
    projected = v * [23, 23, 1] + [4, 4, 0]
    y, x = np.mgrid[:32, :32]
    image = np.stack((x * 7, y * 7, np.full_like(x, 100)), axis=-1).astype(np.uint8)
    tex, _, diag = bake(faces, uv, faces, 32,
                        [dict(name='front', image=image, vertices=v, projected=projected)],
                        return_diagnostics=True)
    yy, xx = diag['yy'], diag['xx']
    np.testing.assert_allclose(tex[yy, xx], image[yy, xx], atol=1)
    repadded = pad_atlas(tex, diag['ids'], uv, faces)
    np.testing.assert_array_equal(repadded[yy, xx], tex[yy, xx])
