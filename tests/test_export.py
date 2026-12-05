import io

import numpy as np
import pytest
import trimesh

from geometry.deform import LIMITS
from geometry.export import export_modified_glb, load_editable_glb
from geometry.nose_regions import MASK_NAMES, RegionMasks, mesh_identity
from tests.test_api import SyntheticAdapter


def test_glb_texture_uv_order_and_normals_roundtrip(tmp_path):
    SyntheticAdapter().reconstruct_subject(output_dir=str(tmp_path))
    source = tmp_path / "original.glb"
    _, base = load_editable_glb(source)
    vh, th = mesh_identity(base.vertices, base.faces)
    weights = {name: np.zeros(len(base.vertices)) for name in MASK_NAMES}
    weights["tip"][:] = 0.5
    masks = RegionMasks(
        base.vertices,
        base.faces,
        weights,
        pivot=[0, 0, 0],
        centerline_x=0,
        vertex_order_hash=vh,
        topology_id=th,
    )
    parameters = dict.fromkeys(LIMITS, 0)
    parameters["tip_projection_mm"] = 1
    data = export_modified_glb(source, masks, parameters, 0.01)
    _, modified = load_editable_glb(io.BytesIO(data))
    np.testing.assert_array_equal(modified.faces, base.faces)
    np.testing.assert_allclose(modified.vertices, base.vertices + [0, 0, 0.005], atol=1e-7)
    np.testing.assert_allclose(modified.visual.uv, base.visual.uv)
    np.testing.assert_array_equal(
        np.asarray(modified.visual.material.baseColorTexture),
        np.asarray(base.visual.material.baseColorTexture),
    )
    assert np.isfinite(modified.vertex_normals).all()
    _, unchanged = load_editable_glb(source)
    np.testing.assert_array_equal(unchanged.vertices, base.vertices)


def test_reject_multiple_meshes(tmp_path):
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box())
    scene.add_geometry(trimesh.creation.icosphere())
    source = tmp_path / "multi.glb"
    scene.export(source)
    with pytest.raises(ValueError):
        load_editable_glb(source)


def test_external_glb_resource_rejected():
    import json
    import struct

    doc = {"asset": {"version": "2.0"}, "buffers": [{"uri": "../private/input.png", "byteLength": 1}]}
    body = json.dumps(doc).encode()
    body += b" " * (-len(body) % 4)
    blob = struct.pack("<4sIIII", b"glTF", 2, 20 + len(body), len(body), 0x4E4F534A) + body
    with pytest.raises(ValueError, match="external resource"):
        load_editable_glb(io.BytesIO(blob))
