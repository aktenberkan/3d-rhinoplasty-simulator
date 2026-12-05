"""Indexed single-primitive GLB export; no remeshing, merging or UV regeneration."""

import io
import json
import struct
from pathlib import Path

import numpy as np
import trimesh

from geometry.deform import apply_nose_modifications, vertex_normals


def load_editable_glb(path):
    payload = path.read() if hasattr(path, "read") else Path(path).read_bytes()
    if len(payload) < 20:
        raise ValueError("invalid GLB header")
    magic, version, length, json_length, chunk_type = struct.unpack("<4sIIII", payload[:20])
    if magic != b"glTF" or version != 2 or length != len(payload) or chunk_type != 0x4E4F534A:
        raise ValueError("invalid GLB container")
    document = json.loads(payload[20 : 20 + json_length])
    if any("uri" in item for key in ("buffers", "images") for item in document.get(key, [])):
        raise ValueError("self-contained GLB required; external resource references forbidden")
    scene = trimesh.load(io.BytesIO(payload), file_type="glb", force="scene", process=False)
    if len(scene.geometry) != 1 or len(scene.graph.nodes_geometry) != 1:
        raise ValueError("one editable primitive required")
    transform, name = scene.graph[scene.graph.nodes_geometry[0]]
    if not np.allclose(transform, np.eye(4), atol=1e-8):
        raise ValueError("adapter must bake canonical transform")
    mesh = scene.geometry[name]
    vertex_normals(mesh.vertices, mesh.faces)
    return scene, mesh


def export_modified_glb(baseline_path, region_masks, parameters, mm_to_world):
    """Return bytes. Caller owns private storage. Reject degenerate or flipped faces.

    This local orientation check is not a global self-intersection/clinical validator.
    """
    scene, mesh = load_editable_glb(baseline_path)
    original = mesh.vertices.copy()
    positions = apply_nose_modifications(original, mesh.faces, region_masks, parameters, mm_to_world)
    old = original[mesh.faces]
    new = positions[mesh.faces]
    before = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
    after = np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0])
    if np.any(np.einsum("ij,ij->i", before, after) <= 0):
        raise ValueError("export would flip or collapse a face")
    normals = vertex_normals(positions, mesh.faces)
    mesh.vertices = positions
    mesh.vertex_normals = normals
    payload = scene.export(file_type="glb", include_normals=True)
    _, reopened = load_editable_glb(io.BytesIO(payload))
    if not np.array_equal(reopened.faces, mesh.faces) or not np.allclose(reopened.vertices, positions):
        raise ValueError("export changed indexed geometry")
    if hasattr(mesh.visual, "uv") and mesh.visual.uv is not None:
        if not np.allclose(reopened.visual.uv, mesh.visual.uv):
            raise ValueError("export changed UV ordering")
    return payload
