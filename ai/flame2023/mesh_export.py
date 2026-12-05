"""Single indexed embedded-texture GLB, checked after float32 roundtrip."""

import io

import numpy as np
import trimesh
from PIL import Image
from trimesh.exchange.gltf import export_glb

from geometry.export import load_editable_glb
from geometry.nose_regions import mesh_identity


def export_checked(path, vertices, faces, uv, texture, vertex_normals=None):
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    uv = np.asarray(uv, dtype=np.float32)
    mesh = trimesh.Trimesh(vertices, faces, process=False, validate=False)
    if vertex_normals is not None:
        mesh.vertex_normals = vertex_normals
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.column_stack((uv[:, 0], 1 - uv[:, 1])),
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(texture), metallicFactor=0, roughnessFactor=0.8
        ),
    )
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="flame_open", geom_name="flame_open")

    def sampler_policy(tree):
        # Independent per-triangle charts cannot share atlas-wide mip levels.
        tree["samplers"] = [dict(minFilter=9729, magFilter=9729, wrapS=33071, wrapT=33071)]
        for texture_entry in tree.get("textures", []):
            texture_entry["sampler"] = 0

    payload = export_glb(scene, include_normals=True, tree_postprocessor=sampler_policy)
    _, reloaded = load_editable_glb(io.BytesIO(payload))
    if not np.array_equal(reloaded.vertices, vertices) or not np.array_equal(reloaded.faces, faces):
        raise ValueError("glb_changed_vertex_or_face_order")
    # Trimesh converts glTF top-down UVs back into its internal bottom-up convention.
    if not np.allclose(reloaded.visual.uv, np.column_stack((uv[:, 0], 1 - uv[:, 1])), atol=1e-7):
        raise ValueError("glb_changed_uv_order")
    material = reloaded.visual.material
    if material.baseColorTexture is None:
        raise ValueError("embedded_texture_missing")
    vertex_hash, topology = mesh_identity(reloaded.vertices, reloaded.faces)
    with open(path, "wb") as stream:
        stream.write(payload)
    return dict(
        vertex_count=len(vertices),
        face_count=len(faces),
        vertex_order_hash=vertex_hash,
        topology_id=topology,
    )
