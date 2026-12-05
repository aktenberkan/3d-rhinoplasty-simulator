"""Single-primitive GLB export (head + eyeballs) with one texture atlas.

Contract (docs/ai-backend-handoff.md): one indexed primitive, one scene
instance, identity node transform, per-vertex UV, embedded texture.

Vertex order (deterministic, documented in ``segments`` of the returned info):
  [0, 13916)            FaceVerse head vertices, same order as FaceVerse
  [13916, 13916+S)      head UV-seam copies (``seam_source`` -> FaceVerse vertex)
  then left eye, then right eye (each: FaceVerse eye vertices + their seam copies)
A seam copy sits at the same position as its source; nose masks have no seam
copies (checked) and eyes carry zero mask weight.

Atlas (W=2*H): head texture in the left half; left/right FaceVerse template eye
textures in the top-right quarter cells. UVs use "v down from the top row",
the glTF convention (FaceVerse templates use the same, verified by render).

Coordinates: FaceVerse is x = subject's left, y down, z backward. Exported as
RH_Y_UP_Z_FORWARD (x, -y, -z): a 180 deg rotation about X, so handedness and
winding are preserved. Units are FaceVerse model units, NOT calibrated.
"""
from __future__ import annotations

import numpy as np

TO_RH_Y_UP_Z_FORWARD = np.array([1.0, -1.0, -1.0])
FV_UNIT = 100.0  # FaceVerse divides npy shapes by 100; multiply back

# (u0, v0, du, dv) of each segment's cell in the atlas, in atlas UV units
ATLAS_CELLS = {
    "head": (0.0, 0.0, 0.5, 1.0),
    "left_eye": (0.5, 0.0, 0.25, 0.5),
    "right_eye": (0.75, 0.0, 0.25, 0.5),
}


def to_export_frame(vs_canonical: np.ndarray) -> np.ndarray:
    return vs_canonical * FV_UNIT * TO_RH_Y_UP_Z_FORWARD


def split_uv_seams(tri: np.ndarray, tri_uv: np.ndarray, uv: np.ndarray, n_base: int, v_offset: int = 0):
    """Unique (vertex, uv) pairs; the first ``n_base`` outputs keep FaceVerse order.

    Returns (local triangles, per-vertex uv, seam_source local indices).
    """
    tri = tri - v_offset
    first_uv = np.full(n_base, -1, np.int64)
    extra: dict[tuple[int, int], int] = {}
    seam_source: list[int] = []
    out_tri = np.empty_like(tri)
    for k, (v, u) in enumerate(zip(tri.ravel(), tri_uv.ravel())):
        if first_uv[v] < 0:
            first_uv[v] = u
        if first_uv[v] == u:
            out_tri.flat[k] = v
        else:
            key = (int(v), int(u))
            if key not in extra:
                extra[key] = n_base + len(extra)
                seam_source.append(int(v))
            out_tri.flat[k] = extra[key]
    if (first_uv < 0).any():
        raise ValueError("unreferenced vertices in segment")
    extra_uv = uv[[u for (_, u) in extra]].reshape(-1, 2)
    return out_tri, np.concatenate([uv[first_uv], extra_uv]), np.array(seam_source, np.int64)


def build_atlas(head_texture: np.ndarray, fvd: dict) -> np.ndarray:
    import cv2

    h = head_texture.shape[0]
    atlas = np.zeros((h, 2 * h, 3), np.uint8)
    atlas[:, :h] = head_texture
    cell = h // 2
    for seg, key in (("left_eye", "texture_lefteye"), ("right_eye", "texture_righteye")):
        u0 = int(ATLAS_CELLS[seg][0] * 2 * h)
        atlas[:cell, u0:u0 + cell] = cv2.resize(fvd[key], (cell, cell), interpolation=cv2.INTER_AREA)
    return atlas


def build_mesh(fvd: dict, vs_canonical: np.ndarray):
    """Positions, faces, atlas UVs, smooth normals and segment bookkeeping."""
    import trimesh

    vi, ti = fvd["ver_inds"], fvd["tri_inds"]
    pos = to_export_frame(vs_canonical)
    spans = {"head": (0, vi[0], 0, ti[0]), "left_eye": (vi[0], vi[1], ti[0], ti[1]),
             "right_eye": (vi[1], vi[2], ti[1], ti[2])}
    P, F, U, N, segments, seam_src_global = [], [], [], [], {}, []
    offset = 0
    for seg, (vs, ve, ts, te) in spans.items():
        vs, ve, ts, te = int(vs), int(ve), int(ts), int(te)
        n = ve - vs
        tri, uv, seam = split_uv_seams(fvd["tri"][ts:te], fvd["tri_uv"][ts:te], fvd["uv"], n, vs)
        p_local = pos[vs:ve]
        welded = trimesh.Trimesh(p_local, fvd["tri"][ts:te] - vs, process=False, validate=False)
        wn = np.asarray(welded.vertex_normals)
        u0, v0, du, dv = ATLAS_CELLS[seg]
        P.append(np.concatenate([p_local, p_local[seam]]))
        N.append(np.concatenate([wn, wn[seam]]))
        U.append(np.column_stack([u0 + uv[:, 0] * du, v0 + uv[:, 1] * dv]))
        F.append(tri + offset)
        count = n + len(seam)
        segments[seg] = {"start": offset, "end": offset + count, "faceverse_start": vs,
                         "faceverse_count": n, "seam_copies": int(len(seam))}
        seam_src_global += [(offset + n + k, int(vs + s)) for k, s in enumerate(seam)]
        offset += count
    return (np.concatenate(P), np.concatenate(F), np.concatenate(U), np.concatenate(N),
            segments, seam_src_global)


def export_glb(vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray,
               normals: np.ndarray, atlas: np.ndarray, out_path: str) -> None:
    import trimesh
    from PIL import Image

    mesh = trimesh.Trimesh(vertices, faces, process=False, validate=False)
    mesh.vertex_normals = normals
    # trimesh flips v on glTF export (assumes OpenGL v-up); pre-flip so the file
    # stores our top-row-origin UVs unchanged.
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.column_stack([uv[:, 0], 1.0 - uv[:, 1]]),
        material=trimesh.visual.material.PBRMaterial(
            name="head_photo_atlas", baseColorTexture=Image.fromarray(atlas),
            metallicFactor=0.0, roughnessFactor=0.8),
    )
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="head", geom_name="head")
    scene.export(out_path, file_type="glb", include_normals=True)
