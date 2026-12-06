"""Hair as its own mesh: a shell over the FLAME scalp, fitted to the photos' head outlines.

The editable head stays FLAME (skin texture only). The hair shell is a separate,
non-editable mesh (``hair.glb``):
  * geometry: the FLAME scalp/back-of-head/forehead patch, duplicated and pushed out
    along its normals by a smooth field so that, in every photo, its outline lies on the
    person's head+hair outline (Selfie Multiclass hair + skin), trimmed so shoulders,
    ponytails and hands do not pull it;
  * colour: photo pixels that the segmenter calls hair, projected per view;
  * alpha: how much hair the photos show at each shell point (forehead/temples without
    hair become transparent, so the hairline follows the photo). Parts no photo sees
    (back of the head) keep hair if the person has hair at all.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HEAD_CLASSES = (1, 2, 3)  # hair, body-skin, face-skin
BASE_LIFT = 0.0015  # m: shell never touches the skin (no z-fighting)
SMOOTH_ITERS = 30


@dataclass
class HairShell:
    vertices: np.ndarray   # (M,3) metres, same frame as the head base shape
    faces: np.ndarray      # (K,3) local indices
    src: np.ndarray        # (M,) FLAME vertex each shell vertex came from
    tri_src: np.ndarray    # (K,) FLAME face index of each shell face (for UVs)
    info: dict


def shell_region(topo) -> np.ndarray:
    """FLAME vertices that may carry hair: scalp, back of head, forehead, temples, nape."""
    n = len(topo.template)
    m = topo.masks
    hit = lambda *k: np.isin(np.arange(n), np.concatenate([m[x] for x in k]))  # noqa: E731
    face_core = hit("nose", "lips", "eye_region", "left_eyeball", "right_eyeball", "left_ear", "right_ear")
    v, lm = topo.template, topo.landmarks
    eyes = v[topo.masks["eye_region"]]
    # the face mask's temples/sideburns may carry hair: let the photo alpha draw the hairline there
    lateral = np.abs(v[:, 0]) > 0.85 * np.abs(eyes[:, 0]).max()
    face = hit("face") & ~hit("forehead") & ~(lateral & (v[:, 1] > v[lm["subnasale"], 1]))
    back = v[:, 2] < np.median(v[:, 2])
    neck = hit("neck", "boundary") & ~(back & (v[:, 1] > v[lm["subnasale"], 1] - 0.03))  # nape hair
    low = ~back & (v[:, 1] < v[lm["subnasale"], 1])
    return ~face_core & ~face & ~neck & ~low


def _edges(tri: np.ndarray):
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    return np.unique(np.sort(e, 1), axis=0)


def _vertex_normals(V, tri):
    import torch

    t = torch.as_tensor(tri, device=V.device)
    fn = torch.linalg.cross(V[t[:, 1]] - V[t[:, 0]], V[t[:, 2]] - V[t[:, 0]])
    n = torch.zeros_like(V).index_add_(0, t.reshape(-1), fn.repeat_interleave(3, 0))
    return n / (n.norm(dim=1, keepdim=True) + 1e-12)


def head_mask(probs: np.ndarray) -> np.ndarray:
    """Largest connected blob of hair + skin (the head and whatever hair hangs off it)."""
    import cv2

    mm = (probs[..., list(HEAD_CLASSES)].sum(-1) > 0.5).astype(np.uint8)
    mm = cv2.morphologyEx(mm, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    k, lab, stats, _ = cv2.connectedComponentsWithStats(mm, 8)
    if k <= 1:
        return np.zeros(mm.shape, bool)
    return lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def fit_shell(topo, base: np.ndarray, cams: list, probs: list, steps: int = 80, lift: float = 0.004,
              log: list | None = None) -> HairShell:
    """``base`` (5023,3) head shape; ``cams`` ViewCamera per photo; ``probs`` segmenter maps."""
    import torch
    from scipy import ndimage

    from ai.head_fit import raster_mask

    region = shell_region(topo)
    fsel = np.flatnonzero(region[topo.faces].all(1))
    src = np.unique(topo.faces[fsel])
    remap = -np.ones(len(base), np.int64)
    remap[src] = np.arange(len(src))
    tri = remap[topo.faces[fsel]]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    V0 = torch.as_tensor(base[src], dtype=torch.float32, device=dev)
    N0 = _vertex_normals(V0, tri)
    if ((V0 - torch.as_tensor(base.mean(0), dtype=torch.float32, device=dev)) * N0).sum() < 0:
        N0 = -N0
    # border of the patch (face side) stays near the skin: smooth 0..1 weight by ring distance
    e = _edges(tri)
    fe = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1)
    ue, c = np.unique(fe, axis=0, return_counts=True)
    ring = np.full(len(src), 99)
    ring[np.unique(ue[c == 1])] = 0
    for k in range(1, 6):
        f = ring == k - 1
        nb = np.zeros(len(src), bool)
        nb[e[f[e[:, 0]], 1]] = True
        nb[e[f[e[:, 1]], 0]] = True
        ring[nb & (ring > k)] = k
    wfree = torch.as_tensor(0.5 - 0.5 * np.cos(np.pi * np.clip(ring / 5.0, 0, 1)), dtype=torch.float32, device=dev)
    # smooth displacement: d = M^k z, M = neighbour averaging (keeps the shell free of spikes)
    ii = np.concatenate([e[:, 0], e[:, 1], np.arange(len(src))])
    jj = np.concatenate([e[:, 1], e[:, 0], np.arange(len(src))])
    deg = np.bincount(ii, minlength=len(src)).astype(np.float32)
    M = torch.sparse_coo_tensor(torch.as_tensor(np.stack([ii, jj])), torch.as_tensor(1.0 / deg[ii]),
                                (len(src), len(src))).coalesce().to(dev)

    Md = M.to_dense()
    Mk = torch.linalg.matrix_power(Md, SMOOTH_ITERS)  # small patch: one dense matmul per step

    def smooth(z):
        return Mk @ z

    masks = [head_mask(p) for p in probs]
    wfree_np = wfree.cpu().numpy()
    head_px = {id(c): raster_mask(c.project(base)[0], topo.faces, m.shape) for c, m in zip(cams, masks)}
    # face height in base units, for scale-free distances
    lm = topo.landmarks
    face_h = float(np.linalg.norm(base[lm["nasion"]] - base[lm["subnasale"]])) * 2.6

    def targets(V, cam, mask):
        with torch.no_grad():
            P, _ = cam.project(V)
            cos = cam.facing(_vertex_normals(V, tri))
        P, cos = P.cpu().numpy(), cos.cpu().numpy()
        h, w = mask.shape
        mm = raster_mask(P, tri, (h, w)) | head_px[id(cam)]
        mb = mm & ~ndimage.binary_erosion(mm)
        ib = mask & ~ndimage.binary_erosion(mask)
        if not ib.any() or not mb.any():
            return None
        dist_m = ndimage.distance_transform_edt(~mb)
        _, (ny, nx) = ndimage.distance_transform_edt(~ib, return_indices=True)
        fpx = float(np.linalg.norm(cam.project(base[[lm["nasion"]]])[0] - cam.project(base[[lm["subnasale"]]])[0])) * 2.6
        ear_y = cam.project(base[topo.masks["left_ear"]])[0][:, 1].max()
        xi = np.clip(np.round(P[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(P[:, 1]).astype(int), 0, h - 1)
        cand = (np.abs(cos) < 0.35) & (dist_m[yi, xi] < 2.0) & (P[:, 1] < ear_y) & (wfree_np > 0.05)
        vid = np.flatnonzero(cand)
        tgt = np.stack([nx[yi[vid], xi[vid]], ny[yi[vid], xi[vid]]], 1).astype(np.float32)
        keep = np.linalg.norm(tgt - P[vid], axis=1) < 0.15 * fpx
        if keep.sum() < 20:
            return None
        return torch.as_tensor(vid[keep], device=dev), torch.as_tensor(tgt[keep], device=dev), fpx

    z = torch.full((len(src),), lift, device=dev, requires_grad=True)
    opt = torch.optim.Adam([z], lr=1e-3)
    pairs, hist = [None] * len(cams), []

    def place(z):
        off = BASE_LIFT + wfree * smooth(z).clamp(min=0.0)
        return V0 + off[:, None] * N0, off

    with torch.enable_grad():
        for it in range(steps):
            V, off = place(z)
            if it % 20 == 0:
                pairs = [targets(V.detach(), c, m) for c, m in zip(cams, masks)]
            loss, nv = 0.0, 0
            for cam, pr in zip(cams, pairs):
                if pr is None:
                    continue
                vid, tgt, fpx = pr
                P, _ = cam.project(V[vid])
                r = (P - tgt).norm(dim=1) / fpx
                loss = loss + (torch.sqrt(r ** 2 + 1e-4)).mean()
                nv += 1
            if nv == 0:
                break
            loss = loss / nv + (((off - lift) / face_h) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it % 20 == 0 or it == steps - 1:
                hist.append(round(float(loss), 5))
    with torch.no_grad():
        V, off = place(z)
        V, off = V.cpu().numpy(), off.cpu().numpy()
    info = {"views_used": [p is not None for p in pairs], "loss_history": hist,
            "max_offset_mm": round(float(off.max() * 1000), 1), "mean_offset_mm": round(float(off.mean() * 1000), 1),
            "shell_vertices": int(len(src)), "shell_faces": int(len(tri))}
    if log is not None:
        log.append(f"hair shell: {len(src)} vertices fitted to {sum(info['views_used'])} head outlines, "
                   f"offset mean {info['mean_offset_mm']} mm, max {info['max_offset_mm']} mm")
    return HairShell(V, tri, src, fsel, info)


def hair_alpha(shell: HairShell, cams: list, probs: list, has_hair: bool) -> np.ndarray:
    """Per shell vertex 0..1: visibility-weighted hair probability over the photos."""
    import torch

    tri = shell.faces
    V = torch.as_tensor(shell.vertices, dtype=torch.float32)
    N = _vertex_normals(V, tri).numpy()
    if ((shell.vertices - shell.vertices.mean(0)) * N).sum() < 0:
        N = -N
    num = np.zeros(len(V))
    den = np.zeros(len(V))
    for cam, p in zip(cams, probs):
        P, _ = cam.project(shell.vertices)
        cos = cam.facing(N)
        h, w = p.shape[:2]
        inside = (P[:, 0] >= 0) & (P[:, 0] < w) & (P[:, 1] >= 0) & (P[:, 1] < h)
        wgt = np.where(inside, np.clip(cos, 0, 1) ** 2, 0.0)
        xi = np.clip(np.round(P[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(P[:, 1]).astype(int), 0, h - 1)
        num += wgt * p[yi, xi, 1]
        den += wgt
    seen = den > 0.05
    a = np.where(seen, num / np.maximum(den, 1e-9), 1.0 if has_hair else 0.0)
    # unseen-but-close-to-seen: blend towards the default so the back does not pop
    conf = np.clip(den / 0.3, 0, 1)
    return conf * a + (1 - conf) * (1.0 if has_hair else 0.0)


def export_hair_glb(vertices, faces, uv, rgba, out_path: str) -> None:
    import trimesh
    from PIL import Image

    mesh = trimesh.Trimesh(vertices, faces, process=False, validate=False)
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.column_stack([uv[:, 0], 1.0 - uv[:, 1]]),
        material=trimesh.visual.material.PBRMaterial(
            name="hair", baseColorTexture=Image.fromarray(rgba, "RGBA"), metallicFactor=0.0,
            roughnessFactor=0.9, alphaMode="MASK", alphaCutoff=0.5, doubleSided=True))
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="hair", geom_name="hair")
    scene.export(out_path, file_type="glb", include_normals=True)


def bake_hair(topo, base: np.ndarray, shell: HairShell, cams: list, images: list, probs: list,
              hair_rgb: np.ndarray, has_hair: bool, res: int = 1024):
    """Hair-only colour from the photos into the shell's (FLAME-layout) UVs + alpha.

    Returns (rgba uint8 res x res x 4, per-vertex uv for the local shell vertices incl. seam
    copies, local triangles, seam source indices, photo fraction)."""
    from types import SimpleNamespace

    from ai.mesh_export import split_uv_seams
    from ai.texture_projection import _interp, bake_texture, uv_texel_map, view_samples

    fsel, src = shell.tri_src, shell.src
    full = base.copy()
    full[src] = shell.vertices
    tri_g = topo.faces[fsel]
    N = _vertex_normals(__import__("torch").as_tensor(full, dtype=__import__("torch").float32),
                        topo.faces).numpy()
    if ((full - full.mean(0)) * N).sum() < 0:
        N = -N
    fits, masks = [], []
    for i, (cam, img, p) in enumerate(zip(cams, images, probs)):
        P, d = cam.project(full)
        ncam = N @ cam.A.T
        ncam[:, 2] *= -1  # +z = away from the camera (texture_projection convention)
        fits.append(SimpleNamespace(name=f"v{i}", image_rgb=img, lms2d=None,
                                    vs_proj=np.column_stack([P, d]), normals_cam=ncam))
        masks.append(_soft(p[..., 1]))
    tri_id, bary = uv_texel_map(topo.uv, topo.tri_uv[fsel], res)
    fallback = np.tile(np.asarray(hair_rgb, np.float64), (len(full), 1))
    tex, gen, _ = bake_texture(fits, tri_g, tri_id, bary, fallback, np.ones(len(full), bool),
                               feather_px=4.0, extra_photo_masks=masks)
    occ = tri_id >= 0
    t, w = tri_id[occ], bary[occ]
    num = np.zeros(int(occ.sum()))
    den = np.zeros(int(occ.sum()))
    for f, p in zip(fits, probs):
        hp = SimpleNamespace(**{**vars(f), "image_rgb": np.repeat(p[..., 1:2] * 255.0, 3, 2).astype(np.float32)})
        c, wt, _ = view_samples(hp, tri_g, t, w)
        num += wt * c[:, 0]
        den += wt
    a_full = np.zeros(len(full))
    a_full[src] = hair_alpha(shell, cams, probs, has_hair)  # unseen parts: default, smooth fallback
    conf = np.clip(den / 0.3, 0, 1)
    a = conf * num / np.maximum(den, 1e-9) + (1 - conf) * _interp(a_full[:, None], tri_g, t, w)[:, 0]
    alpha = np.zeros((res, res), np.uint8)
    alpha[occ] = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    import cv2

    alpha = cv2.dilate(alpha, np.ones((3, 3), np.uint8), iterations=4)  # pad islands like the colour
    remap = -np.ones(len(base), np.int64)
    remap[src] = np.arange(len(src))
    tri_l, uv, seam = split_uv_seams(remap[tri_g], topo.tri_uv[fsel], topo.uv, len(src))
    return np.dstack([tex, alpha]), uv, tri_l, seam, float((~gen[occ]).mean())


def _soft(p: np.ndarray, erode_frac: float = 0.004) -> np.ndarray:
    import cv2

    m = (p > 0.5).astype(np.uint8)
    r = max(1, int(round(erode_frac * max(m.shape))))
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), r)
