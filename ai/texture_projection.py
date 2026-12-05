"""Personal UV texture baked from the user's photos (not FaceVerse's latent texture).

FaceVerse V4 ships a UV layout (``uv``, ``tri_uv``). For every texel of the head
UV atlas we know its triangle + barycentric weights (``uv_texel_map``, computed
once per topology and cached). Per photo, each texel's 3D point is projected with
that photo's FaceVerse pose/camera; the sample is kept only if it passes a
z-buffer test, faces the camera and lands inside the photo's own MediaPipe face
hull (``face_photo_mask``), and is weighted by cos(view angle)^2.
Views are colour-balanced to the front view before blending. Texels no photo
sees are filled from FaceVerse's model colour (gain-matched) and flagged in the
returned ``generated_mask`` so they are never reported as photo texture.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ai.faceverse_adapter import ViewFit


def uv_texel_map(uv: np.ndarray, tri_uv: np.ndarray, res: int, cache: Path | None = None):
    """For each texel: triangle index (-1 = empty) and barycentric weights.

    Texel (row, col) centre maps to uv = ((col+.5)/res, (row+.5)/res), i.e. the
    image's top row is v=0 — the glTF convention, so the UVs export unchanged.
    """
    if cache is not None and cache.exists():
        d = np.load(cache)
        return d["tri_id"], d["bary"]
    tri_id = np.full((res, res), -1, np.int32)
    bary = np.zeros((res, res, 3), np.float32)
    p = uv[tri_uv] * res - 0.5  # T,3,2 in texel coordinates
    for t in range(len(tri_uv)):
        a, b, c = p[t]
        x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)).astype(int)
        x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, res - 1), min(y1, res - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        v0, v1 = b - a, c - a
        den = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(den) < 1e-12:
            continue
        px, py = xs - a[0], ys - a[1]
        w1 = (px * v1[1] - v1[0] * py) / den
        w2 = (v0[0] * py - px * v0[1]) / den
        w0 = 1 - w1 - w2
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        tri_id[ys[inside], xs[inside]] = t
        bary[ys[inside], xs[inside]] = np.stack([w0, w1, w2], -1)[inside]
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, tri_id=tri_id, bary=bary)
    return tri_id, bary


def zbuffer_depth(fit: ViewFit, tri: np.ndarray) -> np.ndarray:
    """Per-pixel nearest camera depth via the upstream Sim3DR rasteriser (1e8 = empty)."""
    from Sim3DR import rasterize

    h, w = fit.image_rgb.shape[:2]
    ver = np.ascontiguousarray(fit.vs_proj, dtype=np.float32)
    colors = np.zeros((ver.shape[0], 3), np.float32)
    _, depth = rasterize(ver, np.ascontiguousarray(tri, dtype=np.int32), colors, height=h, width=w, channel=3)
    return depth


def bilinear(img: np.ndarray, xy: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(xy[:, 0], 0, w - 1.001)
    y = np.clip(xy[:, 1], 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    im = img.astype(np.float32)
    return (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x0 + 1] * fx * (1 - fy)
            + im[y0 + 1, x0] * (1 - fx) * fy + im[y0 + 1, x0 + 1] * fx * fy) / 255.0


def _interp(per_vertex: np.ndarray, tri: np.ndarray, t: np.ndarray, w: np.ndarray) -> np.ndarray:
    return (per_vertex[tri[t]] * w[:, :, None]).sum(1)


def face_photo_mask(lms2d: np.ndarray, shape: tuple, feather_frac: float = 0.03) -> np.ndarray:
    """Soft photo-space mask (H,W float32 in [0,1]) of the face actually seen in this photo.

    The z-buffer only tests self-occlusion of the fitted mesh; hair, jewellery,
    hands and background are not in the model, so any mesh point outside the real
    face (behind the jaw, below the ears, past the silhouette) would sample them.
    The mask is the convex hull of all 478 MediaPipe landmarks: in frontal photos
    it equals the face oval; at +-45 deg it still contains the nose and far cheek,
    which the projected FACE_OVAL contour cuts off. Weight ramps from 0 at the
    hull edge to 1 at ``feather_frac`` x face size inside, so the edge is never
    trusted but nothing inside is eroded more than that.
    """
    import cv2

    h, w = shape[:2]
    hull = cv2.convexHull(np.round(lms2d).astype(np.int32))
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, hull, 1)
    size = np.sqrt(max(cv2.contourArea(hull), 1.0))
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    return np.clip(dt / max(feather_frac * size, 1.0), 0, 1).astype(np.float32)


def view_samples(fit: ViewFit, tri: np.ndarray, t: np.ndarray, w: np.ndarray, depth_tol: float = 0.01,
                 photo_mask: np.ndarray | None = None, seg_mask: np.ndarray | None = None,
                 seg_probs: np.ndarray | None = None, stats: dict | None = None):
    """Colour, weight and rejected-sample flags per occupied texel for one photo.

    ``rejected`` = texels that pass visibility/angle but fall outside the
    photo-space face mask (would otherwise have sampled hair/jewellery/background).
    ``seg_mask`` (optional, EXPERIMENTAL) is a second soft photo-space weight (face-skin
    probability ramp) applied on top; samples it zeroes inside the hull are counted in
    ``stats["rejected_seg"]``. With ``seg_probs`` the argmax class of every visible
    sample is counted in ``stats["class_counts"]``.
    """
    h, wd = fit.image_rgb.shape[:2]
    p = _interp(fit.vs_proj, tri, t, w)  # u px, v px, depth
    n = _interp(fit.normals_cam, tri, t, w)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    depth = zbuffer_depth(fit, tri)
    inside = (p[:, 0] >= 0) & (p[:, 0] < wd - 1) & (p[:, 1] >= 0) & (p[:, 1] < h - 1)
    px = np.clip(np.round(p[:, :2]).astype(int), [0, 0], [wd - 1, h - 1])
    zr = fit.vs_proj[:, 2].max() - fit.vs_proj[:, 2].min()
    visible = inside & (p[:, 2] <= depth[px[:, 1], px[:, 0]] + depth_tol * zr)
    # Camera looks along +depth, so camera-facing normals have z < 0; take the
    # sign from the data in case the triangle winding is inward.
    nz = n[:, 2] if np.median(n[visible, 2]) < 0 else -n[:, 2]
    cos = np.clip(-nz, 0, 1)
    weight = np.where(visible & (cos > 0.25), cos ** 2, 0.0)
    rejected = np.zeros(len(weight), bool)
    if stats is not None:
        stats["visible"] = weight > 0
        if seg_probs is not None:
            cls = seg_probs[px[:, 1], px[:, 0]].argmax(1)
            stats["class_of_sample"] = cls
    if photo_mask is not None:
        mw = photo_mask[px[:, 1], px[:, 0]]
        rejected = (weight > 0) & (mw <= 0)
        weight = weight * mw
    if seg_mask is not None:
        sw = seg_mask[px[:, 1], px[:, 0]]
        if stats is not None:
            stats["rejected_seg"] = (weight > 0) & (sw <= 0)
        weight = weight * sw
    return bilinear(fit.image_rgb, p[:, :2]), weight, rejected


def photo_region(fvd: dict) -> np.ndarray:
    """Head vertices allowed to take photo colour: everything except the ears and
    the neck below the jaw, where the FaceVerse fit does not follow the real
    silhouette and projection picks up background/clothing."""
    n = int(fvd["ver_inds"][0])
    ms = fvd["meanshape"][:n]
    ears = (fvd["parsing"]["left_ear"][:n] | fvd["parsing"]["right_ear"][:n]).astype(bool)
    chin_y = ms[int(np.asarray(fvd["keypoints_mediapipe"]).reshape(-1)[152]), 1]  # y points down
    face = fvd["face_mask_bigger"][:n].astype(bool)
    neck = ~face & (ms[:, 1] > chin_y - 25.0)
    return ~(ears | neck)


def bake_texture(fits: list[ViewFit], tri: np.ndarray, tri_id: np.ndarray, bary: np.ndarray,
                 fallback_vertex_colors: np.ndarray, region: np.ndarray, pad_iters: int = 8,
                 feather_px: float = 24.0, use_face_mask: bool = True, seg_probs: list | None = None):
    """Return (texture uint8 HxWx3, generated_mask HxW bool, stats dict).

    ``stats`` = {"per_view": texels with weight > 0, "rejected": texels dropped by
    the photo-space face mask (inside ``region`` only), per view}. With ``seg_probs``
    (EXPERIMENTAL, one H,W,6 Selfie Multiclass probability map per view) only
    face-skin pixels are used on top of the hull, and stats add "rejected_seg" and
    "class_counts" (argmax class of visible in-region samples, per view).

    ``fits[0]`` must be the front view (colour reference). ``tri`` are the
    vertex-index triangles matching ``tri_id`` (same triangle order as tri_uv).
    ``region`` is the per-vertex photo_region mask; photo colour fades out over
    ``feather_px`` texels at its border and at low view confidence.
    """
    import cv2

    occ = tri_id >= 0
    t = tri_id[occ]
    w = bary[occ]
    res = tri_id.shape[0]
    reg = np.zeros((res, res), np.uint8)
    reg[occ] = (_interp(region.astype(np.float32)[:, None], tri, t, w)[:, 0] > 0.5).astype(np.uint8)
    in_reg = reg[occ].astype(bool)
    samples, rejected, rejected_seg, class_counts = [], {}, {}, {}
    for i, f in enumerate(fits):
        pm = face_photo_mask(f.lms2d, f.image_rgb.shape) if use_face_mask else None
        probs = seg_probs[i] if seg_probs is not None else None
        sm = None
        if probs is not None:
            from ai.segmentation import LABELS, skin_weight

            sm = skin_weight(probs)
        st: dict = {}
        c, wt, rej = view_samples(f, tri, t, w, photo_mask=pm, seg_mask=sm, seg_probs=probs, stats=st)
        samples.append((c, wt))
        rejected[f.name] = int((rej & in_reg).sum())
        if probs is not None:
            rejected_seg[f.name] = int((st["rejected_seg"] & in_reg).sum())
            vis_cls = st["class_of_sample"][st["visible"] & in_reg]
            class_counts[f.name] = {lab: int((vis_cls == k).sum()) for k, lab in enumerate(LABELS)}
    ramp = np.clip(cv2.distanceTransform(reg, cv2.DIST_L2, 5) / feather_px, 0, 1)[occ]

    ref_c, ref_w = samples[0]
    balanced = []
    for i, (c, wt) in enumerate(samples):
        gain = np.ones(3)
        both = (wt > 0.3) & (ref_w > 0.3)
        if i > 0 and both.sum() > 500:
            gain = np.median(ref_c[both], 0) / np.maximum(np.median(c[both], 0), 1e-3)
        balanced.append((np.clip(c * gain, 0, 1), wt))

    wsum = sum(wt for _, wt in balanced)
    color = sum(c * wt[:, None] for c, wt in balanced) / np.maximum(wsum, 1e-8)[:, None]
    conf = np.clip(wsum / 0.3, 0, 1) * ramp  # 1 = pure photo, 0 = pure fill
    photo = conf > 0.5

    fb = _interp(fallback_vertex_colors, tri, t, w)
    g = np.median(color[photo], 0) / np.maximum(np.median(fb[photo], 0), 1e-3) if photo.any() else np.ones(3)
    color = color * conf[:, None] + np.clip(fb * g, 0, 1) * (1 - conf[:, None])

    tex = np.zeros((res, res, 3), np.uint8)
    tex[occ] = (color * 255 + 0.5).astype(np.uint8)
    gen = np.zeros((res, res), bool)
    gen[occ] = ~photo

    # pad outside UV islands so bilinear/mip sampling does not bleed black
    filled = occ.copy()
    k = np.ones((3, 3), np.uint8)
    for _ in range(pad_iters):
        grown = cv2.dilate(filled.astype(np.uint8), k).astype(bool) & ~filled
        if not grown.any():
            break
        blur = cv2.blur(tex.astype(np.float32) * filled[..., None], (3, 3))
        cnt = cv2.blur(filled.astype(np.float32), (3, 3))[..., None]
        tex[grown] = (blur / np.maximum(cnt, 1e-6))[grown].astype(np.uint8)
        filled |= grown

    per_view = {f.name: int(((wt > 0) & in_reg).sum()) for f, (_, wt) in zip(fits, balanced)}
    out = {"per_view": per_view, "rejected": rejected}
    if seg_probs is not None:
        out.update(rejected_seg=rejected_seg, class_counts=class_counts)
    return tex, gen, out
