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

The per-texel work (interpolation, photo sampling, blending) runs in torch on the GPU when CUDA
is available (``RHINO_TEXTURE_GPU=0`` forces the NumPy path, which stays the reference).
"""
from __future__ import annotations

import os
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
                 seg_probs: np.ndarray | None = None, stats: dict | None = None,
                 scalp_texel: np.ndarray | None = None, scalp_mask: np.ndarray | None = None):
    """Colour, weight and rejected-sample flags per occupied texel for one photo.

    ``rejected`` = texels that pass visibility/angle but fall outside the
    photo-space face mask (would otherwise have sampled hair/jewellery/background).
    ``seg_mask`` (optional, EXPERIMENTAL) is a second soft photo-space weight (face-skin
    probability ramp) applied on top; samples it zeroes inside the hull are counted in
    ``stats["rejected_seg"]``. With ``seg_probs`` the argmax class of every visible
    sample is counted in ``stats["class_counts"]``.
    ``scalp_mask`` (EXPERIMENTAL head fit) replaces ``photo_mask`` on texels flagged in
    ``scalp_texel``: the scalp only takes pixels this mask admits (hair).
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
        if scalp_mask is not None:
            mw = np.where(scalp_texel, scalp_mask[px[:, 1], px[:, 0]], mw)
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
                 feather_px: float = 24.0, use_face_mask: bool = True, seg_probs: list | None = None,
                 scalp_region: np.ndarray | None = None, scalp_photo_masks: list | None = None,
                 extra_photo_masks: list | None = None, front_priority: float = 0.0, extend_fill_px: float = 0.0):
    """Return (texture uint8 HxWx3, generated_mask HxW bool, stats dict).

    ``extend_fill_px`` > 0: unseen texels do not jump to the flat fallback colour; the photo colours
    are extended smoothly outwards (push-pull) and fade to the fallback over that many texels, so
    there is no hard line where the photos end (temples, scalp).

    ``front_priority`` (0..1): side views lose that share of their weight where the front
    view sees the texel well, so their different lighting does not smear the face.

    ``stats`` = {"per_view": texels with weight > 0, "rejected": texels dropped by
    the photo-space face mask (inside ``region`` only), per view}. With ``seg_probs``
    (EXPERIMENTAL, one H,W,6 Selfie Multiclass probability map per view) only
    face-skin pixels are used on top of the hull, and stats add "rejected_seg" and
    "class_counts" (argmax class of visible in-region samples, per view).

    ``fits[0]`` must be the front view (colour reference). ``tri`` are the
    vertex-index triangles matching ``tri_id`` (same triangle order as tri_uv).
    ``region`` is the per-vertex photo_region mask; photo colour fades out over
    ``feather_px`` texels at its border and at low view confidence.
    EXPERIMENTAL head fit: texels of ``scalp_region`` vertices use ``scalp_photo_masks[i]``
    (hair pixels) instead of the landmark hull; views without landmarks (profiles) then
    colour the scalp only. ``extra_photo_masks[i]`` (or None) widens view i's hull mask.
    """
    import cv2

    dev = _texture_device()
    if dev is not None:
        return _bake_texture_torch(dev, fits, tri, tri_id, bary, fallback_vertex_colors, region, pad_iters,
                                   feather_px, use_face_mask, seg_probs, scalp_region, scalp_photo_masks,
                                   extra_photo_masks, front_priority, extend_fill_px)
    occ = tri_id >= 0
    t = tri_id[occ]
    w = bary[occ]
    res = tri_id.shape[0]
    reg = np.zeros((res, res), np.uint8)
    reg[occ] = (_interp(region.astype(np.float32)[:, None], tri, t, w)[:, 0] > 0.5).astype(np.uint8)
    in_reg = reg[occ].astype(bool)
    scalp_t = (None if scalp_region is None
               else _interp(scalp_region.astype(np.float32)[:, None], tri, t, w)[:, 0] > 0.5)
    samples, rejected, rejected_seg, class_counts = [], {}, {}, {}
    for i, f in enumerate(fits):
        pm, probs, sm = _view_masks(i, f, use_face_mask, extra_photo_masks, seg_probs)
        st: dict = {}
        c, wt, rej = view_samples(f, tri, t, w, photo_mask=pm, seg_mask=sm, seg_probs=probs, stats=st,
                                  scalp_texel=scalp_t,
                                  scalp_mask=scalp_photo_masks[i] if scalp_photo_masks is not None else None)
        samples.append((c, wt))
        rejected[f.name] = int((rej & in_reg).sum())
        if probs is not None:
            rejected_seg[f.name] = int((st["rejected_seg"] & in_reg).sum())
            vis_cls = st["class_of_sample"][st["visible"] & in_reg]
            class_counts[f.name] = {lab: int((vis_cls == k).sum()) for k, lab in enumerate(_labels())}
    ramp = np.clip(cv2.distanceTransform(reg, cv2.DIST_L2, 5) / feather_px, 0, 1)[occ]

    ref_c, ref_w = samples[0]
    balanced = []
    for i, (c, wt) in enumerate(samples):
        gain = np.ones(3)
        both = (wt > 0.3) & (ref_w > 0.3)
        if i > 0 and both.sum() > 500:
            gain = np.median(ref_c[both], 0) / np.maximum(np.median(c[both], 0), 1e-3)
        balanced.append((np.clip(c * gain, 0, 1), wt))

    if front_priority > 0:
        fconf = np.clip(balanced[0][1] / 0.3, 0, 1)
        balanced = [balanced[0]] + [(c, wt * (1 - front_priority * fconf)) for c, wt in balanced[1:]]
    wsum = sum(wt for _, wt in balanced)
    color = sum(c * wt[:, None] for c, wt in balanced) / np.maximum(wsum, 1e-8)[:, None]
    conf = np.clip(wsum / 0.3, 0, 1) * ramp  # 1 = pure photo, 0 = pure fill
    photo = conf > 0.5

    fb = _interp(fallback_vertex_colors, tri, t, w)
    g = np.median(color[photo], 0) / np.maximum(np.median(fb[photo], 0), 1e-3) if photo.any() else np.ones(3)
    fill = np.clip(fb * g, 0, 1)
    if extend_fill_px > 0:
        fill = _extend_fill(color, conf, fill, occ, extend_fill_px)
    color = color * conf[:, None] + fill * (1 - conf[:, None])

    tex = np.zeros((res, res, 3), np.uint8)
    tex[occ] = (color * 255 + 0.5).astype(np.uint8)
    gen = np.zeros((res, res), bool)
    gen[occ] = ~photo
    _pad_islands(tex, occ, pad_iters)

    per_view = {f.name: int(((wt > 0) & in_reg).sum()) for f, (_, wt) in zip(fits, balanced)}
    out = {"per_view": per_view, "rejected": rejected}
    if seg_probs is not None:
        out.update(rejected_seg=rejected_seg, class_counts=class_counts)
    return tex, gen, out


def _extend_fill(color, conf, fill, occ, falloff_px):
    """Fill colour per occupied texel: photo colours pushed outwards (push-pull pyramid over the
    confident photo texels), fading into ``fill`` with distance from them. Only on the largest UV
    island (the head); smaller islands (eyeballs) keep ``fill``."""
    import cv2

    res = occ.shape[0]
    n_lab, lab = cv2.connectedComponents(occ.astype(np.uint8), connectivity=8)
    if n_lab < 2:
        return fill
    head = lab == 1 + int(np.argmax(np.bincount(lab[occ])[1:]))
    w = np.zeros((res, res), np.float32)
    w[occ] = conf > 0.9  # clean photo texels only (beyond the feathered border)
    w[~head] = 0
    if not w.any():
        return fill
    c = np.zeros((res, res, 3), np.float32)
    c[occ] = color * w[occ][:, None]
    levels = [(c, w)]
    while levels[-1][1].shape[0] > 8:
        levels.append((cv2.pyrDown(levels[-1][0]), cv2.pyrDown(levels[-1][1])))
    c, ww = levels[-1]
    F = c / np.maximum(ww, 1e-6)[..., None]
    F[ww <= 1e-6] = color[w[occ] > 0].mean(0)
    for c, ww in reversed(levels[:-1]):
        up = cv2.resize(F, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        a = np.clip(ww / 0.5, 0, 1)[..., None]
        F = a * (c / np.maximum(ww, 1e-6)[..., None]) + (1 - a) * up
    d = cv2.distanceTransform((w < 0.5).astype(np.uint8), cv2.DIST_L2, 5)[occ]
    k = (np.exp(-d / falloff_px) * head[occ])[:, None]
    return np.clip(k * F[occ] + (1 - k) * fill, 0, 1)


def _pad_islands(tex: np.ndarray, occ: np.ndarray, pad_iters: int) -> None:
    """Pad outside UV islands (in place) so bilinear/mip sampling does not bleed black."""
    import cv2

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


def _labels():
    from ai.segmentation import LABELS

    return LABELS


def _view_masks(i, f, use_face_mask, extra_photo_masks, seg_probs):
    """(landmark-hull photo mask or None, segmentation probabilities or None, skin weight or None)."""
    if use_face_mask and f.lms2d is None:  # silhouette-only profile: no landmark hull
        pm = np.zeros(f.image_rgb.shape[:2], np.float32)
    else:
        pm = face_photo_mask(f.lms2d, f.image_rgb.shape) if use_face_mask else None
    if pm is not None and extra_photo_masks is not None and extra_photo_masks[i] is not None:
        pm = np.maximum(pm, extra_photo_masks[i])
    probs = seg_probs[i] if seg_probs is not None and i < len(seg_probs) else None  # profiles: none
    sm = None
    if probs is not None:
        from ai.segmentation import skin_weight

        sm = skin_weight(probs)
    return pm, probs, sm


def _texture_device():
    """CUDA device for the per-texel texture work, or None (NumPy reference path)."""
    if os.environ.get("RHINO_TEXTURE_GPU", "1") != "1":
        return None
    try:
        import torch
    except ImportError:
        return None
    return torch.device("cuda") if torch.cuda.is_available() else None


def _bake_texture_torch(dev, fits, tri, tri_id, bary, fallback_vertex_colors, region, pad_iters, feather_px,
                        use_face_mask, seg_probs, scalp_region, scalp_photo_masks, extra_photo_masks,
                        front_priority, extend_fill_px=0.0):
    """Same maths as ``bake_texture``'s NumPy path, per texel on the GPU (float32)."""
    import cv2
    import torch

    T = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), device=dev).to(dt)  # noqa: E731
    occ = tri_id >= 0
    res = tri_id.shape[0]
    idx = T(tri, torch.long)[T(tri_id[occ], torch.long)]  # K,3 vertex ids per texel
    w = T(bary[occ])

    def interp(pv):
        return (pv[idx] * w[:, :, None]).sum(1)

    reg_t = interp(T(region, torch.float32)[:, None])[:, 0] > 0.5
    reg = np.zeros((res, res), np.uint8)
    reg[occ] = reg_t.cpu().numpy()
    in_reg = reg_t
    scalp_t = None if scalp_region is None else interp(T(scalp_region, torch.float32)[:, None])[:, 0] > 0.5

    def bilinear_t(im, xy):
        h, wd = im.shape[:2]
        x = xy[:, 0].clamp(0, wd - 1.001)
        y = xy[:, 1].clamp(0, h - 1.001)
        x0, y0 = x.floor().long(), y.floor().long()
        fx, fy = (x - x0)[:, None], (y - y0)[:, None]
        return (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x0 + 1] * fx * (1 - fy)
                + im[y0 + 1, x0] * (1 - fx) * fy + im[y0 + 1, x0 + 1] * fx * fy) / 255.0

    samples, rejected, rejected_seg, class_counts = [], {}, {}, {}
    for i, f in enumerate(fits):
        pm, probs, sm = _view_masks(i, f, use_face_mask, extra_photo_masks, seg_probs)
        h, wd = f.image_rgb.shape[:2]
        p = interp(T(f.vs_proj))
        n = interp(T(f.normals_cam))
        n = n / (n.norm(dim=1, keepdim=True) + 1e-9)
        depth = T(zbuffer_depth(f, tri))
        inside = (p[:, 0] >= 0) & (p[:, 0] < wd - 1) & (p[:, 1] >= 0) & (p[:, 1] < h - 1)
        px = p[:, :2].round().long()
        px[:, 0].clamp_(0, wd - 1)
        px[:, 1].clamp_(0, h - 1)
        zr = float(f.vs_proj[:, 2].max() - f.vs_proj[:, 2].min())
        visible = inside & (p[:, 2] <= depth[px[:, 1], px[:, 0]] + 0.01 * zr)
        flip = bool(visible.any()) and float(n[visible, 2].median()) < 0
        nz = n[:, 2] if flip else -n[:, 2]
        cos = (-nz).clamp(0, 1)
        wt = torch.where(visible & (cos > 0.25), cos ** 2, torch.zeros_like(cos))
        seen = wt > 0  # before the photo masks (NumPy path: stats["visible"])
        rej = torch.zeros_like(visible)
        if pm is not None:
            mw = T(pm)[px[:, 1], px[:, 0]]
            if scalp_photo_masks is not None and scalp_photo_masks[i] is not None:
                mw = torch.where(scalp_t, T(scalp_photo_masks[i])[px[:, 1], px[:, 0]], mw)
            rej = (wt > 0) & (mw <= 0)
            wt = wt * mw
        if sm is not None:
            sw = T(sm)[px[:, 1], px[:, 0]]
            rejected_seg[f.name] = int(((wt > 0) & (sw <= 0) & in_reg).sum())
            cls = T(probs)[px[:, 1], px[:, 0]].argmax(1)[seen & in_reg]
            class_counts[f.name] = {lab: int((cls == k).sum()) for k, lab in enumerate(_labels())}
            wt = wt * sw
        samples.append((bilinear_t(T(f.image_rgb), p[:, :2]), wt))
        rejected[f.name] = int((rej & in_reg).sum())
    ramp = T(np.clip(cv2.distanceTransform(reg, cv2.DIST_L2, 5) / feather_px, 0, 1)[occ])

    def median(x):
        return torch.quantile(x, 0.5, dim=0) if len(x) <= 16_000_000 // x.shape[1] else x.median(0).values

    ref_c, ref_w = samples[0]
    balanced = []
    for i, (c, wt) in enumerate(samples):
        gain = torch.ones(3, device=dev)
        both = (wt > 0.3) & (ref_w > 0.3)
        if i > 0 and int(both.sum()) > 500:
            gain = median(ref_c[both]) / median(c[both]).clamp_min(1e-3)
        balanced.append(((c * gain).clamp(0, 1), wt))
    if front_priority > 0:
        fconf = (balanced[0][1] / 0.3).clamp(0, 1)
        balanced = [balanced[0]] + [(c, wt * (1 - front_priority * fconf)) for c, wt in balanced[1:]]
    wsum = sum(wt for _, wt in balanced)
    color = sum(c * wt[:, None] for c, wt in balanced) / wsum.clamp_min(1e-8)[:, None]
    conf = (wsum / 0.3).clamp(0, 1) * ramp
    photo = conf > 0.5
    fb = interp(T(fallback_vertex_colors))
    g = median(color[photo]) / median(fb[photo]).clamp_min(1e-3) if bool(photo.any()) else torch.ones(3, device=dev)
    fill = (fb * g).clamp(0, 1)
    if extend_fill_px > 0:
        fill = T(_extend_fill(color.cpu().numpy(), conf.cpu().numpy(), fill.cpu().numpy(), occ, extend_fill_px))
    color = color * conf[:, None] + fill * (1 - conf[:, None])

    tex = np.zeros((res, res, 3), np.uint8)
    tex[occ] = (color * 255 + 0.5).to(torch.uint8).cpu().numpy()
    gen = np.zeros((res, res), bool)
    gen[occ] = (~photo).cpu().numpy()
    _pad_islands(tex, occ, pad_iters)
    per_view = {f.name: int(((wt > 0) & in_reg).sum()) for f, (_, wt) in zip(fits, balanced)}
    out = {"per_view": per_view, "rejected": rejected}
    if seg_probs is not None:
        out.update(rejected_seg=rejected_seg, class_counts=class_counts)
    return tex, gen, out
