"""Visibility-aware continuous photographic bake; legacy triangle fixtures remain available."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from .visibility import normals, rasterize

_TESSELATION_TRIANGLES: np.ndarray | None = None


def _face_tesselation_triangles() -> np.ndarray:
    global _TESSELATION_TRIANGLES
    if _TESSELATION_TRIANGLES is None:
        import mediapipe as mp

        edges = [(c.start, c.end) for c in mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION]
        adj: dict[int, set[int]] = {}
        for a, b in edges:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
        tris = {
            tuple(sorted((a, b, c)))
            for a, b in edges
            for c in adj.get(a, ()) & adj.get(b, ())
        }
        _TESSELATION_TRIANGLES = np.asarray(sorted(tris), dtype=np.int32)
    return _TESSELATION_TRIANGLES


def face_skin_mask(
    image_shape,
    landmarks,
    *,
    erode_fraction: float = 0.015,
    feather_fraction: float = 0.03,
) -> np.ndarray:
    """Build a soft photo-space foreground mask over the detected MediaPipe face mesh.

    Uses MediaPipe's non-convex face tesselation when >=468 landmarks are available
    (falling back to a convex hull for smaller point sets) so concave profile silhouettes
    (philtrum, radix, far orbital rim), wall, hair, collar, and straps cannot leak.
    """
    h, w = int(image_shape[0]), int(image_shape[1])
    pts = np.asarray(landmarks, dtype=np.float32)[:, :2]
    if h <= 0 or w <= 0 or len(pts) < 3 or not np.isfinite(pts).all():
        return np.ones((max(h, 1), max(w, 1)), dtype=float)
    mask = np.zeros((h, w), dtype=np.uint8)
    if len(pts) >= 468:
        tris = _face_tesselation_triangles()
        valid_tris = tris[tris.max(axis=1) < len(pts)]
        polys = np.round(pts[valid_tris]).astype(np.int32)
        cv2.fillPoly(mask, list(polys), 1)
        # Keep the exact non-convex outer silhouette while filling internal eye/lip openings.
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(mask, contours, -1, 1, thickness=-1)
    else:
        hull = cv2.convexHull(np.round(pts).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1)
    span = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]), 1.0))
    erode_px = max(1, int(round(span * float(erode_fraction)))) if erode_fraction > 0 else 0
    if erode_px > 0:
        kernel = np.ones((2 * erode_px + 1, 2 * erode_px + 1), dtype=np.uint8)
        eroded = cv2.erode(mask, kernel)
        if eroded.any():
            mask = eroded
    feather_px = float(max(2.0, span * float(feather_fraction))) if feather_fraction > 0 else 0.0
    if feather_px > 0:
        dist = distance_transform_edt(mask > 0)
        return np.clip(dist / feather_px, 0.0, 1.0)
    return mask.astype(float)


def triangle_atlas(faces, cell=16, atlas_size: int | None = None):
    if not isinstance(cell, int) or cell < 8:
        raise ValueError("triangle chart cell must be an integer >= 8")
    side = int(np.ceil(np.sqrt(len(faces))))
    grid_size = side * cell
    if atlas_size is None:
        size = grid_size
        offset = 0
    else:
        if isinstance(atlas_size, bool) or not isinstance(atlas_size, int) or atlas_size < grid_size:
            raise ValueError(f"atlas_size ({atlas_size}) must be an integer >= {grid_size}")
        size = int(atlas_size)
        offset = (size - grid_size) // 2
    corner = np.array([[2, 2], [cell - 3, 2], [2, cell - 3]], dtype=float)
    origin = np.column_stack((np.arange(len(faces)) % side, np.arange(len(faces)) // side)) * cell + offset
    uv_pixels = (origin[:, None, :] + corner).reshape(-1, 2)
    # glTF/OpenGL samples texel i at normalized coordinate (i + 0.5) / size.
    return (uv_pixels + 0.5) / size, np.arange(len(faces) * 3).reshape(-1, 3), np.asarray(faces).ravel(), size


def bilinear(image, xy):
    xy = np.asarray(xy)
    x = np.clip(xy[:, 0], 0, image.shape[1] - 1)
    y = np.clip(xy[:, 1], 0, image.shape[0] - 1)
    x0 = x.astype(int)
    y0 = y.astype(int)
    x1 = np.minimum(x0 + 1, image.shape[1] - 1)
    y1 = np.minimum(y0 + 1, image.shape[0] - 1)
    a = (x - x0)[:, None]
    b = (y - y0)[:, None]
    return (1 - b) * ((1 - a) * image[y0, x0] + a * image[y0, x1]) + b * (
        (1 - a) * image[y1, x0] + a * image[y1, x1]
    )


def pad_atlas(texture, ids, uv, export_faces, gutter=8):
    """Extend only unused gutter pixels. Never overwrite another surface texel."""
    out = texture.copy()
    size = len(texture)
    if len(np.unique(export_faces)) == export_faces.size:
        # Historical isolated-triangle fixtures reserve individual rectangular tiles.
        for face, tri in enumerate(export_faces):
            pixel = np.rint(uv[tri] * size - 0.5).astype(int)
            x0, y0 = np.maximum(pixel.min(0) - 2, 0)
            x1, y1 = np.minimum(pixel.max(0) + 2, size - 1)
            labels = ids[y0:y1 + 1, x0:x1 + 1]
            own = labels == face
            if not own.any():
                continue
            nearest = distance_transform_edt(~own, return_distances=False, return_indices=True)
            tile = out[y0:y1 + 1, x0:x1 + 1]
            filled = texture[y0:y1 + 1, x0:x1 + 1][nearest[0], nearest[1]]
            tile[labels < 0] = filled[labels < 0]
    elif (ids >= 0).any():
        distance, nearest = distance_transform_edt(ids < 0, return_indices=True)
        padding = (ids < 0) & (distance <= gutter)
        out[padding] = texture[nearest[0][padding], nearest[1][padding]]
    return out


def harmonize_samples(colors, weights, regions):
    """Robust overlap-only Lab exposure/WB offsets; retain local photographic detail."""
    offsets = np.zeros((len(colors), 3), dtype=np.float32)
    if len(colors) < 2 or regions is None:
        return colors, offsets
    lab = cv2.cvtColor(np.asarray(colors, np.float32).reshape(-1, 1, 3) / 255,
                       cv2.COLOR_RGB2Lab).reshape(colors.shape)
    ref = lab[0]
    skin = (regions == 0) & (ref[:, 0] > 28) & (ref[:, 0] < 88) & (ref[:, 1] > 2)
    for i in range(1, len(colors)):
        overlap = skin & (weights[0] > 0.12) & (weights[i] > 0.12)
        overlap &= (lab[i, :, 0] > 28) & (lab[i, :, 0] < 88)
        if overlap.sum() < 50:
            continue
        delta = ref[overlap] - lab[i, overlap]
        median = np.median(delta, axis=0)
        residual = np.linalg.norm(delta - median, axis=1)
        delta = delta[residual <= np.quantile(residual, 0.75)]
        offsets[i] = np.clip(np.median(delta, axis=0), [-10, -5, -5], [10, 5, 5])
        lab[i] += offsets[i]
    corrected = cv2.cvtColor(lab.reshape(-1, 1, 3), cv2.COLOR_Lab2RGB).reshape(colors.shape) * 255
    # Reference view is unchanged, avoiding even conversion-rounding differences.
    corrected[0] = colors[0]
    return np.clip(corrected, 0, 255), offsets


def bake(
    faces,
    uv,
    export_faces,
    size,
    views,
    *,
    depth_tolerance=1e-3,
    normal_power=2.0,
    min_normal_z: float = 0.0,
    dominant_ratio: float | None = None,
    face_regions: np.ndarray | None = None,
    photometric_max_rgb_diff: float | None = None,
    return_diagnostics: bool = False,
    harmonize: bool = False,
):
    if (
        isinstance(normal_power, (bool, np.bool_))
        or not np.isfinite(normal_power)
        or not 1 <= normal_power <= 16
    ):
        raise ValueError("normal_weight_power must be finite in [1,16]")
    if (
        isinstance(min_normal_z, (bool, np.bool_))
        or not np.isfinite(min_normal_z)
        or not 0 <= float(min_normal_z) < 1
    ):
        raise ValueError("min_normal_z must be finite in [0,1)")
    if dominant_ratio is not None and (
        isinstance(dominant_ratio, (bool, np.bool_))
        or not np.isfinite(dominant_ratio)
        or not 0 < float(dominant_ratio) <= 1
    ):
        raise ValueError("dominant_ratio must be finite in (0,1]")
    if photometric_max_rgb_diff is not None and (
        isinstance(photometric_max_rgb_diff, (bool, np.bool_))
        or not np.isfinite(photometric_max_rgb_diff)
        or float(photometric_max_rgb_diff) <= 0
    ):
        raise ValueError("photometric_max_rgb_diff must be finite and > 0")
    region_ids = None if face_regions is None else np.asarray(face_regions, dtype=np.int32)
    if region_ids is not None and region_ids.shape != (len(faces),):
        raise ValueError("face_regions length must match faces")
    # views: image, original per-view posed vertices, original projected image XY/camera Z.
    chart = np.column_stack((np.round(uv * size - 0.5, 9), np.zeros(len(uv))))
    _, ids, bary = rasterize(chart, export_faces, size, size)
    yy, xx = np.nonzero(ids >= 0)
    face_ids = ids[yy, xx]
    b = bary[yy, xx]
    tex_region = None if region_ids is None else region_ids[face_ids]
    accum = np.zeros((len(yy), 3))
    total = np.zeros(len(yy))
    contributions = {}
    per_view_weights = []
    per_view_colors = []
    per_view_in_bounds = []
    per_view_z_ok = []
    per_view_vis_ok = []
    per_view_mask_ok = []
    per_view_normal_z = []
    per_view_xy = []
    per_view_mask_vals = []
    view_names = []
    has_photo_mask = False
    has_region_masks = False
    for view in views:
        image = np.asarray(view["image"], dtype=float)
        projected = np.asarray(view["projected"])
        view_weight = float(view.get("weight", 1.0))
        if not np.isfinite(view_weight) or view_weight <= 0:
            raise ValueError("view weight must be positive and finite")
        depth, depth_face, _ = rasterize(projected, faces, *image.shape[:2])
        xyz = (projected[faces[face_ids]] * b[:, :, None]).sum(1)
        xy = xyz[:, :2]
        pixels = np.rint(xy).astype(int)
        in_bounds = (
            (pixels[:, 0] >= 0)
            & (pixels[:, 0] < image.shape[1])
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < image.shape[0])
        )
        good = in_bounds.copy()
        clipped = np.column_stack(
            (np.clip(pixels[:, 0], 0, image.shape[1] - 1), np.clip(pixels[:, 1], 0, image.shape[0] - 1))
        )
        z = depth[clipped[:, 1], clipped[:, 0]]
        span = max(np.ptp(projected[:, 2]), 1e-8)
        # A raster pixel may miss a very thin boundary; no blind fill through an occluder.
        t = projected[faces]
        ab = t[:, 1] - t[:, 0]
        ac = t[:, 2] - t[:, 0]
        det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        safe = np.where(np.abs(det) > 1e-12, det, np.inf)
        dzdx = (ab[:, 2] * ac[:, 1] - ac[:, 2] * ab[:, 1]) / safe
        dzdy = (ab[:, 0] * ac[:, 2] - ac[:, 0] * ab[:, 2]) / safe
        # Pixel-centre depth differs from the continuous texel projection on sloped surfaces.
        # Bound this quantization error by the local face plane's depth derivatives.
        tolerance = depth_tolerance * span + 0.75 * (np.abs(dzdx[face_ids]) + np.abs(dzdy[face_ids]))
        same_face = depth_face[clipped[:, 1], clipped[:, 0]] == face_ids
        good &= np.isfinite(z) & (same_face | (np.abs(z - xyz[:, 2]) <= tolerance))
        z_ok = good.copy()
        n = normals(np.asarray(view["vertices"]), faces)
        normal = (n[faces[face_ids]] * b[:, :, None]).sum(1)
        if min_normal_z > 0:
            good &= normal[:, 2] >= float(min_normal_z)
        vis_ok = good.copy()
        mask_factor = 1.0
        mask_vals = np.ones(len(yy), dtype=float)
        region_masks = view.get("region_masks")
        if region_masks is not None:
            if tex_region is None:
                raise ValueError("face_regions required when view provides region_masks")
            has_photo_mask = True
            has_region_masks = True
            mask_vals = np.zeros(len(yy), dtype=float)
            for rid, rmask in region_masks.items():
                sel = tex_region == int(rid)
                if not sel.any():
                    continue
                rmask_arr = np.asarray(rmask, dtype=float)
                if rmask_arr.ndim == 2:
                    rmask_arr = rmask_arr[..., None]
                mask_vals[sel] = np.clip(bilinear(rmask_arr, xy[sel])[:, 0], 0.0, 1.0)
            mask_ok = mask_vals > 1e-3
            good &= mask_ok
            mask_factor = mask_vals
        else:
            raw_mask = view.get("mask")
            if raw_mask is not None:
                has_photo_mask = True
                mask_arr = np.asarray(raw_mask, dtype=float)
                if mask_arr.ndim == 2:
                    mask_arr = mask_arr[..., None]
                mask_vals = np.clip(bilinear(mask_arr, xy)[:, 0], 0.0, 1.0)
                mask_ok = mask_vals > 1e-3
                good &= mask_ok
                mask_factor = mask_vals
            else:
                mask_ok = np.ones(len(yy), dtype=bool)
        weight = (np.maximum(normal[:, 2], 0) ** normal_power) * good * view_weight * mask_factor
        # Visibility and semantic masks stay in the detector's working frame. Sample
        # photo color from original EXIF-transposed pixels without a giant z-buffer.
        source_image = np.asarray(view.get("source_image", image))
        if (source_image.ndim != 3 or source_image.shape[2] != 3
                or min(source_image.shape[:2]) < 1 or not np.isfinite(source_image).all()):
            raise ValueError("finite RGB texture source required")
        source_scale = np.array([source_image.shape[1] / image.shape[1],
                                 source_image.shape[0] / image.shape[0]])
        source_xy = (xy + 0.5) * source_scale - 0.5
        color = bilinear(source_image, source_xy)
        per_view_weights.append(weight.astype(np.float64))
        per_view_colors.append(color.astype(np.float64))
        if return_diagnostics:
            per_view_in_bounds.append(in_bounds)
            per_view_z_ok.append(z_ok)
            per_view_vis_ok.append(vis_ok)
            per_view_mask_ok.append(mask_ok)
            per_view_normal_z.append(normal[:, 2].astype(np.float32))
            per_view_xy.append(xy.astype(np.float32))
            per_view_mask_vals.append(mask_vals.astype(np.float32))
        view_names.append(view["name"])
    dominant_view_idx = np.full(len(yy), -1, dtype=np.int32)
    conflict_mask = np.zeros(len(yy), dtype=bool)
    lab_offsets = np.zeros((len(views), 3))
    if per_view_weights:
        w_stack = np.stack(per_view_weights, axis=0)
        c_stack = np.stack(per_view_colors, axis=0)
        if harmonize:
            c_stack, lab_offsets = harmonize_samples(c_stack, w_stack, tex_region)
            per_view_colors = list(c_stack)
        if dominant_ratio is not None:
            max_w = w_stack.max(axis=0)
            dom_idx = np.argmax(w_stack, axis=0)
            keep = (max_w[None, :] > 0) & (w_stack >= float(dominant_ratio) * max_w[None, :])
            if photometric_max_rgb_diff is not None:
                dom_color = c_stack[dom_idx, np.arange(len(yy))]
                rgb_diff = np.linalg.norm(c_stack - dom_color[None, :, :], axis=-1)
                keep &= rgb_diff <= float(photometric_max_rgb_diff)
            w_stack = w_stack * keep
        accum = (c_stack * w_stack[:, :, None]).sum(axis=0, dtype=np.float64)
        total = w_stack.sum(axis=0, dtype=np.float64)
        sourced_tmp = total > 0
        if sourced_tmp.any():
            dominant_view_idx[sourced_tmp] = np.argmax(w_stack[:, sourced_tmp], axis=0).astype(np.int32)
        for vi, v_name in enumerate(view_names):
            contributions[v_name] = int(np.count_nonzero(w_stack[vi]))
        if len(view_names) >= 2:
            mw = np.maximum(w_stack.max(axis=0), 1e-12)
            active = (w_stack > 0.15 * mw[None, :]) & sourced_tmp[None, :]
            multi = active.sum(axis=0) >= 2
            high = np.max(np.where(active[:, :, None], c_stack, -np.inf), axis=0)
            low = np.min(np.where(active[:, :, None], c_stack, np.inf), axis=0)
            conflict_mask = multi & (np.linalg.norm(high - low, axis=-1) > 35.0)
    sourced = total > 0
    texture = np.full((size, size, 3), 128, np.uint8)
    colors = np.full((len(yy), 3), 128.0)
    colors[sourced] = accum[sourced] / total[sourced, None]
    texture[yy, xx] = np.clip(colors, 0, 255).astype(np.uint8)
    texture = pad_atlas(texture, ids, uv, export_faces)
    coverage = dict(
        occupied_texels=len(yy),
        photo_texels=int(sourced.sum()),
        photo_fraction=float(sourced.mean()) if len(sourced) else 0,
        fallback_fraction=float((~sourced).mean()) if len(sourced) else 1,
        fallback="neutral_gray_unobserved",
        view_contributions=contributions,
        normal_weight_power=float(normal_power),
        min_normal_z=float(min_normal_z),
        dominant_view_ratio=float(dominant_ratio) if dominant_ratio is not None else None,
        photometric_max_rgb_diff=float(photometric_max_rgb_diff) if photometric_max_rgb_diff is not None else None,
        photo_space_masking=has_photo_mask,
        region_gated_masking=has_region_masks,
        multi_view_conflict_texels=int(conflict_mask.sum()),
        method="connected_charts_zbuffer_normal_weighted_texel_centers_v3",
        color_harmonization=dict(enabled=harmonize, space="CIELAB", offsets=lab_offsets.tolist()),
        uv_convention="top_down_texel_centers_(i+0.5)/size",
        padding="unused_gutter_only_nearest_surface_excluded_from_coverage",
        texture_sampling="linear_no_mipmaps_chart_isolation",
        external_occlusion="not_modeled",
    )
    if tex_region is not None:
        region_names = (("face", 0), ("ears", 1), ("scalp", 2), ("neck", 3))
        coverage["region_coverage"] = {
            rname: (round(float(sourced[tex_region == rid].mean()), 4) if np.any(tex_region == rid) else 0.0)
            for rname, rid in region_names
        }
        coverage["region_texel_counts"] = {
            rname: {
                "occupied": int(np.count_nonzero(tex_region == rid)),
                "photo": int(np.count_nonzero(sourced & (tex_region == rid))),
            }
            for rname, rid in region_names
        }
    if return_diagnostics:
        return texture, coverage, {
            "ids": ids,
            "yy": yy,
            "xx": xx,
            "face_ids": face_ids,
            "bary": b,
            "sourced": sourced,
            "tex_region": tex_region,
            "dominant_view_idx": dominant_view_idx,
            "conflict_mask": conflict_mask,
            "view_names": list(view_names),
            "per_view_in_bounds": per_view_in_bounds,
            "per_view_z_ok": per_view_z_ok,
            "per_view_vis_ok": per_view_vis_ok,
            "per_view_mask_ok": per_view_mask_ok,
            "per_view_normal_z": per_view_normal_z,
            "per_view_xy": per_view_xy,
            "per_view_mask_vals": per_view_mask_vals,
            "per_view_colors": per_view_colors,
            "per_view_weights": per_view_weights,
        }
    return texture, coverage
