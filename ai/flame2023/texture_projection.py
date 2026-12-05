"""Original deterministic per-triangle UV charts and visibility-aware photo bake.

Seam copies are explicit, made once before export/binding. No licensed texture asset.
Chart packing is a portable baseline; it sacrifices atlas efficiency for determinism.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt

from .visibility import normals, rasterize


def triangle_atlas(faces, cell=16):
    if not isinstance(cell, int) or cell < 8:
        raise ValueError("triangle chart cell must be an integer >= 8")
    side = int(np.ceil(np.sqrt(len(faces))))
    size = side * cell
    corner = np.array([[2, 2], [cell - 3, 2], [2, cell - 3]], dtype=float)
    origin = np.column_stack((np.arange(len(faces)) % side, np.arange(len(faces)) // side)) * cell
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


def bake(faces, uv, export_faces, size, views, *, depth_tolerance=1e-3, normal_power=2.0):
    if (
        isinstance(normal_power, (bool, np.bool_))
        or not np.isfinite(normal_power)
        or not 1 <= normal_power <= 16
    ):
        raise ValueError("normal_weight_power must be finite in [1,16]")
    # views: image, original per-view posed vertices, original projected image XY/camera Z.
    chart = np.column_stack((np.round(uv * size - 0.5, 9), np.zeros(len(uv))))
    _, ids, bary = rasterize(chart, export_faces, size, size)
    yy, xx = np.nonzero(ids >= 0)
    face_ids = ids[yy, xx]
    b = bary[yy, xx]
    accum = np.zeros((len(yy), 3))
    total = np.zeros(len(yy))
    contributions = {}
    for view in views:
        image = np.asarray(view["image"], dtype=float)
        projected = np.asarray(view["projected"])
        depth, depth_face, _ = rasterize(projected, faces, *image.shape[:2])
        xyz = (projected[faces[face_ids]] * b[:, :, None]).sum(1)
        xy = xyz[:, :2]
        pixels = np.rint(xy).astype(int)
        good = (
            (pixels[:, 0] >= 0)
            & (pixels[:, 0] < image.shape[1])
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < image.shape[0])
        )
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
        n = normals(np.asarray(view["vertices"]), faces)
        normal = (n[faces[face_ids]] * b[:, :, None]).sum(1)
        weight = np.maximum(normal[:, 2], 0) ** normal_power * good
        color = bilinear(image, xy)
        accum += color * weight[:, None]
        total += weight
        contributions[view["name"]] = int(np.count_nonzero(weight))
    sourced = total > 0
    texture = np.full((size, size, 3), 128, np.uint8)
    colors = np.full((len(yy), 3), 128.0)
    colors[sourced] = accum[sourced] / total[sourced, None]
    texture[yy, xx] = np.clip(colors, 0, 255).astype(np.uint8)
    # Fill each chart's own reserved tile using its nearest triangle texel.
    # Padding cannot become evidence of photo coverage or borrow another chart.
    for face in range(len(faces)):
        pixel = np.rint(uv[export_faces[face]] * size - 0.5).astype(int)
        x0, y0 = np.maximum(pixel.min(0) - 2, 0)
        x1, y1 = np.minimum(pixel.max(0) + 2, size - 1)
        own = ids[y0 : y1 + 1, x0 : x1 + 1] == face
        if not own.any():
            continue
        nearest = distance_transform_edt(~own, return_distances=False, return_indices=True)
        tile = texture[y0 : y1 + 1, x0 : x1 + 1]
        # Copy first: the assignment must not depend on traversal order.
        filled = tile[nearest[0], nearest[1]].copy()
        tile[~own] = filled[~own]
    coverage = dict(
        occupied_texels=len(yy),
        photo_texels=int(sourced.sum()),
        photo_fraction=float(sourced.mean()) if len(sourced) else 0,
        fallback_fraction=float((~sourced).mean()) if len(sourced) else 1,
        fallback="neutral_gray_unobserved",
        view_contributions=contributions,
        normal_weight_power=float(normal_power),
        method="triangle_charts_zbuffer_normal_weighted_texel_centers_v2",
        uv_convention="top_down_texel_centers_(i+0.5)/size",
        padding="nearest_same_chart_reserved_tile_excluded_from_coverage",
        texture_sampling="linear_no_mipmaps_chart_isolation",
        external_occlusion="not_modeled",
    )
    return texture, coverage
