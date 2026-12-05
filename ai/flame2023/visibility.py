"""Portable NumPy orthographic z-buffer; larger camera Z is nearer.

A reference CPU implementation, not a claimed GPU rasterizer or external-occluder detector.
"""

import numpy as np


def rasterize(projected, faces, height, width):
    projected = np.asarray(projected, dtype=float)
    if projected.ndim != 2 or projected.shape[1] != 3 or not np.isfinite(projected).all():
        raise ValueError("finite image XY/camera Z required")
    depth = np.full((height, width), -np.inf)
    triangle = np.full((height, width), -1, dtype=np.int32)
    bary = np.zeros((height, width, 3), dtype=np.float32)
    for i, face in enumerate(faces):
        t = projected[face]
        low = np.maximum(np.ceil(t[:, :2].min(0)).astype(int), [0, 0])
        high = np.minimum(np.floor(t[:, :2].max(0)).astype(int), [width - 1, height - 1])
        if (low > high).any():
            continue
        x0, y0 = low
        x1, y1 = high
        x, y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        a, b, c = t[:, :2]
        denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(denom) < 1e-12:
            continue
        u = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / denom
        v = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / denom
        weights = np.stack((u, v, 1 - u - v), -1)
        z = weights @ t[:, 2]
        d = depth[y0 : y1 + 1, x0 : x1 + 1]
        inside = (weights.min(-1) >= -1e-7) & (z > d)
        d[inside] = z[inside]
        triangle[y0 : y1 + 1, x0 : x1 + 1][inside] = i
        bary[y0 : y1 + 1, x0 : x1 + 1][inside] = weights[inside]
    return depth, triangle, bary


def normals(vertices, faces):
    t = vertices[faces]
    face = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    out = np.zeros_like(vertices)
    for j in range(3):
        np.add.at(out, faces[:, j], face)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def render_mesh(vertices, faces, size=512, yaw=0, pitch=0):
    from .cameras import yaw_matrix

    a = np.deg2rad(pitch)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    rotation = yaw_matrix(float(yaw)).numpy() @ rx
    center = (vertices.max(0) + vertices.min(0)) / 2
    view = (vertices - center) @ rotation.T
    scale = size * 0.85 / np.ptp(vertices, axis=0).max()
    projected = np.column_stack((view[:, 0] * scale + size / 2, -view[:, 1] * scale + size / 2, view[:, 2]))
    depth, ids, bary = rasterize(projected, faces, size, size)
    n = normals(view, faces)
    image = np.full((size, size, 3), [25, 29, 36], np.uint8)
    keep = ids >= 0
    normal = (n[faces[ids[keep]]] * bary[keep, :, None]).sum(1)
    light = np.array([-0.4, 0.4, 1.0])
    light /= np.linalg.norm(light)
    intensity = 0.3 + 0.7 * np.maximum(normal @ light, 0)
    image[keep] = np.clip(intensity[:, None] * [205, 193, 180], 0, 255)
    return image, ids, bary, projected
