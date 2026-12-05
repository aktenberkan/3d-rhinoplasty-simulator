"""Visual QA renders (no GL needed): CPU rasterisation via upstream Sim3DR.

Colours come from the baked texture sampled at each vertex's UV, so the renders
show what the photo texture looks like on the mesh (at vertex resolution).
"""
from __future__ import annotations

import numpy as np

import ai.faceverse_adapter  # noqa: F401  (puts upstream Sim3DR on sys.path)


def vertex_colors_from_texture(tex: np.ndarray, uv: np.ndarray) -> np.ndarray:
    from ai.texture_projection import bilinear

    res = tex.shape[0]
    return bilinear(tex, uv * res - 0.5).astype(np.float32)


def _shade(pos: np.ndarray, tri: np.ndarray, colors: np.ndarray) -> np.ndarray:
    from Sim3DR import get_normal

    n = get_normal(np.ascontiguousarray(pos, np.float32), np.ascontiguousarray(tri, np.int32))
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    lam = np.abs(n[:, 2:3])  # headlight
    return np.clip(colors * (0.45 + 0.55 * lam), 0, 1)


def render_views(pos: np.ndarray, tri: np.ndarray, colors: np.ndarray, size: int = 512,
                 yaws=(0, 45, -45, 90, -90)) -> np.ndarray:
    """Orthographic turntable renders, RH_Y_UP_Z_FORWARD input; returns a strip."""
    from Sim3DR import rasterize

    c = pos.mean(0)
    scale = 0.9 * size / (np.ptp(pos[:, :2], 0).max())
    tiles = []
    for yaw in yaws:
        a = np.deg2rad(yaw)
        r = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        p = (pos - c) @ r.T
        img_xy = np.column_stack([p[:, 0] * scale + size / 2, -p[:, 1] * scale + size / 2, -p[:, 2]])
        col = _shade(p * [1, -1, -1], tri, colors)  # normals in image frame
        img, _ = rasterize(np.ascontiguousarray(img_xy, np.float32), np.ascontiguousarray(tri, np.int32),
                           np.ascontiguousarray(col, np.float32), height=size, width=size, channel=3)
        tiles.append(img)
    return np.concatenate(tiles, axis=1)
