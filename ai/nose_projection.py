"""Nose projection calibration for the FLAME pipeline (side views).

Measured on 24 London subjects against their real profile photos (never used for fitting):
the tracked FLAME nose sticks out too far on average (projection ratio 0.192 vs 0.139) and its
per-person projection barely follows the photos (correlation 0.11; the two profile photos of one
person agree to sd 0.039). Moving each nose halfway towards the photo average cut the mean error
from 0.061 to 0.033 (leave-one-subject-out target, 18/24 clearly better, 1 worse).

Projection ratio P (scale-free, same definition on photos and model): perpendicular distance of
the nose tip from the nasion-subnasale line, divided by the nasion-subnasale length, on the true
90-degree profile line (most frontal surface point per height).
The correction moves the tip region along the face axis with the existing ``tip_projection_mm``
deformation (geometry/deform.py), so it is smooth and mesh-safe, and it is baked into the
baseline mesh before export.
"""
from __future__ import annotations

import os

import numpy as np

TARGET_P = float(os.environ.get("RHINO_NOSE_TARGET_P", "0.139"))  # photo average, 24 London subjects
ALPHA = float(os.environ.get("RHINO_NOSE_PROJ_ALPHA", "0"))       # 0 = off (default), 1 = all noses to the average
MAX_MM = 4.0


def _dense(V: np.ndarray, faces: np.ndarray, level: int = 3) -> np.ndarray:
    bc = np.array([(i, j, level - i - j) for i in range(level + 1) for j in range(level + 1 - i)], float) / level
    return np.einsum("kb,tbd->tkd", bc, V[faces]).reshape(-1, 3)


def extremes(y: np.ndarray, f: np.ndarray, y_n: float, y_sn: float) -> np.ndarray:
    """(nasion, tip, subnasale) as (y, f) from a profile line; y grows downwards, f = forward.
    ``y_n``/``y_sn`` only seed the search: tip = most forward point of the lower nose;
    subnasale = deepest point between the tip and the upper lip's most forward point;
    nasion = deepest point between the brow's most forward point and the tip."""
    ln = y_sn - y_n

    def pick(a, b, fn):
        m = (y >= a) & (y <= b) & np.isfinite(f)
        return np.flatnonzero(m)[fn(f[m])]

    it = pick(y_n + 0.3 * ln, y_sn + 0.1 * ln, np.argmax)
    ls = pick(y[it] + 0.15 * ln, y_sn + 0.5 * ln, np.argmax)   # upper lip
    i_s = pick(y[it], y[ls], np.argmin)
    br = pick(y_n - 0.6 * ln, y_n + 0.1 * ln, np.argmax)        # brow / glabella
    i_n = pick(y[br], y[it] - 0.3 * ln, np.argmin)
    return np.array([[y[i_n], f[i_n]], [y[it], f[it]], [y[i_s], f[i_s]]])


def ratio(pts: np.ndarray) -> float:
    n, t, s = pts
    d = s - n
    return float(abs(d[0] * (t[1] - n[1]) - d[1] * (t[0] - n[0])) / np.dot(d, d))


def projection_ratio(V: np.ndarray, topo, nbins: int = 400) -> float:
    """P of a FLAME-frame mesh (y up, z forward) seen at exactly 90 degrees."""
    pts = _dense(V, topo.faces)
    y_n, y_sn = -V[topo.landmarks["nasion"], 1], -V[topo.landmarks["subnasale"], 1]
    ln = y_sn - y_n
    lo, hi = y_n - 0.8 * ln, y_sn + 0.8 * ln
    y, f = -pts[:, 1], pts[:, 2]
    bins = np.linspace(lo, hi, nbins + 1)
    idx = np.digitize(y, bins) - 1
    sel = (idx >= 0) & (idx < nbins)
    fy = np.full(nbins, -np.inf)
    np.maximum.at(fy, idx[sel], f[sel])
    yc = (bins[:-1] + bins[1:]) / 2
    ok = np.isfinite(fy)
    return ratio(extremes(yc[ok], fy[ok], y_n, y_sn))


def calibrate(pos: np.ndarray, topo, region_masks, alpha: float = ALPHA, target: float = TARGET_P):
    """Move the nose tip of export-space ``pos`` (mm-sized units, FLAME axes) so its projection ratio
    goes ``alpha`` of the way to ``target``. Returns (new positions, info dict)."""
    from geometry.deform import apply_nose_modifications

    p0 = projection_ratio(pos, topo)
    goal = p0 + alpha * (target - p0)
    info = {"ratio_before": round(p0, 4), "ratio_goal": round(goal, 4), "tip_projection_mm": 0.0}
    if alpha <= 0 or abs(goal - p0) < 1e-3:
        info["ratio_after"] = info["ratio_before"]
        return pos, info
    zero = dict(dorsal_hump_mm=0.0, tip_projection_mm=0.0, tip_rotation_deg=0.0, tip_width_mm=0.0,
                alar_width_mm=0.0, bridge_width_mm=0.0)

    def run(mm):
        return apply_nose_modifications(pos, topo.faces, region_masks, {**zero, "tip_projection_mm": mm}, 1.0)

    # P grows with tip projection: plain bisection on the mm value; an unsafe step counts as "too far".
    lo, hi = (-MAX_MM, 0.0) if goal < p0 else (0.0, MAX_MM)
    best, best_err = pos, abs(p0 - goal)
    for _ in range(14):
        mid = (lo + hi) / 2
        try:
            V = run(mid)
        except Exception:
            lo, hi = (mid, hi) if mid < 0 else (lo, mid)
            continue
        p = projection_ratio(V, topo)
        if abs(p - goal) < best_err:
            best, best_err, info["tip_projection_mm"] = V, abs(p - goal), round(mid, 3)
        lo, hi = (mid, hi) if p < goal else (lo, mid)
    info["ratio_after"] = round(projection_ratio(best, topo), 4)
    return best, info
