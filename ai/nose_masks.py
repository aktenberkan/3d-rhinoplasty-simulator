"""Nose tool masks in the format of docs/ai-backend-handoff.md.

Five smooth (N,) weights in [0,1] over the exported vertex buffer, an explicit
subnasale pivot, a centerline and ``width_pairs`` taken from FaceVerse's own
topological mirror map ``symm`` (an exact involution; 192 head vertices map to
themselves = centerline). No nearest-neighbour or guessed correspondence.

Support is gated by FaceVerse's ``parsing['nose']`` region (smoothly dilated)
and shaped by distances to the six anatomical landmarks on the fitted mesh:
  tip          around pronasale; zero on alar support and at the subnasale pivot
  alar_left/right  around alare (+X / -X only)
  bridge       along the upper dorsum (radix side), disjoint from tip
  dorsal_hump  along nasion->pronasale, bump in the middle, tapers to both ends
Weights are symmetrised over mirror pairs, so paired values are bit-identical.

Centerline: the backend requires every active vertex not covered by a pair to
lie exactly at ``centerline_x``. Fitted FaceVerse centerline vertices spread by
< ~1 unit, so active centerline vertices are snapped to one x (float32-exact)
in the baseline BEFORE export; ``snap_centerline`` reports the max shift.
"""
from __future__ import annotations

import numpy as np

MP_NOSE = {"nasion": 168, "pronasale": 1, "subnasale": 2, "alare_left": 358, "alare_right": 129, "columella": 94}
MASK_NAMES = ("dorsal_hump", "tip", "alar_left", "alar_right", "bridge")


def smooth_falloff(distance, r_inner, r_outer):
    # same definition as geometry.nose_regions.smooth_falloff (Team Lead helper)
    from geometry.nose_regions import smooth_falloff as sf

    return sf(distance, r_inner, r_outer)


def landmark_vertices(fvd: dict) -> dict:
    kp = np.asarray(fvd["keypoints_mediapipe"]).reshape(-1)
    return {k: int(kp[i]) for k, i in MP_NOSE.items()}


def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1), t


def nose_gate(fvd: dict, head_pos: np.ndarray) -> np.ndarray:
    """Smooth 0..1 gate: 1 on FaceVerse's nose region, fading just outside it."""
    from scipy.spatial import cKDTree

    n = int(fvd["ver_inds"][0])
    nose = fvd["parsing"]["nose"][:n].astype(bool)
    lm = landmark_vertices(fvd)
    a = abs(head_pos[lm["alare_left"], 0] - head_pos[lm["alare_right"], 0]) / 2
    d, _ = cKDTree(head_pos[:n][nose]).query(head_pos[:n])
    return smooth_falloff(d, 0.0, 0.25 * a)


def snap_centerline(fvd: dict, head_pos: np.ndarray, gate: np.ndarray):
    """Move gated centerline vertices to one x. Returns (pos, centerline_x, max_shift)."""
    n = int(fvd["ver_inds"][0])
    s = np.asarray(fvd["symm"][:n])
    centre = np.flatnonzero((s == np.arange(n)) & (gate > 0))
    cx = float(np.float32(np.median(head_pos[centre, 0])))
    out = head_pos.copy()
    shift = float(np.abs(out[centre, 0] - cx).max()) if len(centre) else 0.0
    out[centre, 0] = cx
    return out, cx, shift, centre


def build_masks(fvd: dict, pos: np.ndarray, n_total: int, gate: np.ndarray, centerline_x: float):
    """Return (weights dict of (n_total,) float64, width_pairs (K,2) int64, notes list)."""
    n = int(fvd["ver_inds"][0])
    p = pos[:n]
    s = np.asarray(fvd["symm"][:n])
    lm = landmark_vertices(fvd)
    P = {k: p[v] for k, v in lm.items()}
    a = abs(P["alare_left"][0] - P["alare_right"][0]) / 2  # alar half width
    x = p[:, 0] - centerline_x
    notes = []

    d_tip = np.linalg.norm(p - P["pronasale"], axis=1)
    tip = smooth_falloff(d_tip, 0.2 * a, 0.55 * a) * gate

    alar_l = smooth_falloff(np.linalg.norm(p - P["alare_left"], axis=1), 0.12 * a, 0.45 * a) * gate
    alar_r = smooth_falloff(np.linalg.norm(p - P["alare_right"], axis=1), 0.12 * a, 0.45 * a) * gate

    radix_end = P["nasion"] + 0.4 * (P["pronasale"] - P["nasion"])
    d_br, _ = _seg_dist(p, P["nasion"], radix_end)
    bridge = smooth_falloff(d_br, 0.25 * a, 0.6 * a) * gate

    d_do, t = _seg_dist(p, P["nasion"], P["pronasale"])
    dorsal = smooth_falloff(d_do, 0.15 * a, 0.5 * a) * np.sin(np.pi * t) ** 2 * gate

    # symmetrise over the mirror map (bit-identical pair values)
    tip = (tip + tip[s]) / 2
    bridge = (bridge + bridge[s]) / 2
    dorsal = (dorsal + dorsal[s]) / 2
    left_of = (fvd["meanshape"][:n, 0] > 0)  # template side, topological
    al = np.where(left_of, (alar_l + alar_r[s]) / 2, 0.0)  # left-side value, indexed by left vertex
    alar_left = al
    alar_right = np.zeros(n)
    alar_right[s[left_of]] = al[left_of]

    # anchors / disjointness required by RegionMasks, applied symmetrically
    clash = (tip > 0) & ((alar_left + alar_right) > 0)
    clash |= clash[s]
    tip[clash] = 0.0
    bclash = (tip > 0) & (bridge > 0)
    bclash |= bclash[s]
    bridge[bclash] = 0.0
    tip[lm["subnasale"]] = 0.0
    tip[s[lm["subnasale"]]] = 0.0
    if clash.any() or bclash.any():
        notes.append(f"overlap zeroed: tip/alar {int(clash.sum())} verts, bridge/tip {int(bclash.sum())} verts")

    # pairs over every active lateral vertex, +X first
    width_active = (tip > 0) | (bridge > 0) | (alar_left > 0) | (alar_right > 0)
    lat = width_active & (s != np.arange(n))
    left_idx = np.flatnonzero(lat & left_of)
    right_idx = s[left_idx]
    bad = (x[left_idx] <= 0) | (x[right_idx] >= 0)
    if bad.any():
        # fitted geometry crosses the centerline for these pairs: drop their width influence
        for arr in (tip, bridge, alar_left, alar_right):
            arr[left_idx[bad]] = 0.0
            arr[right_idx[bad]] = 0.0
        notes.append(f"{int(bad.sum())} mirror pairs crossed the centerline; width influence zeroed there")
        left_idx, right_idx = left_idx[~bad], right_idx[~bad]
    # any alar weight on the wrong side of the centerline is invalid
    alar_left[x <= 0] = 0.0
    alar_right[x >= 0] = 0.0

    def full(w):
        out = np.zeros(n_total)
        out[:n] = np.clip(w, 0.0, 1.0)
        return out

    weights = {"dorsal_hump": full(dorsal), "tip": full(tip), "alar_left": full(alar_left),
               "alar_right": full(alar_right), "bridge": full(bridge)}
    pairs = np.stack([left_idx, right_idx], 1).astype(np.int64)
    return weights, pairs, notes
