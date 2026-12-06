"""Conservative FLAME nose-depth refinement from a supplied profile silhouette.

The opposite profile must remain held out when evaluating this optional correction.
Coordinates are FLAME metres (Y up, Z forward). No population-average nose is used.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear

from ai.profile_fit import CHIN, GLABELLA, NASION, SUBNASALE, align, dense_points, model_profile, rot


def landmark_indices(topo):
    kp = np.zeros(478, np.int64)
    kp[[GLABELLA, CHIN, NASION, SUBNASALE]] = [3540, 3414, topo.landmarks['nasion'], topo.landmarks['subnasale']]
    return kp


def _basis(t):
    return np.exp(-0.5 * ((np.asarray(t)[..., None] - np.linspace(0, 1, 5)) / 0.22) ** 2)


def score_fixed(vertices, topo, edge, placement):
    """Score without re-registering the edited model; baseline face-height denominator."""
    vs = vertices * [1, -1, -1]
    yc, fy, nose, _ = model_profile(vs, rot(placement['pitch'], placement['yaw_off']),
                                  landmark_indices(topo), pts=dense_points(vs, topo.faces))
    sample_y = np.asarray(placement['sample_y'])
    fy = np.interp(sample_y, yc, fy, left=np.nan, right=np.nan)
    nose = np.asarray(placement['nose_mask'], dtype=bool)
    ys = np.rint(placement['s'] * sample_y + placement['ty']).astype(int)
    valid = (ys >= 0) & (ys < len(edge))
    target = edge[np.clip(ys, 0, len(edge) - 1)]
    valid &= np.isfinite(target) & np.isfinite(fy)
    residual = (placement['s'] * fy + placement['tx'] - target) / placement['hpx'] * 100
    def rms(mask):
        return float(np.sqrt(np.mean(residual[mask] ** 2))) if mask.any() else None
    return {'all': rms(valid), 'nose': rms(valid & nose), 'coverage': float(valid.mean())}


def refine_profile(vertices, topo, edge, s0, *, strength=0.5):
    """Return (vertices, report). Bounded smooth depth field; unchanged on poor evidence.

    Registration is frozen on the baseline before changing the nose. Five overlapping radial basis functions describe
    the depth residual, with a ridge prior and a 3 mm bound. The correction is tapered
    laterally and outside the nose mask; triangle quality is checked before accepting.
    """
    from ai.flame_assets import fvd_like
    from ai.nose_masks import nose_gate
    from geometry.deform import _WidthPath
    from geometry.nose_regions import smooth_falloff

    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('strength must be in [0, 1]')
    base = np.asarray(vertices)
    info = {'status': 'skipped', 'reason': 'no_usable_profile', 'strength': strength}
    if strength == 0:
        return base.copy(), {**info, 'reason': 'disabled'}
    kp = landmark_indices(topo)
    vs = base * [1, -1, -1]
    al = align(vs, edge, s0, kp, topo.faces, exclude_nose=False)
    if al is None:
        return base.copy(), info
    info['placement'] = {k: v for k, v in al.items() if k != 'curve'}
    yc, fy, nb = al['curve']
    yy = np.rint(al['s'] * yc + al['ty']).astype(int)
    target = edge[np.clip(yy, 0, len(edge) - 1)]
    valid = nb & (yy >= 0) & (yy < len(edge)) & np.isfinite(target)
    if valid.sum() < 12 or valid.sum() < nb.sum() * 0.9:
        return base.copy(), {**info, 'reason': 'nose_edge_incomplete'}
    R = rot(al['pitch'], al['yaw_off'])
    lm = vs[kp[[NASION, SUBNASALE]]] @ R.T
    t = (yc - lm[0, 1]) / (lm[1, 1] - lm[0, 1])
    residual = (target - al['tx']) / al['s'] - fy
    # In FLAME, positive Z projects forward; pitch/yaw attenuate the displacement.
    sensitivity = R[2, 2]
    B = _basis(t[valid]) * sensitivity
    # Metres internally. Ridge prior: do not chase high-frequency segmentation errors.
    A = np.vstack([B, np.eye(5) * 1.0])
    b = np.r_[residual[valid], np.zeros(5)]
    coefficients = lsq_linear(A, b, bounds=(-0.003, 0.003)).x
    yn, ys = base[kp[NASION], 1], base[kp[SUBNASALE], 1]
    tv = (yn - base[:, 1]) / (yn - ys)
    gate = nose_gate(fvd_like(topo), base)
    cx = base[topo.landmarks['pronasale'], 0]
    half_width = abs(base[topo.landmarks['alare_left'], 0] - base[topo.landmarks['alare_right'], 0]) / 2
    lateral = smooth_falloff(abs(base[:, 0] - cx), half_width * 0.2, half_width * 0.9)
    weights = gate * lateral
    field = (_basis(tv) @ coefficients) * weights
    field = (field + field[topo.mirror]) / 2
    field *= min(1.0, 0.003 / max(abs(field).max(), 1e-12)) * strength
    before = score_fixed(base, topo, edge, al)
    for backoff in (1.0, 0.5, 0.25):
        candidate = base.copy()
        candidate[:, 2] += field * backoff
        try:
            safe = _WidthPath(base, candidate, topo.faces, np.zeros(len(base))).safe(0)
        except ValueError:
            safe = False
        if not safe:
            continue
        after = score_fixed(candidate, topo, edge, al)
        if after['nose'] is not None and after['nose'] < before['nose']:
            return candidate, {**info, 'status': 'applied', 'reason': None, 'before': before, 'after': after,
                               'max_displacement_mm': float(abs(field).max() * backoff * 1000),
                               'coefficients_mm': (coefficients * 1000).tolist(), 'backoff': backoff}
    return base.copy(), {**info, 'reason': 'no_safe_improvement', 'before': before}
