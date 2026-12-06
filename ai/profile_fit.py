"""EXPERIMENTAL profile-silhouette term for the joint shape fit.

A full profile photo shows the facial midline (glabella, dorsum, nose tip,
columella, lips, chin) as the leading edge of the person against the background:
exactly what a front photo cannot see. MediaPipe usually finds no face in a
true profile, so the view is placed by silhouette alignment instead of landmarks:

1. ``image_profile``: per image row, the most frontal pixel of the person mask
   (Selfie Multiclass background probability < 0.5).
2. ``align``: grid search over head pitch / yaw offset (around 90 degrees) and
   scale, vertical offset (vectorised), horizontal offset in closed form, so the
   model's own profile line (most frontal vertex per height) lies on the photo's.
3. ``ProfileLoss``: during the joint fit, the most frontal model vertex at each
   photo row is pulled horizontally onto the photo's edge (correspondences
   refreshed periodically, robust Charbonnier loss in face-height units).

All coordinates use FaceVerse's canonical frame (y down, face towards -z).
The same ``align`` doubles as the held-out evaluation metric in
``scripts/eval_geometry_fit.py`` (on a profile that was NOT used for fitting).
"""
from __future__ import annotations

import warnings

import numpy as np

GLABELLA, CHIN, NASION, SUBNASALE = 9, 152, 168, 2
N_HEAD = 13916


def image_profile(probs: np.ndarray, nose_left: bool) -> np.ndarray:
    """Forward coordinate of the person's leading edge per row (bigger = more frontal), NaN if empty."""
    import cv2

    person = probs[..., 0] < 0.5
    person = cv2.morphologyEx(person.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    g = np.full(person.shape[0], np.nan)
    for y in np.where(person.any(1))[0]:
        xs = np.where(person[y])[0]
        g[y] = -xs.min() if nose_left else xs.max()
    return g


def rot(pitch: float, yaw: float) -> np.ndarray:
    a, b = np.deg2rad(pitch), np.deg2rad(yaw)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return rx @ ry


def dense_points(vs: np.ndarray, tri: np.ndarray | None, level: int = 3) -> np.ndarray:
    """Head vertices plus points inside each head triangle (barycentric grid), so the
    silhouette is not limited to vertex spacing (vertex-only maxima sit inside the true outline)."""
    if tri is None:
        return vs[:N_HEAD]
    t = tri[(tri < N_HEAD).all(1)]
    bc = np.array([(i, j, level - i - j) for i in range(level + 1) for j in range(level + 1 - i)], float) / level
    return np.einsum("kb,tbd->tkd", bc, vs[t]).reshape(-1, 3)


def model_profile(vs: np.ndarray, R: np.ndarray, kp: np.ndarray, nbins: int = 120,
                  pts: np.ndarray | None = None):
    """Model profile line between glabella and chin: (y centres, frontal f, nose-band mask, height).
    ``pts`` (default: head vertices) are the surface samples whose per-height maximum is taken."""
    p = (vs[:N_HEAD] if pts is None else pts) @ R.T
    y, f = p[:, 1], -p[:, 2]
    lm = vs[kp[[GLABELLA, CHIN, NASION, SUBNASALE]]] @ R.T
    bins = np.linspace(lm[0, 1], lm[1, 1], nbins + 1)
    idx = np.digitize(y, bins) - 1
    sel = (idx >= 0) & (idx < nbins)
    fy = np.full(nbins, -np.inf)
    np.maximum.at(fy, idx[sel], f[sel])
    yc = (bins[:-1] + bins[1:]) / 2
    ok = np.isfinite(fy)
    nose_band = (yc >= lm[2, 1]) & (yc <= lm[3, 1])
    return yc[ok], fy[ok], nose_band[ok], lm[1, 1] - lm[0, 1]


def _score(yc, fy, g, s, tys, score_mask=None):
    ys = np.round(s * yc[None] + tys[:, None]).astype(int)
    ok = (ys >= 0) & (ys < len(g))
    gv = np.where(ok, g[np.clip(ys, 0, len(g) - 1)], np.nan)
    d = gv - s * fy[None]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        scored = d if score_mask is None else d[:, score_mask]
        tx = np.nanmedian(scored, 1)
        res = d - tx[:, None]
        scored_res = res if score_mask is None else res[:, score_mask]
        cover = np.isfinite(scored_res).mean(1)
        mse = np.nanmean(scored_res ** 2, 1)
    mse[~(cover >= 0.8)] = np.inf
    return mse, tx, res


def align(vs: np.ndarray, g: np.ndarray, s0: float, kp: np.ndarray, tri: np.ndarray | None = None,
          *, yaw_limit: float = 8.0, exclude_nose: bool = False) -> dict | None:
    """Best pitch / yaw offset / scale / offsets of the model profile onto photo profile ``g``.

    Returns RMS row-wise gaps in % of the glabella-chin height (``all`` and ``nose``
    band nasion..subnasale) plus the transform, or None if the photo has no usable edge.
    Yaw is bounded in BOTH search stages (default +/-8 degrees). ``exclude_nose``
    registers on the rest of the face so a nose error cannot drive the placement.
    """
    if not np.isfinite(yaw_limit) or not 0 <= yaw_limit <= 28:
        raise ValueError("yaw_limit must be between 0 and 28 degrees")
    rows = np.where(np.isfinite(g))[0]
    if len(rows) < 50:
        return None
    pts = dense_points(vs, tri)
    best = None
    for pitch in np.arange(-20, 20.1, 5):
        for yaw in np.unique(np.r_[np.arange(-yaw_limit, yaw_limit, 4), 0, yaw_limit]):
            yc, fy, nb, _ = model_profile(vs, rot(pitch, yaw), kp, pts=pts)
            for s in s0 * np.linspace(0.75, 1.3, 9):
                # the model's top (glabella) row must land on a row of the photo's edge
                tys_c = np.arange(rows.min() - s * yc[0], rows.max() - s * yc[0], 3, dtype=float)
                mse, _, _ = _score(yc, fy, g, s, tys_c, ~nb if exclude_nose else None)
                i = int(np.argmin(mse))
                if np.isfinite(mse[i]) and (best is None or mse[i] < best[0]):
                    best = (mse[i], pitch, yaw, s, tys_c[i])
    if best is None:
        return None
    _, pitch, yaw, s, ty = best
    fine = None
    for dp in (-2.5, 0, 2.5):
        for dyw in (-2, 0, 2):
            if abs(yaw + dyw) > yaw_limit:
                continue
            yc, fy, nb, h = model_profile(vs, rot(pitch + dp, yaw + dyw), kp, pts=pts)
            for ss in s * np.linspace(0.95, 1.05, 11):
                tys = ty + np.arange(-4, 4.1, 1.0)
                mse, tx, res = _score(yc, fy, g, ss, tys, ~nb if exclude_nose else None)
                i = int(np.argmin(mse))
                if np.isfinite(mse[i]) and (fine is None or mse[i] < fine[0]):
                    fine = (mse[i], pitch + dp, yaw + dyw, ss, tys[i], tx[i], res[i], (yc, fy, nb), h)
    _, pitch, yaw, s, ty, tx, res, curve, h = fine
    hpx = s * h
    okf = np.isfinite(res)
    nm = okf & curve[2]
    return {"all": float(np.sqrt(np.mean(res[okf] ** 2)) / hpx * 100),
            "nose": float(np.sqrt(np.mean(res[nm] ** 2)) / hpx * 100) if nm.any() else float("nan"),
            "pitch": float(pitch), "yaw_off": float(yaw), "s": float(s), "tx": float(tx), "ty": float(ty),
            "hpx": float(hpx), "sample_y": curve[0].tolist(), "nose_mask": curve[2].tolist(), "yaw_at_limit": bool(abs(yaw) >= yaw_limit), "curve": curve}


class ProfileLoss:
    """Callable for ``MultiViewShapeFitter.fit(extra_loss=...)`` (canonical shape -> scalar)."""

    def __init__(self, g: np.ndarray, al: dict, kp: np.ndarray, weight: float = 1.0,
                 refresh_every: int = 25, charbonnier: float = 0.005):
        self.g = g
        self.al = al
        self.kp = np.asarray(kp)
        self.weight = weight
        self.refresh_every = refresh_every
        self.eps = charbonnier
        self.Rn = rot(al["pitch"], al["yaw_off"])
        self.R = None
        self.pairs = None

    def _uv(self, vs):
        import torch

        if self.R is None:
            self.R = torch.tensor(self.Rn, dtype=vs.dtype, device=vs.device)
        p = vs[0, :N_HEAD] @ self.R.T
        return self.al["s"] * (-p[:, 2]) + self.al["tx"], self.al["s"] * p[:, 1] + self.al["ty"]

    def _refresh(self, vs):
        import torch

        u, v = (t.detach().cpu().numpy() for t in self._uv(vs))
        vk = vs[0, self.kp[[GLABELLA, CHIN]]].detach().cpu().numpy() @ self.Rn.T
        r0, r1 = self.al["s"] * vk[:, 1] + self.al["ty"]
        rows = np.round(v).astype(int)
        inband = (rows >= int(np.ceil(r0))) & (rows <= int(r1)) & (rows >= 0) & (rows < len(self.g))
        idx = np.where(inband)[0]
        order = idx[np.argsort(u[idx], kind="stable")]  # ascending u: last per row = most frontal
        rev = order[::-1]
        _, first = np.unique(rows[rev], return_index=True)
        verts = rev[first]
        rr = rows[verts]
        ok = np.isfinite(self.g[rr])
        self.pairs = (torch.as_tensor(verts[ok], device=vs.device),
                      torch.as_tensor(self.g[rr[ok]], dtype=vs.dtype, device=vs.device))

    def __call__(self, vs, it):
        import torch

        if self.pairs is None or it % self.refresh_every == 0:
            self._refresh(vs)
        verts, tgt = self.pairs
        u, _ = self._uv(vs)
        r = (u[verts] - tgt) / self.al["hpx"]
        rho = torch.sqrt(r ** 2 + self.eps ** 2) - self.eps
        return self.weight * rho.mean()
