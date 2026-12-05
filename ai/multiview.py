"""EXPERIMENTAL multi-view identity fusion (feature flag, default off).

FaceVerse V4 is a linear model: canonical shape = mean + idBase @ id + exBase @ exp.
Its ResNet regresses a full 621-D vector per photo independently, so three photos
give three estimates of the SAME person's ``id`` coefficients (each mixed up with
that photo's own expression, pose and lighting). Fusing them in coefficient space
keeps the identity/expression split intact; averaging ``vs_canonical`` would
not (it mixes three expressions and three eye poses).

Modes (``RHINO_MULTIVIEW_FUSION``):
  off          front-view fit only (production default)
  id_weighted  id = sum(w_v id_v), w_v ~ 1 / NME_v^2, where NME_v is how well view v's own
               coefficients reproject onto its MediaPipe landmarks
  id_median    coordinate-wise median of the per-view id vectors
  id_joint     one shared id optimised against all views' 2D landmarks, with per-view
               expression/pose/translation, started from id_weighted and pulled
               towards it (prior), so it cannot drift far from the network outputs

The front view's expression, eyes and pose are always kept for the baseline mesh.
Coefficient layout comes from ``ai.view_validation.coeff_layout`` (upstream
``split_coeffs``); nothing here guesses indices.
"""
from __future__ import annotations

import os

import numpy as np

from ai.view_validation import coeff_layout

MODES = ("off", "id_weighted", "id_median", "id_joint")
N_MP = 478
IOD = (33, 263)  # MediaPipe outer eye corners, normaliser for NME


def fusion_mode() -> str:
    mode = os.environ.get("RHINO_MULTIVIEW_FUSION", "off")
    if mode not in MODES:
        raise ValueError(f"RHINO_MULTIVIEW_FUSION must be one of {MODES}, got {mode!r}")
    return mode


class LandmarkFitter:
    """2D landmark reprojection of FaceVerse coefficients in each view's crop frame."""

    def __init__(self, runner):
        import torch

        self.torch = torch
        self.fvr = runner.fvr
        self.dev = runner.device
        self.L = coeff_layout(runner.fvd)
        self.kp = torch.as_tensor(np.asarray(runner.fvd["keypoints_mediapipe"]).reshape(-1)[:N_MP].astype(np.int64),
                                  device=self.dev)

    def _target(self, fit):
        b = np.asarray(fit.bbox, np.float64)
        s = self.fvr.imgsize / (b[2] - b[0])
        tgt = (fit.lms2d[:N_MP] - b[:2]) * s
        return self.torch.tensor(tgt, dtype=self.torch.float32, device=self.dev)

    def _project(self, idc, exp, ang, trans, eyes):
        # full get_vs + keypoints_mediapipe vertex ids, exactly the vertices the pipeline
        # exports (upstream's reduced get_vs_lms basis does not reproject identically)
        fvr = self.fvr
        lms = fvr.get_vs(idc, exp, eyes)[:, self.kp]
        rot = fvr.compute_rotation_matrix(ang)
        return fvr.project_vs(fvr.rigid_transform(lms, rot, trans))[:, :, :2]

    def _parts(self, coeffs):
        t = self.torch.tensor(np.asarray(coeffs)[None], dtype=self.torch.float32, device=self.dev)
        L = self.L
        return {k: t[:, L[k]].clone() for k in ("id", "exp", "angles", "trans", "eyes")}

    def nme(self, fit, id_vec=None, refit_steps: int = 0) -> float:
        """Mean landmark error / inter-ocular distance for ``fit`` with identity ``id_vec``
        (default: the view's own). ``refit_steps`` > 0 re-optimises that view's
        expression/pose/translation with the identity frozen (fair comparison: the
        network's pose was regressed together with its own identity)."""
        torch = self.torch
        p = self._parts(fit.coeffs)
        if id_vec is not None:
            p["id"] = torch.tensor(np.asarray(id_vec)[None], dtype=torch.float32, device=self.dev)
        tgt = self._target(fit)
        if refit_steps:
            p = self._optimise([p], [tgt], shared_id=None, steps=refit_steps)[0]
        with torch.no_grad():
            err = (self._project(p["id"], p["exp"], p["angles"], p["trans"], p["eyes"])[0] - tgt).norm(dim=1)
            iod = (tgt[IOD[0]] - tgt[IOD[1]]).norm()
        return float(err.mean() / iod)

    def _optimise(self, parts, targets, shared_id, steps, id_prior_w=1e-2, exp_prior_w=1e-3):
        torch = self.torch
        with torch.enable_grad():
            free = []
            for p in parts:
                for k in ("exp", "angles", "trans"):
                    p[k] = p[k].detach().requires_grad_(True)
                    free.append(p[k])
            id0 = None
            if shared_id is not None:
                id0 = shared_id.detach().clone()
                shared_id = shared_id.detach().clone().requires_grad_(True)
                free.append(shared_id)
            exp0 = [p["exp"].detach().clone() for p in parts]
            opt = torch.optim.Adam(free, lr=5e-3)
            for _ in range(steps):
                opt.zero_grad()
                loss = 0.0
                for p, tgt, e0 in zip(parts, targets, exp0):
                    idc = shared_id if shared_id is not None else p["id"]
                    proj = self._project(idc, p["exp"], p["angles"], p["trans"], p["eyes"])[0]
                    loss = loss + ((proj - tgt) ** 2).sum(1).mean() + exp_prior_w * ((p["exp"] - e0) ** 2).sum()
                if shared_id is not None:
                    loss = loss + id_prior_w * ((shared_id - id0) ** 2).sum()
                loss.backward()
                opt.step()
        out = []
        for p in parts:
            q = {k: v.detach() for k, v in p.items()}
            if shared_id is not None:
                q["id"] = shared_id.detach()
            out.append(q)
        return out

    def joint_id(self, fits, init_id, steps: int = 300) -> np.ndarray:
        torch = self.torch
        parts = [self._parts(f.coeffs) for f in fits]
        targets = [self._target(f) for f in fits]
        init = torch.tensor(np.asarray(init_id)[None], dtype=torch.float32, device=self.dev)
        res = self._optimise(parts, targets, shared_id=init, steps=steps)
        return res[0]["id"][0].cpu().numpy()


def fuse_identity(fits, fitter: LandmarkFitter, mode: str) -> tuple:
    """Return (id vector, info dict) for ``mode``; ``off`` returns the front view's id."""
    L = fitter.L
    ids = np.stack([f.coeffs[L["id"]] for f in fits])
    if mode == "off":
        return ids[0], {"mode": "off"}
    own = np.array([fitter.nme(f) for f in fits])
    w = 1.0 / np.maximum(own, 1e-6) ** 2
    w = w / w.sum()
    info = {"mode": mode, "views": [f.name for f in fits], "own_nme": own.round(4).tolist(),
            "weights": w.round(4).tolist()}
    if mode == "id_median":
        return np.median(ids, 0), info
    fused = (w[:, None] * ids).sum(0)
    if mode == "id_weighted":
        return fused, info
    if mode == "id_joint":
        return fitter.joint_id(fits, fused), info
    raise ValueError(mode)


def coeffs_with_id(coeffs: np.ndarray, id_vec: np.ndarray, layout: dict) -> np.ndarray:
    c = np.array(coeffs, copy=True)
    c[layout["id"]] = id_vec
    return c
