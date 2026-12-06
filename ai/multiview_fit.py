"""EXPERIMENTAL joint multi-view shape fit (flag ``RHINO_GEOMETRY_FIT=multiview``, default off).

The production path takes FaceVerse's identity from the FRONT photo only. A front
photo barely constrains depth (how far the nose projects, the dorsum line), so the
nose falls back to an average shape. The 45-degree photos do see that depth: the
2D position of the nose tip in a 45-degree view moves with nose projection.

This module optimises ONE shared identity and ONE shared expression against the
MediaPipe landmarks of every validated view at once, with each view keeping its own
head pose and translation. Differences from the earlier ``id_joint`` experiment
(``ai/multiview.py``), which only nudged identity:

* expression is shared too (same person, same neutral face across the photo set),
  so a view's pose cannot be explained away by per-view expression;
* landmarks on surfaces turned away from a camera are down-weighted (their
  MediaPipe positions are guesses on the occluded side), using the model's own
  normals, refreshed during the fit;
* robust (Charbonnier) residuals normalised by each view's inter-ocular distance,
  so a large photo cannot dominate a small one;
* a statistical prior (FaceVerse bases are PCA-scaled) instead of a pull towards
  the network's average.

Vertex count, order and topology never change: only coefficients do, so masks,
landmark ids and the backend contract are unaffected.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from ai.view_validation import coeff_layout

MODES = ("off", "multiview")
N_MP = 478
IOD = (33, 263)
# MediaPipe nose landmarks (dorsum, tip, alae, columella, subnasale)
MP_NOSE_SET = (1, 2, 4, 5, 6, 19, 94, 97, 98, 115, 168, 195, 197, 326, 327, 344, 48, 278, 64, 294, 129, 358,
               219, 439, 79, 309, 166, 392, 75, 305, 60, 290, 20, 250, 238, 458, 241, 461, 242, 462, 141, 370)


def geometry_fit_mode() -> str:
    mode = os.environ.get("RHINO_GEOMETRY_FIT", "off")
    if mode not in MODES:
        raise ValueError(f"RHINO_GEOMETRY_FIT must be one of {MODES}, got {mode!r}")
    return mode


@dataclass
class FitConfig:
    steps: int = 600
    lr: float = 1e-2
    w_id: float = 2e-4          # sum(id^2) prior (bases are PCA-scaled)
    w_id_net: float = 0.0       # pull towards the networks' mean identity (likeness anchor)
    side_oval: bool = False     # use face-oval (jaw/cheek contour) landmarks in non-front views
    w_exp: float = 2e-3         # pull of shared expression towards the front network estimate
    w_nose: float = 3.0         # extra weight of nose landmarks
    charbonnier: float = 0.01   # in inter-ocular units
    visibility_every: int = 50
    min_cos: float = 0.15       # landmarks whose surface faces away more than this get weight 0


# MediaPipe face oval: on a turned head these sit on the silhouette (an occluding contour), not on
# fixed skin points, so matching them to fixed vertices widens the jaw and cheeks.
MP_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
           152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)


def _mp_weights() -> np.ndarray:
    """Upstream MediaPipe weights (eyes, brows, lips 5, oval 2) plus nose emphasis."""
    lips = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 185, 40, 39, 37, 0, 267, 269, 270, 409,
            78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 191, 80, 81, 82, 13, 312, 311, 310, 415]
    eyes = [263, 249, 390, 373, 374, 380, 381, 382, 466, 388, 387, 386, 385, 384, 398,
            33, 7, 163, 144, 145, 154, 155, 246, 161, 160, 159, 158, 157, 173]
    brows = [276, 283, 282, 295, 300, 293, 334, 296, 46, 53, 52, 65, 70, 63, 105, 66]
    w = np.ones(N_MP, np.float32)
    w[lips] = 3
    w[eyes] = 3
    w[brows] = 2
    w[468:] = 0  # irises: driven by the eye coefficients, not by shape
    return w


class MultiViewShapeFitter:
    def __init__(self, runner, cfg: FitConfig | None = None):
        import torch

        self.torch = torch
        self.fvr = runner.fvr
        self.dev = runner.device
        self.L = coeff_layout(runner.fvd)
        self.cfg = cfg or FitConfig()
        self.kp = torch.as_tensor(np.asarray(runner.fvd["keypoints_mediapipe"]).reshape(-1)[:N_MP].astype(np.int64),
                                  device=self.dev)
        self.base_w = torch.as_tensor(_mp_weights(), device=self.dev)

    # --- pieces ----------------------------------------------------------------
    def _t(self, a):
        return self.torch.tensor(np.asarray(a, np.float32), device=self.dev)

    def target(self, fit):
        """MediaPipe landmarks in the view's 256-px crop frame + inter-ocular distance there."""
        b = np.asarray(fit.bbox, np.float64)
        s = self.fvr.imgsize / (b[2] - b[0])
        tgt = (fit.lms2d[:N_MP] - b[:2]) * s
        return self._t(tgt), float(np.linalg.norm(tgt[IOD[0]] - tgt[IOD[1]]))

    def shape(self, idc, exp, eyes):
        exp_ = exp.clone()
        exp_[:, 14:16] = self.fvr.adjust_eyes(exp_[:, 14:16])
        exp_[:, 49:50] = self.fvr.adjust_mouth(exp_[:, 49:50])
        return self.fvr.get_vs(idc, exp_, eyes)

    def project(self, vs, ang, trans):
        rot = self.fvr.compute_rotation_matrix(ang)
        return self.fvr.project_vs(self.fvr.rigid_transform(vs, rot, trans))[:, :, :2], rot

    def visibility(self, vs, rot):
        """cos between each landmark vertex normal and the camera (1 = facing it)."""
        torch = self.torch
        n = self.fvr.compute_norm(vs, self.fvr.tri, self.fvr.point_buf)
        nz = torch.matmul(n, rot)[0, self.kp, 2]
        cos = (-nz).clamp(0, 1)
        return torch.where(cos > self.cfg.min_cos, cos, torch.zeros_like(cos))

    # --- fit ---------------------------------------------------------------------
    def fit(self, fits, init_id=None, init_exp=None, steps=None, log=None, extra_loss=None,
            freeze_shape=False):
        """Return (coeffs for the FRONT view with fitted shared id/exp, info dict).

        ``fits`` are ``ViewFit``s, front first. Only id, exp and per-view
        angles/translation are optimised; eyes, texture and lighting keep the
        network values.
        """
        torch = self.torch
        cfg = self.cfg
        L = self.L
        steps = steps or cfg.steps
        C = [self._t(f.coeffs)[None] for f in fits]
        idc = (self._t(init_id)[None] if init_id is not None
               else torch.stack([c[:, L["id"]] for c in C]).mean(0)).clone().requires_grad_(True)
        exp0 = self._t(init_exp)[None] if init_exp is not None else C[0][:, L["exp"]].clone()
        exp = exp0.clone().requires_grad_(True)
        angs = [c[:, L["angles"]].clone().requires_grad_(True) for c in C]
        trs = [c[:, L["trans"]].clone().requires_grad_(True) for c in C]
        eyes = [c[:, L["eyes"]] for c in C]
        tg = [self.target(f) for f in fits]
        nose = torch.zeros(N_MP, device=self.dev)
        nose[list(MP_NOSE_SET)] = 1
        bw = self.base_w * (1 + (cfg.w_nose - 1) * nose)
        bw_side = bw.clone()
        if not cfg.side_oval:
            bw_side[list(MP_OVAL)] = 0
        id_net = torch.stack([c[:, L["id"]] for c in C]).mean(0)

        if freeze_shape:  # only per-view head pose/translation (e.g. cameras for texture)
            idc.requires_grad_(False)
            exp.requires_grad_(False)
        opt = torch.optim.Adam(([] if freeze_shape else [idc, exp]) + angs + trs, lr=cfg.lr)
        vis = [None] * len(fits)
        hist = []
        with torch.enable_grad():
            for it in range(steps):
                opt.zero_grad()
                loss = 0.0
                # id/exp are shared; per-view eye rotation only moves eyeball vertices, whose
                # (iris) landmarks have weight 0, so one shape serves every view
                vs = self.shape(idc, exp, eyes[0])
                for v in range(len(fits)):
                    proj, rot = self.project(vs, angs[v], trs[v])
                    if it % cfg.visibility_every == 0:
                        with torch.no_grad():
                            vis[v] = self.visibility(vs, rot)
                    r = (proj[0, self.kp] - tg[v][0]).norm(dim=1) / tg[v][1]
                    rho = torch.sqrt(r ** 2 + cfg.charbonnier ** 2) - cfg.charbonnier
                    w = (bw if v == 0 else bw_side) * vis[v]
                    loss = loss + (w * rho).sum() / w.sum()
                loss = loss / len(fits) + cfg.w_id * (idc ** 2).sum() + cfg.w_exp * ((exp - exp0) ** 2).sum() \
                    + cfg.w_id_net * ((idc - id_net) ** 2).sum()
                if extra_loss is not None:  # e.g. profile silhouette; gets the canonical shape
                    loss = loss + extra_loss(vs, it)
                loss.backward()
                opt.step()
                if it % 100 == 0 or it == steps - 1:
                    hist.append(round(float(loss), 5))
        out = C[0].clone()
        out[:, L["id"]] = idc.detach()
        out[:, L["exp"]] = exp.detach()
        out[:, L["angles"]] = angs[0].detach()
        out[:, L["trans"]] = trs[0].detach()
        per_view = []
        for v in range(len(fits)):
            c = C[v].clone()
            c[:, L["id"]] = idc.detach()
            c[:, L["exp"]] = exp.detach()
            c[:, L["angles"]] = angs[v].detach()
            c[:, L["trans"]] = trs[v].detach()
            per_view.append(c[0].cpu().numpy())
        info = {"mode": "multiview", "views": [f.name for f in fits], "steps": steps, "loss_history": hist,
                "config": cfg.__dict__.copy()}
        if log is not None:
            log.append(f"geometry fit: shared id+exp over {info['views']}, loss {hist[0]} -> {hist[-1]}")
        return out[0].cpu().numpy(), per_view, info

    # --- evaluation ----------------------------------------------------------------
    def nme(self, fit, coeffs, refit_pose_steps: int = 0, nose_only: bool = False) -> float:
        """Visible-landmark error / IOD of ``coeffs``' shape in ``fit``'s photo. With
        ``refit_pose_steps``, only that view's pose/translation is re-optimised (shape frozen):
        the fair held-out test of a shape that was fitted without this photo."""
        torch = self.torch
        L = self.L
        c = self._t(coeffs)[None]
        idc, exp, eyes = c[:, L["id"]], c[:, L["exp"]], c[:, L["eyes"]]
        ang = c[:, L["angles"]].clone()
        tr = c[:, L["trans"]].clone()
        tgt, iod = self.target(fit)
        with torch.no_grad():
            vs = self.shape(idc, exp, eyes)
        if refit_pose_steps:
            ang.requires_grad_(True)
            tr.requires_grad_(True)
            opt = torch.optim.Adam([ang, tr], lr=1e-2)
            with torch.enable_grad():
                for _ in range(refit_pose_steps):
                    opt.zero_grad()
                    proj, _ = self.project(vs, ang, tr)
                    ((proj[0, self.kp] - tgt).norm(dim=1) * self.base_w).sum().backward()
                    opt.step()
        with torch.no_grad():
            proj, rot = self.project(vs, ang, tr)
            vis = self.visibility(vs, rot) > 0
            sel = vis & (self.base_w > 0)
            if nose_only:
                m = torch.zeros_like(sel)
                m[list(MP_NOSE_SET)] = True
                sel = sel & m
            err = (proj[0, self.kp] - tgt).norm(dim=1)[sel]
        return float(err.mean() / iod)
