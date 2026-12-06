"""EXPERIMENTAL head/hair silhouette fit (flag ``RHINO_HEAD_FIT=silhouette``, default off).

FaceVerse fits the face; the rest of its head (scalp, back of the head) stays an
average bald skull, so hair volume and head outline never match the photos and the
texture there falls back to model colour. This module moves ONLY the non-face head
vertices, each along its own normal by a smooth scalar field, so that in every photo
the projected head outline lies on the person's head+hair outline (Selfie Multiclass:
hair + face skin + body skin, above the ear lobes).

* Face region (``face_mask_bigger``) and ears stay fixed, with a smooth ramp around
  them: nose masks, landmarks and the face fit are untouched; vertex count, order and
  topology never change.
* Photos are matched with trimmed nearest-contour correspondences (refreshed during the
  fit). Contour points farther than ``trim`` face heights (ponytail, hands, shoulders)
  are ignored instead of inflating the skull towards them.
* Rows below the lowest ear point are ignored: the mesh has no neck there, and hair
  hanging past the jaw cannot be represented by a skull displacement.

Cameras: ``FaceVerseCam`` (perspective, the joint fit's per-view pose in the view's
crop frame) for landmark views; ``ProfileCam`` (the scaled orthographic placement found
by ``ai.profile_fit.align``) for silhouette-only profiles.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np

MODES = ("off", "silhouette")
N_HEAD = 13916
HEAD_CLASSES = (1, 2, 3)  # hair, body-skin, face-skin (ai.segmentation.LABELS)


def head_fit_mode() -> str:
    mode = os.environ.get("RHINO_HEAD_FIT", "off")
    if mode not in MODES:
        raise ValueError(f"RHINO_HEAD_FIT must be one of {MODES}, got {mode!r}")
    return mode


def raster_mask(P: np.ndarray, tri: np.ndarray, shape: tuple) -> np.ndarray:
    """Union of projected triangles (cv2.fillPoly with many polygons uses even-odd filling,
    so overlapping front/back triangles would cancel; rasterise them properly instead)."""
    from ai.faceverse_adapter import FACEVERSE_DIR

    sys.path.insert(0, str(FACEVERSE_DIR)) if str(FACEVERSE_DIR) not in sys.path else None
    from Sim3DR import rasterize

    h, w = shape
    ver = np.zeros((len(P), 3), np.float32)
    ver[:, :2] = P
    col = np.ones((len(P), 3), np.float32)
    img, _ = rasterize(ver, np.ascontiguousarray(tri, np.int32), col, height=h, width=w, channel=3)
    return img[..., 0] > 0.5


def head_mask(probs: np.ndarray) -> np.ndarray:
    """Largest connected blob where hair + body skin + face skin is the likelier label."""
    import cv2

    m = (probs[..., list(HEAD_CLASSES)].sum(-1) > 0.5).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.zeros(m.shape, bool)
    return lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


# --- cameras ---------------------------------------------------------------------
class FaceVerseCam:
    def __init__(self, fvr, angles, trans, bbox):
        import torch

        dev = fvr.p_mat.device
        self.fvr = fvr
        self.rot = fvr.compute_rotation_matrix(torch.as_tensor(np.asarray(angles, np.float32)[None], device=dev))
        self.trans = torch.as_tensor(np.asarray(trans, np.float32)[None], device=dev)
        b = np.asarray(bbox, np.float64)
        self.scale = (b[2] - b[0]) / fvr.imgsize
        self.off = b[:2]

    def project(self, V):
        """V (N,3) canonical -> (N,2) image px, (N,) depth."""
        p = self.fvr.project_vs(self.fvr.rigid_transform(V[None], self.rot, self.trans))[0]
        return _affine(p[:, :2], self.scale, self.off), p[:, 2]

    def facing(self, N):
        """cos between normals and the direction towards the camera (1 = facing it)."""
        return -(N @ self.rot[0])[:, 2]


def _affine(xy, scale, off):
    return xy * float(scale) + xy.new_tensor(np.asarray(off, np.float32))


class ProfileCam:
    def __init__(self, al: dict, nose_left: bool, device):
        import torch

        from ai.profile_fit import rot

        self.R = torch.as_tensor(rot(al["pitch"], al["yaw_off"]), dtype=torch.float32, device=device)
        self.s, self.tx, self.ty = al["s"], al["tx"], al["ty"]
        self.sign = -1.0 if nose_left else 1.0

    def project(self, V):
        import torch

        p = V @ self.R.T
        x = self.sign * (self.s * (-p[:, 2]) + self.tx)
        y = self.s * p[:, 1] + self.ty
        return torch.stack([x, y], 1), p[:, 0] * self.sign

    def facing(self, N):
        return (N @ self.R.T)[:, 0] * -self.sign


# --- mesh helpers -------------------------------------------------------------------
def _neighbours(tri: np.ndarray, n: int):
    t = tri[(tri < n).all(1)]
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    return e


def free_weight(fvd: dict, ramp_rings: int = 6) -> np.ndarray:
    """1 on scalp/back of head, 0 on face (face_mask_bigger) and ears, smooth ramp in between."""
    n = N_HEAD
    fixed = fvd["face_mask_bigger"][:n].astype(bool) | (fvd["parsing"]["left_ear"][:n] > 0) \
        | (fvd["parsing"]["right_ear"][:n] > 0)
    e = _neighbours(np.asarray(fvd["tri"]), n)
    dist = np.where(fixed, 0, ramp_rings).astype(float)
    frontier = fixed.copy()
    for k in range(1, ramp_rings):
        nb = np.zeros(n, bool)
        nb[e[frontier[e[:, 0]], 1]] = True
        nb[e[frontier[e[:, 1]], 0]] = True
        new = nb & (dist > k)
        dist[new] = k
        frontier = new
    w = dist / ramp_rings
    return 0.5 - 0.5 * np.cos(np.pi * w)  # smooth 0..1


@dataclass
class HeadFitConfig:
    steps: int = 240
    lr: float = 2e-3
    refresh_every: int = 30
    w_lap: float = 200.0
    w_mag: float = 0.05
    trim: float = 0.12          # ignore contour pairs farther than this (face heights)
    sil_cos: float = 0.35       # |cos| below this = silhouette candidate vertex
    max_px: int = 1000          # silhouettes are computed at most at this image size
    smooth_iters: int = 10      # displacement = (I/2 + A/2)^k raw: low-pass, no single-vertex spikes


class HeadSilhouetteFitter:
    def __init__(self, fvd: dict, device, cfg: HeadFitConfig | None = None):
        import torch

        self.torch = torch
        self.dev = device
        self.cfg = cfg or HeadFitConfig()
        self.tri = np.asarray(fvd["tri"])
        self.tri_head = self.tri[(self.tri < N_HEAD).all(1)]
        self.wfree = torch.as_tensor(free_weight(fvd), dtype=torch.float32, device=device)
        ears = (fvd["parsing"]["left_ear"][:N_HEAD] > 0) | (fvd["parsing"]["right_ear"][:N_HEAD] > 0)
        self.ear_idx = np.where(ears)[0]
        kp = np.asarray(fvd["keypoints_mediapipe"]).reshape(-1)
        self.gl, self.chin = int(kp[9]), int(kp[152])
        e = _neighbours(self.tri, N_HEAD)
        ii = np.concatenate([e[:, 0], e[:, 1]])
        jj = np.concatenate([e[:, 1], e[:, 0]])
        deg = np.bincount(ii, minlength=N_HEAD).astype(np.float32)
        vals = -1.0 / deg[ii]
        idx = np.concatenate([np.stack([ii, jj]), np.stack([np.arange(N_HEAD)] * 2)], 1)
        v = np.concatenate([vals, np.ones(N_HEAD, np.float32)])
        self.L = torch.sparse_coo_tensor(torch.as_tensor(idx), torch.as_tensor(v), (N_HEAD, N_HEAD)).coalesce().to(device)

    def _smoother(self):
        """0.5 I + 0.5 A (A = neighbour average) as a sparse matrix: M = I - 0.5 L."""
        torch = self.torch
        Li = self.L.indices()
        Lv = self.L.values()
        eye = Li[0] == Li[1]
        v = torch.where(eye, 1 - 0.5 * Lv, -0.5 * Lv)
        return torch.sparse_coo_tensor(Li, v, self.L.shape).coalesce()

    def normals(self, V):
        torch = self.torch
        t = torch.as_tensor(self.tri_head, device=V.device)
        fn = torch.linalg.cross(V[t[:, 1]] - V[t[:, 0]], V[t[:, 2]] - V[t[:, 0]])
        n = torch.zeros_like(V).index_add_(0, t.reshape(-1), fn.repeat_interleave(3, 0))
        n = n / (n.norm(dim=1, keepdim=True) + 1e-12)
        # outward: away from the head's centroid on average
        if ((V - V.mean(0)) * n).sum() < 0:
            n = -n
        return n

    def _targets(self, V, N, cam, mask, scale):
        """Silhouette correspondences of one view: (vertex ids, target px) in full-image px."""
        from scipy import ndimage

        torch = self.torch
        cfg = self.cfg
        with torch.no_grad():
            P, _ = cam.project(V)
            cos = cam.facing(N)
        P = P.cpu().numpy() * scale
        cos = cos.cpu().numpy()
        h, w = mask.shape
        mm = raster_mask(P, self.tri_head, (h, w))
        mb = mm & ~ndimage.binary_erosion(mm)
        ib = mask & ~ndimage.binary_erosion(mask)
        if not ib.any() or not mb.any():
            return None
        dist_m = ndimage.distance_transform_edt(~mb)
        _, (ny, nx) = ndimage.distance_transform_edt(~ib, return_indices=True)
        face_px = np.linalg.norm(P[self.gl] - P[self.chin])
        y_cut = P[self.ear_idx, 1].max()
        xi = np.clip(np.round(P[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(P[:, 1]).astype(int), 0, h - 1)
        inside = (P[:, 0] >= 0) & (P[:, 0] < w) & (P[:, 1] >= 0) & (P[:, 1] < h)
        cand = inside & (np.abs(cos) < cfg.sil_cos) & (dist_m[yi, xi] < 2.0) & (P[:, 1] < y_cut)
        cand &= self.wfree.cpu().numpy() > 0.05
        vid = np.where(cand)[0]
        tgt = np.stack([nx[yi[vid], xi[vid]], ny[yi[vid], xi[vid]]], 1).astype(np.float32)
        d = np.linalg.norm(tgt - P[vid], axis=1)
        keep = d < cfg.trim * face_px
        if keep.sum() < 20:
            return None
        return vid[keep], tgt[keep] / scale, face_px / scale

    def fit(self, base_vs: np.ndarray, views: list, log: list | None = None):
        """``views`` = [(camera, head mask bool HxW)]. Returns (displacement (N_HEAD,3) numpy, info)."""
        import cv2

        torch = self.torch
        cfg = self.cfg
        V0 = torch.as_tensor(np.asarray(base_vs[:N_HEAD], np.float32), device=self.dev)
        N0 = self.normals(V0)
        d_raw = torch.zeros(N_HEAD, device=self.dev, requires_grad=True)
        M = self._smoother()

        def field(x):
            for _ in range(cfg.smooth_iters):
                x = torch.sparse.mm(M, x[:, None])[:, 0]
            return x
        opt = torch.optim.Adam([d_raw], lr=cfg.lr)
        small = []
        for cam, mask in views:
            sc = min(1.0, cfg.max_px / max(mask.shape))
            m = cv2.resize(mask.astype(np.uint8), None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST).astype(bool)
            small.append((cam, m, sc))
        pairs = [None] * len(views)
        hist, used = [], []
        with torch.enable_grad():
            for it in range(cfg.steps):
                d = field(d_raw)
                disp = (self.wfree * d)[:, None] * N0
                V = V0 + disp
                if it % cfg.refresh_every == 0:
                    Nn = self.normals(V.detach())
                    pairs = [self._targets(V.detach(), Nn, cam, m, sc) for cam, m, sc in small]
                    if it == 0:
                        used = [p is not None for p in pairs]
                loss = 0.0
                nv = 0
                for (cam, _, _), pr in zip(small, pairs):
                    if pr is None:
                        continue
                    vid, tgt, fpx = pr
                    P, _ = cam.project(V[torch.as_tensor(vid, device=self.dev)])
                    r = (P - torch.as_tensor(tgt, device=self.dev)).norm(dim=1) / fpx
                    loss = loss + (torch.sqrt(r ** 2 + 1e-4) - 1e-2).mean()
                    nv += 1
                if nv == 0:
                    break
                wd = self.wfree * d
                lap = torch.sparse.mm(self.L, wd[:, None])[:, 0]
                loss = loss / nv + cfg.w_lap * (lap ** 2).mean() + cfg.w_mag * (wd ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                if it % 60 == 0 or it == cfg.steps - 1:
                    hist.append(round(float(loss), 5))
        with torch.no_grad():
            disp = ((self.wfree * field(d_raw))[:, None] * N0).cpu().numpy()
        mag = np.linalg.norm(disp, axis=1)
        face_h = float(np.linalg.norm(base_vs[self.gl] - base_vs[self.chin]))
        info = {"mode": "silhouette", "views_used": used, "loss_history": hist,
                "max_offset_face_heights": round(float(mag.max() / face_h), 3),
                "mean_offset_face_heights_scalp": round(float(mag[self.wfree.cpu().numpy() > 0.5].mean() / face_h), 4),
                "config": cfg.__dict__.copy()}
        if log is not None:
            log.append(f"head fit: scalp moved along normals to match {sum(used)} head silhouettes, "
                       f"max {info['max_offset_face_heights']:.2f} face heights")
        return disp, info
