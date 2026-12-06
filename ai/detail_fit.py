"""REJECTED EXPERIMENT (not wired into the pipeline): per-vertex detail on top of the FLAME fit.

Held-out profile check, 2026-12-06, subjects 001-004: the nose gap got worse in every setting tried
(0.91 -> 1.06..1.15 % of face height), so this stays out of flame_reconstruct. Kept for reference.

Pixel3DMM predicts a surface-normal image per photo (``pre/<vid>/p3dmm/normals``), in the
head's own unposed FLAME frame (checked: raw cos to the fitted mesh ~0.93, no axis flips).
The tracker only fits FLAME's ~300 shape coefficients to them; here every face vertex may
move a little along its normal so the mesh normals follow the predicted ones:

    loss = sum_v w_v (1 - cos(n_v(V), t_v)) + smoothness (graph Laplacian) + small-offset prior

t_v = visibility-weighted mean of the predicted normals at v's pixel over all views (z-buffer
at the 512 px crop, so a cheek hidden behind the nose in a 45 deg view is not sampled).
Only the face region moves (nose, lips, cheeks, forehead; eyes/eyeballs/ears/neck fixed),
with a smooth falloff to zero at its border.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

STEPS = 150
W_LAP = 400.0      # smoothness of the offset field
W_MAG = 2.0        # keeps offsets small (in face-height units)
MAX_MM = 4.0       # offsets are clamped to +-4 mm


def _region(topo) -> np.ndarray:
    n = len(topo.template)
    hit = lambda *k: np.isin(np.arange(n), np.concatenate([topo.masks[x] for x in k]))  # noqa: E731
    move = hit("face", "nose", "lips", "forehead")
    fixed = hit("left_eyeball", "right_eyeball", "eye_region", "left_ear", "right_ear", "neck", "boundary")
    return move & ~fixed


def _falloff(topo, region: np.ndarray, rings: int = 4) -> np.ndarray:
    f = topo.faces
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    dist = np.where(region, 99, 0)
    for k in range(1, rings + 1):
        inner = dist == k - 1
        nb = np.zeros(len(region), bool)
        nb[e[inner[e[:, 0]], 1]] = True
        nb[e[inner[e[:, 1]], 0]] = True
        dist[nb & (dist > k)] = k
    return np.clip(dist / rings, 0, 1), e


def normal_targets(res, work_dir: Path, crops: dict, vid: str = "views"):
    """(t (N,3) unit target normals, w (N,) weights) from the Pixel3DMM normal images."""
    from PIL import Image

    from ai.texture_projection import zbuffer_depth

    topo_faces = None
    cy0, _, cx0, cx1 = np.load(Path(work_dir) / "pre" / vid / "crop_ymin_ymax_xmin_xmax.npy")
    s1 = (cx1 - cx0) / 512.0
    n = len(res.canonical)
    acc, wsum = np.zeros((n, 3)), np.zeros(n)
    for i, v in enumerate(res.views):
        png = Path(work_dir) / "pre" / vid / "p3dmm" / "normals" / f"{i:05d}.png"
        if not png.exists():
            continue
        nm = np.asarray(Image.open(png).convert("RGB").resize((512, 512)), np.float32) / 255 * 2 - 1
        ox, oy, sc = crops[v.name]
        px = ((v.proj[:, 0] - ox) / sc - cx0) / s1
        py = ((v.proj[:, 1] - oy) / sc - cy0) / s1
        if topo_faces is None:
            from ai.flame_assets import topology

            topo_faces = topology().faces
        depth = zbuffer_depth(SimpleNamespace(image_rgb=np.zeros((512, 512, 3), np.uint8),
                                              vs_proj=np.column_stack([px, py, v.proj[:, 2]])), topo_faces)
        inside = (px >= 0) & (px < 511) & (py >= 0) & (py < 511)
        xi, yi = np.clip(np.round(px).astype(int), 0, 511), np.clip(np.round(py).astype(int), 0, 511)
        zr = np.ptp(v.proj[:, 2])
        visible = inside & (v.proj[:, 2] <= depth[yi, xi] + 0.01 * zr)
        facing = np.clip(-v.normals_cam[:, 2], 0, 1)
        w = np.where(visible & (facing > 0.3), facing ** 2, 0.0)
        acc += w[:, None] * nm[yi, xi]
        wsum += w
    t = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-9)
    return t, np.clip(wsum, 0, 1)


def refine(topo, base: np.ndarray, t: np.ndarray, w: np.ndarray, steps: int = STEPS, log: list | None = None):
    """Return (refined vertices, info). ``base`` (5023,3) metres."""
    import torch

    region = _region(topo)
    fall, e = _falloff(topo, region)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    V0 = torch.as_tensor(base, dtype=torch.float32, device=dev)
    F = torch.as_tensor(topo.faces, device=dev)

    def vnormals(V):
        fn = torch.linalg.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        nn = torch.zeros_like(V).index_add_(0, F.reshape(-1), fn.repeat_interleave(3, 0))
        return nn / (nn.norm(dim=1, keepdim=True) + 1e-12)

    N0 = vnormals(V0)
    if ((V0 - V0.mean(0)) * N0).sum() < 0:
        N0 = -N0
    lm = topo.landmarks
    face_h = float(np.linalg.norm(base[lm["nasion"]] - base[lm["subnasale"]])) * 2.6
    W = torch.as_tensor(w * fall, dtype=torch.float32, device=dev)
    T = torch.as_tensor(t, dtype=torch.float32, device=dev)
    Fm = torch.as_tensor(fall, dtype=torch.float32, device=dev)
    ii = torch.as_tensor(np.concatenate([e[:, 0], e[:, 1]]), device=dev)
    jj = torch.as_tensor(np.concatenate([e[:, 1], e[:, 0]]), device=dev)
    deg = torch.zeros(len(base), device=dev).index_add_(0, ii, torch.ones(len(ii), device=dev))
    d = torch.zeros(len(base), device=dev, requires_grad=True)
    opt = torch.optim.Adam([d], lr=2e-4)
    lim = MAX_MM / 1000.0
    hist = []
    with torch.enable_grad():
        for it in range(steps):
            off = Fm * d.clamp(-lim, lim)
            V = V0 + off[:, None] * N0
            n = vnormals(V)
            n = n if float(((V - V.mean(0)) * n).sum()) > 0 else -n
            data = (W * (1 - (n * T).sum(1))).sum() / W.sum().clamp(min=1)
            lap = off - torch.zeros_like(off).index_add_(0, ii, off[jj]) / deg.clamp(min=1)
            reg = W_LAP * (lap / face_h).pow(2).mean() + W_MAG * (off / face_h).pow(2).mean()
            loss = data + reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it % 50 == 0 or it == steps - 1:
                hist.append([round(float(data), 5), round(float(reg), 6)])
    with torch.no_grad():
        off = (Fm * d.clamp(-lim, lim)).cpu().numpy()
        V = base + off[:, None] * N0.cpu().numpy()
    info = {"moved_vertices": int((np.abs(off) > 1e-5).sum()), "offset_mm_absmax": round(float(np.abs(off).max() * 1000), 2),
            "offset_mm_absmean": round(float(np.abs(off[region]).mean() * 1000), 3), "loss_history": hist}
    if log is not None:
        log.append(f"detail fit: {info['moved_vertices']} vertices moved along normals to Pixel3DMM's predicted "
                   f"normals, mean |offset| {info['offset_mm_absmean']} mm, max {info['offset_mm_absmax']} mm")
    return V, info
