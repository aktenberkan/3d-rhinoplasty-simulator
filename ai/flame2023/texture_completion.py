"""Chart-aware facial hole repair & optional region-aware synthetic texture completion.

Strictly local, deterministic, CIELAB-based completion that preserves all originally
observed photo texels byte-for-byte unchanged, never smears across isolated triangle UV
charts, protects eye/nostril/mouth interiors, and separates hair vs skin donor statistics.
Never imported by production ``services.api.compose_ai``.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .preview_segmentation import (
    IDX_BACKGROUND,
    IDX_BODY_SKIN,
    IDX_CLOTHES,
    IDX_FACE_SKIN,
    IDX_HAIR,
    IDX_OTHERS,
    SURFACE_REGION_EARS,
    SURFACE_REGION_FACE,
    SURFACE_REGION_NAMES,
    SURFACE_REGION_NECK,
    SURFACE_REGION_SCALP,
)
from .texture_projection import bilinear, pad_atlas

# 7-class texel diagnostic labels (matches Section 3 specification).
DIAG_UNUSED_PADDING = 0
DIAG_OBSERVED = 1
DIAG_REJECTED_SEGMENTATION = 2
DIAG_REJECTED_VISIBILITY = 3
DIAG_UNSEEN_NO_CAMERA = 4
DIAG_UV_SEAM_MISMATCH = 5
DIAG_FEATURE_EXCLUDED = 6

DIAG_CLASS_NAMES = (
    "unused_atlas_padding",
    "observed_accepted",
    "rejected_segmentation",
    "rejected_visibility",
    "unseen_no_camera",
    "uv_seam_boundary",
    "feature_excluded",
)

DIAG_PALETTE = np.array(
    [
        [25, 29, 36],     # 0: unused padding (dark slate)
        [34, 197, 94],    # 1: observed accepted (green)
        [250, 204, 21],   # 2: rejected by segmentation (yellow)
        [249, 115, 22],   # 3: rejected by z-buffer/grazing normal (orange)
        [100, 116, 139],  # 4: unseen by any camera (slate gray)
        [239, 68, 68],    # 5: UV seam / conflict boundary (red)
        [168, 85, 247],   # 6: protected feature excluded (purple)
    ],
    dtype=np.uint8,
)

# Provenance labels for completed atlas.
PROV_UNUSED = 0
PROV_OBSERVED = 1
PROV_ALTERNATE_VIEW = 2
PROV_SYNTHETIC = 3
PROV_PROTECTED_UNOBSERVED = 4

PROV_PALETTE = np.array(
    [
        [25, 29, 36],     # 0: unused atlas background
        [34, 197, 94],    # 1: observed (measured)
        [56, 189, 248],   # 2: alternate_view fallback
        [249, 115, 22],   # 3: synthetic_completion
        [168, 85, 247],   # 4: protected unobserved
    ],
    dtype=np.uint8,
)


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 255.0).reshape(-1, 1, 3) / 255.0
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2Lab)
    return lab.reshape(np.asarray(rgb).shape)


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    arr = np.asarray(lab, dtype=np.float32).reshape(-1, 1, 3)
    arr[:, 0, 0] = np.clip(arr[:, 0, 0], 0.0, 100.0)
    arr[:, 0, 1] = np.clip(arr[:, 0, 1], -127.0, 127.0)
    arr[:, 0, 2] = np.clip(arr[:, 0, 2], -127.0, 127.0)
    rgb = cv2.cvtColor(arr, cv2.COLOR_Lab2RGB) * 255.0
    return np.clip(rgb.reshape(np.asarray(lab).shape), 0.0, 255.0)


def flame_protected_feature_faces(v_template: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Deterministically mask FLAME eyeball, recessed eye-socket, nostril, and oral-cavity faces."""
    v = np.asarray(v_template, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    n_verts = len(v)
    parent = list(range(n_verts))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for tri in f:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        ra, rb, rc = find(a), find(b), find(c)
        if ra != rb:
            parent[rb] = ra
            rb = ra
        if ra != rc:
            parent[rc] = ra

    comp_sizes: dict[int, int] = {}
    for i in range(n_verts):
        r = find(i)
        comp_sizes[r] = comp_sizes.get(r, 0) + 1
    main_comp = max(comp_sizes, key=comp_sizes.__getitem__)
    non_main_vert = np.array([find(i) != main_comp for i in range(n_verts)], dtype=bool)
    eyeballs = non_main_vert[f].any(axis=1)

    c = v[f].mean(axis=1)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)

    eye_cavity = (
        (np.abs(c[:, 0]) > 0.017)
        & (np.abs(c[:, 0]) < 0.043)
        & (c[:, 1] > 0.011)
        & (c[:, 1] < 0.028)
        & (c[:, 2] > 0.005)
        & (c[:, 2] < 0.038)
    )
    nostrils = (
        (np.abs(c[:, 0]) < 0.018)
        & (c[:, 1] > -0.023)
        & (c[:, 1] < -0.009)
        & (c[:, 2] > 0.048)
        & (fn[:, 1] < -0.58)
    )
    mouth_cavity = (
        (np.abs(c[:, 0]) < 0.026)
        & (c[:, 1] > -0.051)
        & (c[:, 1] < -0.028)
        & (c[:, 2] > -0.010)
        & (c[:, 2] < 0.042)
    )
    return eyeballs | eye_cavity | nostrils | mouth_cavity


def build_face_adjacency(faces: np.ndarray) -> list[list[int]]:
    """Build 3D mesh face-adjacency list via shared triangle edges."""
    f = np.asarray(faces, dtype=np.int64)
    edge_map: dict[tuple[int, int], list[int]] = {}
    for fi, tri in enumerate(f):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = (int(a), int(b)) if a < b else (int(b), int(a))
            edge_map.setdefault(key, []).append(fi)
    adj: list[list[int]] = [[] for _ in range(len(f))]
    for flist in edge_map.values():
        if len(flist) == 2:
            f0, f1 = flist
            adj[f0].append(f1)
            adj[f1].append(f0)
    return adj


def _unique_mesh_edges(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unique undirected vertex edge pairs (eu, ev) over mesh faces."""
    f = np.asarray(faces, dtype=np.int64)
    pairs = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    ordered = np.sort(pairs, axis=1)
    uniq = np.unique(ordered, axis=0)
    return uniq[:, 0], uniq[:, 1]


def _diffuse_region_vertices(
    n_verts: int,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    region_vert_mask: np.ndarray,
    seed_vert_mask: np.ndarray,
    seed_vert_lab: np.ndarray,
    fallback_lab: np.ndarray,
    *,
    tau_hops: float = 10.0,
    iters: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized BFS hop distance + smooth Jacobi harmonic Lab diffusion over 3D vertex graph."""
    dist = np.full(n_verts, np.inf, dtype=np.float32)
    lab = np.tile(fallback_lab[None, :], (n_verts, 1)).astype(np.float32)
    valid_seeds = region_vert_mask & seed_vert_mask
    if not valid_seeds.any():
        return lab, dist

    e_keep = region_vert_mask[edge_u] & region_vert_mask[edge_v]
    eu = edge_u[e_keep]
    ev = edge_v[e_keep]
    adj_v: list[list[int]] = [[] for _ in range(n_verts)]
    for u, v in zip(eu.tolist(), ev.tolist()):
        adj_v[u].append(v)
        adj_v[v].append(u)

    q: deque[int] = deque()
    for vi in np.flatnonzero(valid_seeds):
        dist[vi] = 0.0
        lab[vi] = seed_vert_lab[vi]
        q.append(int(vi))

    while q:
        cur = q.popleft()
        nd = dist[cur] + 1.0
        for nb in adj_v[cur]:
            if nd < dist[nb]:
                dist[nb] = nd
                q.append(nb)

    # Wavefront initialization so unseeded vertices start close to nearest observed neighbor.
    unseeded = np.flatnonzero(region_vert_mask & (~valid_seeds) & np.isfinite(dist))
    for vi in unseeded[np.argsort(dist[unseeded])]:
        nbs = [nb for nb in adj_v[vi] if dist[nb] < dist[vi]]
        if nbs:
            lab[vi] = np.mean(lab[nbs], axis=0)

    if eu.size and unseeded.size:
        deg = np.zeros(n_verts, dtype=np.float32)
        np.add.at(deg, eu, 1.0)
        np.add.at(deg, ev, 1.0)
        update_mask = region_vert_mask & (~valid_seeds) & (deg > 0)
        for _ in range(iters):
            acc = np.zeros((n_verts, 3), dtype=np.float32)
            np.add.at(acc, eu, lab[ev])
            np.add.at(acc, ev, lab[eu])
            lab[update_mask] = acc[update_mask] / deg[update_mask, None]

    blend = np.exp(-np.clip(dist, 0.0, 60.0) / float(tau_hops))[:, None]
    out_lab = np.where(
        valid_seeds[:, None],
        lab,
        blend * lab + (1.0 - blend) * fallback_lab[None, :],
    )
    return out_lab.astype(np.float32), dist


def classify_atlas_texels(
    size: int,
    face_regions: np.ndarray,
    protected_faces: np.ndarray,
    diag: dict,
) -> tuple[np.ndarray, dict, np.ndarray]:
    """Classify every UV atlas texel into the 7 diagnostic cause categories."""
    yy = diag["yy"]
    xx = diag["xx"]
    face_ids = diag["face_ids"]
    sourced = diag["sourced"]
    conflict_mask = diag["conflict_mask"]
    tex_region = diag.get("tex_region")
    if tex_region is None:
        tex_region = np.asarray(face_regions, dtype=np.int32)[face_ids]

    in_bounds_any = np.zeros(len(yy), dtype=bool)
    vis_ok_any = np.zeros(len(yy), dtype=bool)
    mask_ok_any = np.zeros(len(yy), dtype=bool)
    for ib, vo, mo in zip(
        diag["per_view_in_bounds"], diag["per_view_vis_ok"], diag["per_view_mask_ok"]
    ):
        in_bounds_any |= ib
        vis_ok_any |= vo
        mask_ok_any |= mo

    tex_protected = np.asarray(protected_faces, dtype=bool)[face_ids]
    cls = np.full(len(yy), DIAG_UNSEEN_NO_CAMERA, dtype=np.uint8)
    cls[in_bounds_any & (~vis_ok_any)] = DIAG_REJECTED_VISIBILITY
    cls[vis_ok_any & (~mask_ok_any)] = DIAG_REJECTED_SEGMENTATION
    cls[tex_protected & (~sourced)] = DIAG_FEATURE_EXCLUDED
    cls[sourced] = DIAG_OBSERVED
    cls[sourced & conflict_mask] = DIAG_UV_SEAM_MISMATCH

    class_map = np.full((size, size), DIAG_UNUSED_PADDING, dtype=np.uint8)
    class_map[yy, xx] = cls

    counts = {
        name: int(np.count_nonzero(cls == cid)) if cid != DIAG_UNUSED_PADDING else int(size * size - len(yy))
        for cid, name in enumerate(DIAG_CLASS_NAMES)
    }
    by_region = {}
    for rid, rname in enumerate(SURFACE_REGION_NAMES):
        rm = tex_region == rid
        by_region[rname] = {
            name: int(np.count_nonzero((cls == cid) & rm))
            for cid, name in enumerate(DIAG_CLASS_NAMES)
            if cid != DIAG_UNUSED_PADDING
        }
    vis_img = DIAG_PALETTE[class_map]
    return class_map, {"counts": counts, "by_region": by_region}, vis_img


def _sample_view_probs(views: list[dict], xy_list: list[np.ndarray]) -> list[dict[str, np.ndarray]]:
    """Sample raw semantic class probabilities at projected texel locations for each view."""
    sampled = []
    for view, xy in zip(views, xy_list):
        probs = view.get("selfie_probs")
        if probs is None:
            sampled.append({})
            continue
        p = np.asarray(probs, dtype=np.float32)
        sampled.append(
            {
                "bg": np.clip(bilinear(p[..., IDX_BACKGROUND : IDX_BACKGROUND + 1], xy)[:, 0], 0.0, 1.0),
                "hair": np.clip(bilinear(p[..., IDX_HAIR : IDX_HAIR + 1], xy)[:, 0], 0.0, 1.0),
                "body_skin": np.clip(bilinear(p[..., IDX_BODY_SKIN : IDX_BODY_SKIN + 1], xy)[:, 0], 0.0, 1.0),
                "face_skin": np.clip(bilinear(p[..., IDX_FACE_SKIN : IDX_FACE_SKIN + 1], xy)[:, 0], 0.0, 1.0),
                "clothes": np.clip(bilinear(p[..., IDX_CLOTHES : IDX_CLOTHES + 1], xy)[:, 0], 0.0, 1.0),
                "others": np.clip(bilinear(p[..., IDX_OTHERS : IDX_OTHERS + 1], xy)[:, 0], 0.0, 1.0),
            }
        )
    return sampled


def estimate_view_lab_offsets(
    views: list[dict],
    diag: dict,
    sampled_probs: list[dict[str, np.ndarray]],
    face_regions: np.ndarray,
    protected_faces: np.ndarray,
) -> dict[str, np.ndarray]:
    """Estimate conservative per-view Lab color harmonization offsets relative to reference view."""
    if len(views) < 2:
        return {v["name"]: np.zeros(3, dtype=np.float32) for v in views}
    ref_idx = 0
    for i, v in enumerate(views):
        if v["name"] == "front":
            ref_idx = i
            break

    tex_region = diag.get("tex_region")
    if tex_region is None:
        tex_region = np.asarray(face_regions, dtype=np.int32)[diag["face_ids"]]
    tex_protected = np.asarray(protected_faces, dtype=bool)[diag["face_ids"]]

    ref_valid = (
        diag["per_view_vis_ok"][ref_idx]
        & diag["per_view_mask_ok"][ref_idx]
        & (diag["per_view_normal_z"][ref_idx] >= 0.35)
        & (tex_region == SURFACE_REGION_FACE)
        & (~tex_protected)
    )
    if sampled_probs[ref_idx]:
        ref_valid &= sampled_probs[ref_idx]["face_skin"] >= 0.75

    ref_lab = _rgb_to_lab(diag["per_view_colors"][ref_idx])
    offsets: dict[str, np.ndarray] = {}
    for i, v in enumerate(views):
        if i == ref_idx:
            offsets[v["name"]] = np.zeros(3, dtype=np.float32)
            continue
        cur_valid = (
            ref_valid
            & diag["per_view_vis_ok"][i]
            & diag["per_view_mask_ok"][i]
            & (diag["per_view_normal_z"][i] >= 0.25)
        )
        if sampled_probs[i]:
            cur_valid &= sampled_probs[i]["face_skin"] >= 0.70
        if int(cur_valid.sum()) < 50:
            offsets[v["name"]] = np.zeros(3, dtype=np.float32)
            continue
        cur_lab = _rgb_to_lab(diag["per_view_colors"][i][cur_valid])
        delta = np.median(ref_lab[cur_valid] - cur_lab, axis=0).astype(np.float32)
        delta[0] = float(np.clip(delta[0], -12.0, 12.0))
        delta[1] = float(np.clip(delta[1], -6.0, 6.0))
        delta[2] = float(np.clip(delta[2], -6.0, 6.0))
        offsets[v["name"]] = delta
    return offsets


def _apply_lab_offset(rgb: np.ndarray, delta_lab: np.ndarray) -> np.ndarray:
    if np.allclose(delta_lab, 0.0):
        return rgb
    lab = _rgb_to_lab(rgb) + delta_lab[None, :]
    return _lab_to_rgb(lab)


def _pad_reserved_tiles(texture: np.ndarray, faces: np.ndarray, uv: np.ndarray, export_faces: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Backward-compatible entry point; extend gutters without changing surface pixels."""
    return pad_atlas(texture, ids, uv, export_faces)


def _trimmed_lab_median(rgb_samples: np.ndarray, low_q: float = 0.05, high_q: float = 0.95) -> tuple[np.ndarray, float]:
    lab = _rgb_to_lab(rgb_samples)
    l_vals = lab[:, 0]
    lo = float(np.quantile(l_vals, low_q))
    hi = float(np.quantile(l_vals, high_q))
    keep = (l_vals >= lo) & (l_vals <= hi)
    if not keep.any():
        keep = np.ones(len(lab), dtype=bool)
    med = np.median(lab[keep], axis=0).astype(np.float32)
    l_std = float(np.std(lab[keep, 0]))
    return med, l_std


def complete_texture_atlas(
    raw_texture: np.ndarray,
    faces: np.ndarray,
    vertices: np.ndarray,
    uv: np.ndarray,
    export_faces: np.ndarray,
    face_regions: np.ndarray,
    views: list[dict],
    diag: dict,
    *,
    enable_synthetic_completion: bool = True,
) -> dict:
    """Repair observed facial texture holes and optionally complete unseen head/neck regions.

    Guarantees:
    - ``raw_texture`` is never mutated and originally ``observed`` texels remain byte-for-byte identical.
    - Empty atlas background outside triangle charts remains untouched.
    - Protected facial features (eyeballs, eye cavities, nostrils, mouth interior) are never filled.
    - Hair donors are never used for skin and skin donors are never used for scalp hair.
    """
    size = int(raw_texture.shape[0])
    yy = diag["yy"]
    xx = diag["xx"]
    ids = diag["ids"]
    face_ids = diag["face_ids"]
    b = diag["bary"]
    sourced = np.asarray(diag["sourced"], dtype=bool)
    tex_region = np.asarray(face_regions, dtype=np.int32)[face_ids]
    protected_faces = flame_protected_feature_faces(vertices, faces)
    tex_protected = protected_faces[face_ids]

    class_map, diag_stats, diag_vis = classify_atlas_texels(size, face_regions, protected_faces, diag)
    sampled_probs = _sample_view_probs(views, diag["per_view_xy"])
    lab_offsets = estimate_view_lab_offsets(views, diag, sampled_probs, face_regions, protected_faces)

    # Start from the raw observed texel colors; never touch observed texels!
    tex_colors = raw_texture[yy, xx].astype(np.float32)
    observed_rgb = raw_texture[yy, xx].copy()
    provenance = np.full(len(yy), PROV_SYNTHETIC, dtype=np.uint8)
    provenance[sourced] = PROV_OBSERVED
    provenance[tex_protected & (~sourced)] = PROV_PROTECTED_UNOBSERVED

    # --- P2 Step 1: Alternate-view fallback for unobserved, non-protected texels ---
    alt_mask = np.zeros(len(yy), dtype=bool)
    alt_view_counts = {v["name"]: 0 for v in views}
    need_fill = (~sourced) & (~tex_protected)
    if views and need_fill.any():
        best_score = np.zeros(len(yy), dtype=np.float32)
        best_rgb = np.zeros((len(yy), 3), dtype=np.float32)
        best_view_idx = np.full(len(yy), -1, dtype=np.int32)
        min_alt_nz = np.where(
            np.isin(tex_region, (SURFACE_REGION_NECK, SURFACE_REGION_EARS)),
            0.16,
            0.08,
        ).astype(np.float32)
        for vi, view in enumerate(views):
            z_ok = diag["per_view_z_ok"][vi]
            nz = diag["per_view_normal_z"][vi]
            cand = need_fill & z_ok & (nz >= min_alt_nz)
            sprobs = sampled_probs[vi]
            if sprobs:
                bad = sprobs["bg"] + sprobs["clothes"] + sprobs["others"]
                # Strict rejection of background, clothes, backpack straps, and others (prevents white wall/collar bleed).
                cand &= (bad < 0.03) & (sprobs["clothes"] < 0.02)
                reg_prob = np.zeros(len(yy), dtype=np.float32)
                reg_prob[tex_region == SURFACE_REGION_FACE] = np.maximum(
                    sprobs["face_skin"][tex_region == SURFACE_REGION_FACE],
                    0.5 * sprobs["body_skin"][tex_region == SURFACE_REGION_FACE],
                )
                reg_prob[tex_region == SURFACE_REGION_EARS] = np.maximum(
                    sprobs["body_skin"][tex_region == SURFACE_REGION_EARS],
                    sprobs["face_skin"][tex_region == SURFACE_REGION_EARS],
                )
                reg_prob[tex_region == SURFACE_REGION_NECK] = np.maximum(
                    sprobs["body_skin"][tex_region == SURFACE_REGION_NECK],
                    0.75 * sprobs["face_skin"][tex_region == SURFACE_REGION_NECK],
                )
                reg_prob[tex_region == SURFACE_REGION_SCALP] = sprobs["hair"][tex_region == SURFACE_REGION_SCALP]
                cand &= reg_prob >= 0.60
            else:
                reg_prob = np.ones(len(yy), dtype=np.float32)
            sharp = float(view.get("sharpness", 300.0)) / 300.0
            vw = float(view.get("weight", 1.0))
            score = cand.astype(np.float32) * vw * reg_prob * (np.maximum(nz, 0.0) ** 2) * max(sharp, 0.25)
            better = cand & (score > best_score)
            if better.any():
                harmonized = _apply_lab_offset(diag["per_view_colors"][vi][better], lab_offsets[view["name"]])
                best_score[better] = score[better]
                best_rgb[better] = harmonized
                best_view_idx[better] = vi
        alt_mask = best_view_idx >= 0
        if alt_mask.any():
            tex_colors[alt_mask] = best_rgb[alt_mask]
            provenance[alt_mask] = PROV_ALTERNATE_VIEW
            for vi, view in enumerate(views):
                alt_view_counts[view["name"]] = int(np.count_nonzero(best_view_idx == vi))

    valid_measured_or_alt = sourced | alt_mask

    # Pre-index texels by face_id once to avoid O(F*N) scans inside per-face loops.
    order = np.argsort(face_ids, kind="mergesort")
    sorted_fids = face_ids[order]
    face_starts = np.searchsorted(sorted_fids, np.arange(len(faces)), side="left")
    face_ends = np.searchsorted(sorted_fids, np.arange(len(faces)), side="right")

    # --- P2 Step 2: Same-triangle UV chart local propagation for tiny isolated facial gaps ---
    face_has_valid = np.bincount(face_ids, weights=valid_measured_or_alt.astype(np.float64), minlength=len(faces)) > 0
    local_hole_mask = np.zeros(len(yy), dtype=bool)
    for fidx in np.flatnonzero(face_has_valid & (~protected_faces) & (face_regions == SURFACE_REGION_FACE)):
        tidx = order[face_starts[fidx] : face_ends[fidx]]
        v_mask = valid_measured_or_alt[tidx]
        if tidx.size == 0 or v_mask.all() or float(v_mask.mean()) < 0.50:
            continue
        # Local nearest-valid inside this single triangle's texels (never crosses UV charts).
        tri_valid = tidx[v_mask]
        tri_missing = tidx[~v_mask]
        pts_v = np.column_stack((xx[tri_valid], yy[tri_valid]))
        pts_m = np.column_stack((xx[tri_missing], yy[tri_missing]))
        nn = np.argmin(((pts_m[:, None, :] - pts_v[None, :, :]) ** 2).sum(-1), axis=1)
        tex_colors[tri_missing] = tex_colors[tri_valid[nn]]
        local_hole_mask[tri_missing] = True

    # --- P2 Step 3: Local 3D face-graph hole fill for isolated 1-2 hop surrounded facial holes ---
    adj = build_face_adjacency(faces)
    valid_after_chart = valid_measured_or_alt | local_hole_mask
    face_valid_after_chart = np.bincount(face_ids, weights=valid_after_chart.astype(np.float64), minlength=len(faces)) > 0
    face_colors_lab = np.zeros((len(faces), 3), dtype=np.float32)
    for fidx in np.flatnonzero(face_valid_after_chart):
        tidx = order[face_starts[fidx] : face_ends[fidx]]
        sel_t = tidx[valid_after_chart[tidx]]
        face_colors_lab[fidx] = np.median(_rgb_to_lab(tex_colors[sel_t]), axis=0)

    # Identify small enclosed face-region holes surrounded by valid face triangles within 2 hops.
    small_hole_faces = np.zeros(len(faces), dtype=bool)
    for fidx in np.flatnonzero((~face_valid_after_chart) & (face_regions == SURFACE_REGION_FACE) & (~protected_faces)):
        valid_nbs = [nb for nb in adj[fidx] if face_valid_after_chart[nb] and face_regions[nb] == SURFACE_REGION_FACE]
        if len(valid_nbs) >= 2:
            small_hole_faces[fidx] = True
            face_colors_lab[fidx] = np.mean(face_colors_lab[valid_nbs], axis=0)
    if small_hole_faces.any():
        small_rgb = _lab_to_rgb(face_colors_lab[small_hole_faces])
        small_map = dict(zip(np.flatnonzero(small_hole_faces).tolist(), small_rgb))
        for ti in np.flatnonzero(small_hole_faces[face_ids] & (~valid_after_chart) & (~tex_protected)):
            tex_colors[ti] = small_map[int(face_ids[ti])]
            local_hole_mask[ti] = True

    provenance[local_hole_mask] = PROV_SYNTHETIC
    # Build observed+repaired atlas before optional P3 unseen region completion.
    hole_repaired_valid = valid_after_chart | local_hole_mask

    # --- P3: Optional region-aware smooth vertex-diffused synthetic completion ---
    skin_donor_pixels = 0
    hair_donor_pixels = 0
    skin_donor_status = "not_run"
    hair_donor_status = "not_run"
    if enable_synthetic_completion:
        has_probs = bool(sampled_probs and any(bool(sp) for sp in sampled_probs))
        # 1. Estimate strict skin donor palette (high-confidence observed skin only).
        skin_cand = sourced & (~tex_protected) & np.isin(
            tex_region, (SURFACE_REGION_FACE, SURFACE_REGION_EARS, SURFACE_REGION_NECK)
        )
        if has_probs:
            dom_idx = diag["dominant_view_idx"]
            strict_skin = np.zeros(len(yy), dtype=bool)
            for vi, sp in enumerate(sampled_probs):
                if not sp:
                    continue
                sel = skin_cand & (dom_idx == vi)
                skin_p = np.maximum(sp["face_skin"], sp["body_skin"])
                strict_skin[sel] = (
                    (skin_p[sel] >= 0.78)
                    & (sp["hair"][sel] < 0.06)
                    & (sp["clothes"][sel] < 0.02)
                    & (sp["bg"][sel] < 0.03)
                    & (sp["others"][sel] < 0.05)
                    & (diag["per_view_normal_z"][vi][sel] >= 0.25)
                )
            skin_cand = strict_skin
        skin_donor_pixels = int(skin_cand.sum())
        if skin_donor_pixels >= 32:
            skin_lab_med, _ = _trimmed_lab_median(tex_colors[skin_cand], low_q=0.12, high_q=0.95)
            skin_donor_status = "observed_high_confidence_skin_palette"
        elif sourced.any():
            skin_lab_med, _ = _trimmed_lab_median(tex_colors[sourced & (~tex_protected)], low_q=0.12, high_q=0.95)
            skin_donor_status = "fallback_observed_face_palette"
        else:
            skin_lab_med = np.array([62.0, 12.0, 16.0], dtype=np.float32)
            skin_donor_status = "default_neutral_skin"

        # 2. Estimate strict hair donor palette (reliable hair pixels only; never skin!).
        hair_cand = sourced & (~tex_protected)
        if has_probs:
            dom_idx = diag["dominant_view_idx"]
            strict_hair = np.zeros(len(yy), dtype=bool)
            for vi, sp in enumerate(sampled_probs):
                if not sp:
                    continue
                sel = hair_cand & (dom_idx == vi)
                strict_hair[sel] = (
                    (sp["hair"][sel] >= 0.72)
                    & (sp["face_skin"][sel] < 0.12)
                    & (sp["body_skin"][sel] < 0.12)
                    & (sp["clothes"][sel] < 0.03)
                    & (sp["bg"][sel] < 0.03)
                    & (sp["others"][sel] < 0.05)
                )
            hair_cand = strict_hair
        else:
            hair_cand = np.zeros(len(yy), dtype=bool)
        hair_donor_pixels = int(hair_cand.sum())
        if hair_donor_pixels >= 100:
            hair_lab_med, hair_l_std = _trimmed_lab_median(tex_colors[hair_cand], low_q=0.15, high_q=0.90)
            hair_donor_status = "observed_reliable_hair_palette"
        else:
            # Insufficient reliable hair donor: subtle low-detail neutral/dark-neutral completion, never neck skin!
            hair_lab_med = np.array([26.0, 2.0, 4.0], dtype=np.float32)
            hair_l_std = 2.0
            hair_donor_status = "insufficient_hair_donor_fallback"

        # 3. Vertex-graph geodesic harmonic diffusion separately for skin vs scalp manifolds.
        # Route only the flat temporal/retroauricular skull wall to scalp; keep protruding ear pinna in skin!
        face_centers = np.asarray(vertices, dtype=np.float64)[faces].mean(axis=1)
        upper_ear_temporal = (
            (face_regions == SURFACE_REGION_EARS)
            & (
                ((face_centers[:, 1] > 0.025) & (face_centers[:, 2] < -0.046))
                | (
                    (face_centers[:, 2] < -0.064)
                    & (np.abs(face_centers[:, 0]) < 0.078)
                    & (face_centers[:, 1] > 0.002)
                )
            )
            & (hair_donor_pixels >= 100)
        )
        skin_region_faces = (
            np.isin(face_regions, (SURFACE_REGION_FACE, SURFACE_REGION_EARS, SURFACE_REGION_NECK))
            & (~upper_ear_temporal)
            & (~protected_faces)
        )
        scalp_region_faces = ((face_regions == SURFACE_REGION_SCALP) | upper_ear_temporal) & (~protected_faces)

        n_verts = len(vertices)
        eu, ev = _unique_mesh_edges(faces)
        tex_lab_all = _rgb_to_lab(tex_colors)

        # Accumulate barycentric-weighted vertex seeds strictly from compatible observed skin texels.
        skin_seed_w = np.zeros(n_verts, dtype=np.float64)
        skin_seed_sum = np.zeros((n_verts, 3), dtype=np.float64)
        dl = tex_lab_all[:, 0] - float(skin_lab_med[0])
        da = np.abs(tex_lab_all[:, 1] - float(skin_lab_med[1]))
        db = np.abs(tex_lab_all[:, 2] - float(skin_lab_med[2]))
        skin_lab_ok = (dl >= -10.5) & (dl <= 12.5) & (da <= 6.5) & (db <= 7.5)
        valid_skin_tex = hole_repaired_valid & skin_region_faces[face_ids] & (skin_cand if has_probs else True) & skin_lab_ok
        # Never seed neck/ear diffusion from dark submental or shadow pockets.
        if valid_skin_tex.any():
            t_tri = faces[face_ids[valid_skin_tex]]
            t_b = b[valid_skin_tex]
            t_lab = tex_lab_all[valid_skin_tex]
            for c_idx in range(3):
                w_c = t_b[:, c_idx]
                v_c = t_tri[:, c_idx]
                np.add.at(skin_seed_w, v_c, w_c)
                np.add.at(skin_seed_sum, v_c, t_lab * w_c[:, None])

        skin_vert_region = np.zeros(n_verts, dtype=bool)
        if skin_region_faces.any():
            skin_vert_region[faces[skin_region_faces].ravel()] = True
        skin_vert_seed = (skin_seed_w > 1e-4) & skin_vert_region
        skin_vert_lab_in = np.zeros((n_verts, 3), dtype=np.float32)
        skin_vert_lab_in[skin_vert_seed] = (skin_seed_sum[skin_vert_seed] / skin_seed_w[skin_vert_seed, None]).astype(
            np.float32
        )

        # Accumulate barycentric-weighted vertex seeds strictly from observed hair texels.
        scalp_seed_w = np.zeros(n_verts, dtype=np.float64)
        scalp_seed_sum = np.zeros((n_verts, 3), dtype=np.float64)
        valid_scalp_tex = (
            hole_repaired_valid
            & scalp_region_faces[face_ids]
            & (hair_cand if hair_donor_pixels >= 100 else np.ones(len(yy), dtype=bool))
        )
        if valid_scalp_tex.any():
            t_tri = faces[face_ids[valid_scalp_tex]]
            t_b = b[valid_scalp_tex]
            t_lab = tex_lab_all[valid_scalp_tex]
            for c_idx in range(3):
                w_c = t_b[:, c_idx]
                v_c = t_tri[:, c_idx]
                np.add.at(scalp_seed_w, v_c, w_c)
                np.add.at(scalp_seed_sum, v_c, t_lab * w_c[:, None])

        scalp_vert_region = np.zeros(n_verts, dtype=bool)
        if scalp_region_faces.any():
            scalp_vert_region[faces[scalp_region_faces].ravel()] = True
        scalp_vert_seed = (scalp_seed_w > 1e-4) & scalp_vert_region
        scalp_vert_lab_in = np.zeros((n_verts, 3), dtype=np.float32)
        scalp_vert_lab_in[scalp_vert_seed] = (
            scalp_seed_sum[scalp_vert_seed] / scalp_seed_w[scalp_vert_seed, None]
        ).astype(np.float32)

        diffused_skin_vlab, _ = _diffuse_region_vertices(
            n_verts, eu, ev, skin_vert_region, skin_vert_seed, skin_vert_lab_in, skin_lab_med, tau_hops=9.0, iters=48
        )
        diffused_scalp_vlab, scalp_vdist = _diffuse_region_vertices(
            n_verts, eu, ev, scalp_vert_region, scalp_vert_seed, scalp_vert_lab_in, hair_lab_med, tau_hops=24.0, iters=48
        )

        # Compute 3D world texel coordinates for barycentric smooth interpolation & organic shading.
        tex_xyz = (np.asarray(vertices, dtype=np.float32)[faces[face_ids]] * b[:, :, None]).sum(axis=1)

        synth_skin_faces = skin_region_faces[face_ids]
        synth_skin = (~hole_repaired_valid) & (~tex_protected) & synth_skin_faces
        if synth_skin.any():
            s_lab = (diffused_skin_vlab[faces[face_ids[synth_skin]]] * b[synth_skin, :, None]).sum(axis=1)
            # Bilateral 3D nape hairline feathering on upper posterior neck (removes jagged triangle edge).
            sy_skin = tex_xyz[synth_skin, 1]
            sz_skin = tex_xyz[synth_skin, 2]
            sx_skin = np.abs(tex_xyz[synth_skin, 0])
            if hair_donor_pixels >= 100:
                nape_t = np.clip((sy_skin - (-0.044)) / 0.028, 0.0, 1.0) * (sz_skin < -0.036) * (sx_skin < 0.068)
                nape_top_blend = 0.70 * (nape_t * nape_t * (3.0 - 2.0 * nape_t))
                if nape_top_blend.any():
                    h_ref = (diffused_scalp_vlab[faces[face_ids[synth_skin]]] * b[synth_skin, :, None]).sum(axis=1)
                    s_lab = (1.0 - nape_top_blend[:, None]) * s_lab + nape_top_blend[:, None] * h_ref
            # Subtle, smooth vertical shading for lower neck and open boundary falloff without fabricating anatomy.
            y_norm = np.clip((-0.07 - sy_skin) / 0.11, 0.0, 1.0)
            end_fade = np.clip((-0.145 - sy_skin) / 0.040, 0.0, 1.0) ** 2
            s_lab[:, 0] = np.clip(s_lab[:, 0] - 2.2 * y_norm - 3.5 * end_fade, 5.0, 95.0)
            tex_colors[synth_skin] = _lab_to_rgb(s_lab)
            provenance[synth_skin] = PROV_SYNTHETIC

        synth_scalp_faces = scalp_region_faces[face_ids]
        synth_scalp = (~hole_repaired_valid) & (~tex_protected) & synth_scalp_faces
        if synth_scalp.any():
            h_lab = (diffused_scalp_vlab[faces[face_ids[synth_scalp]]] * b[synth_scalp, :, None]).sum(axis=1)
            # Smooth 3D-coordinate nape feathering across the posterior hairline into neck skin.
            sy = tex_xyz[synth_scalp, 1]
            sz = tex_xyz[synth_scalp, 2]
            t_nape = np.clip((-0.016 - sy) / 0.032, 0.0, 1.0) * (sz < -0.030)
            nape_blend = 0.55 * (t_nape * t_nape * (3.0 - 2.0 * t_nape))
            if nape_blend.any():
                nape_skin = (diffused_skin_vlab[faces[face_ids[synth_scalp]]] * b[synth_scalp, :, None]).sum(axis=1)
                h_lab = (1.0 - nape_blend[:, None]) * h_lab + nape_blend[:, None] * nape_skin
            # Ramp organic shading smoothly away from observed hair border so hairline transition is seamless.
            scalp_vdist_clipped = np.clip(np.where(np.isfinite(scalp_vdist), scalp_vdist, 30.0), 0.0, 30.0)
            h_dist = (scalp_vdist_clipped[faces[face_ids[synth_scalp]]] * b[synth_scalp]).sum(axis=1)
            dist_ramp = np.clip((h_dist - 1.0) / 5.0, 0.0, 1.0)
            px, py, pz = tex_xyz[synth_scalp, 0], sy, sz
            organic = (
                0.55 * np.sin(px * 115.0 + pz * 32.0) * np.cos(py * 48.0)
                + 0.45 * np.sin(px * 175.0 - pz * 55.0 + py * 28.0)
            ) * (1.0 - nape_blend) * dist_ramp
            amp = min(3.8, max(1.6, 0.42 * hair_l_std))
            h_lab[:, 0] = np.clip(h_lab[:, 0] + amp * organic, 4.0, 92.0)
            # Directional multi-frequency strands, continuous in 3D across UV
            # seams. This is explicitly synthetic 2D scalp appearance, with
            # contrast bounded by reliable source hair statistics, not hairstyle
            # geometry or repeated photo stamps.
            angle = np.arctan2(px, pz)
            strands = np.zeros(len(px), dtype=np.float32)
            for frequency, phase in ((43, 0.7), (71, 2.2), (113, 4.1), (167, 1.3), (229, 5.2)):
                strands += np.sin(frequency * angle + 14 * py + 1.8 * np.sin(py * 33 + phase) + phase) / np.sqrt(5)
            strand_amp = min(3.5, max(1.0, 0.30 * hair_l_std))
            h_lab[:, 0] = np.clip(h_lab[:, 0] + strand_amp * strands * dist_ramp * (1 - nape_blend), 4, 92)
            tex_colors[synth_scalp] = _lab_to_rgb(h_lab)
            provenance[synth_scalp] = PROV_SYNTHETIC

        # Smooth semantic transitions on shared geometry rather than at face IDs.
        # Only synthetic pixels change; observed ear detail and the hairline stay
        # locked. Both palettes retain their surface-diffused local variation.
        vote = np.zeros(n_verts, dtype=np.float64)
        degree = np.zeros(n_verts, dtype=np.float64)
        for corner in range(3):
            np.add.at(vote, faces[:, corner], scalp_region_faces.astype(float))
            np.add.at(degree, faces[:, corner], 1)
        scalp_weight = vote / np.maximum(degree, 1)
        edge_degree = np.bincount(np.r_[eu, ev], minlength=n_verts)
        for _ in range(6):
            neighbor = np.zeros(n_verts)
            np.add.at(neighbor, eu, scalp_weight[ev])
            np.add.at(neighbor, ev, scalp_weight[eu])
            scalp_weight = 0.65 * scalp_weight + 0.35 * neighbor / np.maximum(edge_degree, 1)
        synthetic = synth_skin | synth_scalp
        transition = (scalp_weight[faces[face_ids]] * b).sum(axis=1)
        band = synthetic & (transition > 0.01) & (transition < 0.99)
        if band.any():
            skin = (diffused_skin_vlab[faces[face_ids[band]]] * b[band, :, None]).sum(axis=1)
            hair = (diffused_scalp_vlab[faces[face_ids[band]]] * b[band, :, None]).sum(axis=1)
            t = transition[band, None]
            tex_colors[band] = _lab_to_rgb((1 - t) * skin + t * hair)
    else:
        # Leave remaining unseen texels as neutral gray unobserved.
        unseen_rem = (~hole_repaired_valid) & (~tex_protected)
        provenance[unseen_rem] = PROV_PROTECTED_UNOBSERVED

    # Assemble completed atlas, locking all originally observed texels byte-for-byte!
    completed_atlas = np.full((size, size, 3), 128, np.uint8)
    completed_u8 = np.clip(np.rint(tex_colors), 0, 255).astype(np.uint8)
    completed_u8[sourced] = observed_rgb[sourced]
    completed_atlas[yy, xx] = completed_u8
    completed_atlas = _pad_reserved_tiles(completed_atlas, faces, uv, export_faces, ids)

    prov_map = np.full((size, size), PROV_UNUSED, dtype=np.uint8)
    prov_map[yy, xx] = provenance
    prov_vis = PROV_PALETTE[prov_map]

    n_occ = max(len(yy), 1)
    obs_cnt = int(np.count_nonzero(provenance == PROV_OBSERVED))
    alt_cnt = int(np.count_nonzero(provenance == PROV_ALTERNATE_VIEW))
    syn_cnt = int(np.count_nonzero(provenance == PROV_SYNTHETIC))
    unobs_cnt = int(np.count_nonzero(provenance == PROV_PROTECTED_UNOBSERVED))

    region_cov = {}
    for rid, rname in enumerate(SURFACE_REGION_NAMES):
        rm = tex_region == rid
        r_occ = int(np.count_nonzero(rm))
        if r_occ == 0:
            region_cov[rname] = dict(observed=0.0, alternate_view=0.0, synthetic=0.0, unobserved=0.0)
        else:
            region_cov[rname] = dict(
                observed=round(float(np.count_nonzero(rm & (provenance == PROV_OBSERVED)) / r_occ), 4),
                alternate_view=round(float(np.count_nonzero(rm & (provenance == PROV_ALTERNATE_VIEW)) / r_occ), 4),
                synthetic=round(float(np.count_nonzero(rm & (provenance == PROV_SYNTHETIC)) / r_occ), 4),
                unobserved=round(float(np.count_nonzero(rm & (provenance == PROV_PROTECTED_UNOBSERVED)) / r_occ), 4),
            )

    summary = dict(
        enabled=bool(enable_synthetic_completion),
        synthetic_texture=bool(syn_cnt > 0),
        texture_provenance=(
            "observed_plus_alternate_view_plus_region_aware_synthetic_v1"
            if enable_synthetic_completion
            else "observed_plus_alternate_view_hole_repair_v1"
        ),
        observed_texels=obs_cnt,
        alternate_view_texels=alt_cnt,
        synthetic_texels=syn_cnt,
        unobserved_texels=unobs_cnt,
        observed_fraction=round(obs_cnt / n_occ, 4),
        alternate_view_fraction=round(alt_cnt / n_occ, 4),
        synthetic_fraction=round(syn_cnt / n_occ, 4),
        unobserved_fraction=round(unobs_cnt / n_occ, 4),
        alternate_view_contributions=alt_view_counts,
        lab_offsets={k: [round(float(x), 2) for x in v] for k, v in lab_offsets.items()},
        skin_donor_pixels=skin_donor_pixels,
        skin_donor_status=skin_donor_status,
        hair_donor_pixels=hair_donor_pixels,
        hair_donor_status=hair_donor_status,
        region_breakdown=region_cov,
        diagnostic_classes=diag_stats,
    )
    return dict(
        completed_atlas=completed_atlas,
        provenance_image=prov_vis,
        provenance_map=prov_map,
        coverage_image=diag_vis,
        diagnostic_image=diag_vis,
        diagnostic_class_map=class_map,
        summary=summary,
    )
