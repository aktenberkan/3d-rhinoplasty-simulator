"""FLAME pipeline: three photos -> personal FLAME head (Pixel3DMM) -> photo texture -> nose masks.

Follows the hackathon's suggested structure (docs PDF section 8.1):
  1. MediaPipe landmarks per photo; pose/quality checks (``ai.view_validation``)
  2. geometry from several photos: joint multi-view FLAME fit (Pixel3DMM normal/UV priors)
  3. fixed-topology template: FLAME 2023 Open (CC-BY-4.0), nose regions defined once on it
  4. photos projected into the FLAME UV map and blended by visibility (``ai.texture_projection``)
Output contract is the same as the FaceVerse adapter (``{'model','artifacts'}``), so the API,
validator and web app are unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np

from ai.flame_assets import (
    FLAME_TO_EXPORT,
    MASKS_PKL,
    N_VERTS,
    PIXEL3DMM_DIR,
    TEMPLATE_OBJ,
    fvd_like,
    topology,
)
from ai.flame_tracking import PIXEL3DMM_ROOT, TRACK_GLOBAL_ITERS, TRACK_ITERS, track
from ai.landmarks import LANDMARKER_TASK, Landmarker, profile_box
from ai.mesh_export import export_glb, split_uv_seams
from ai.nose_masks import MASK_NAMES, MP_NOSE, build_masks, nose_gate, snap_centerline
from ai.texture_projection import bake_texture, uv_texel_map
from ai.view_validation import REQUIRED_VIEWS, ViewPolicy, ViewValidationError, check_view, face_sharpness
from services.api.adapter import AdapterUnavailable

TEX_RES = int(os.environ.get("RHINO_TEX_RES", "3072"))
HAIR_MODE = os.environ.get("RHINO_HAIR_MODE", "scalp_texture")
if HAIR_MODE not in ("scalp_texture", "shell"):
    raise ValueError("RHINO_HAIR_MODE must be scalp_texture or shell")
if TEX_RES not in (1024, 2048, 3072, 4096):
    raise ValueError("RHINO_TEX_RES must be 1024, 2048, 3072 or 4096")
CACHE_DIR = Path(__file__).resolve().parents[1] / "models/cache"
# FLAME is a metric head model (metres) and the export is x FLAME_TO_EXPORT, so 1 unit ~ 1 mm. The head's
# absolute size comes from FLAME's shape fit to photos (no reference object): an estimate, not a measurement.
SCALE = {
    "unit": "mm_estimated",
    "mm_to_world": FLAME_TO_EXPORT / 1000.0,
    "source": "other",
    "notes": "FLAME metric model: export units = FLAME metres x 1000; head size estimated by the shape fit, not calibrated",
}
FLAME_PKL = Path(os.environ.get("PIXEL3DMM_FLAME_PKL", PIXEL3DMM_ROOT / "flame/FLAME2023Open/flame2023_Open.pkl"))
CKPTS = (PIXEL3DMM_DIR / "pretrained_weights/normals.ckpt", PIXEL3DMM_DIR / "pretrained_weights/uv.ckpt")
KEEP_WORK = os.environ.get("RHINO_FLAME_KEEP_WORK") == "1"  # keep Pixel3DMM intermediates (private QA)
MAX_PHOTO_SIDE = int(os.environ.get("RHINO_MAX_PHOTO_SIDE", "3072"))
FRONT_PRIORITY = float(os.environ.get("RHINO_FRONT_PRIORITY", "0.85"))  # side photos yield where the front sees well
EXTEND_FILL_PX = float(os.environ.get("RHINO_EXTEND_FILL_PX", "120"))  # photo colour fades into the scalp fill (no seam)
NOSE_PROJ_ALPHA = float(os.environ.get("RHINO_NOSE_PROJ_ALPHA", "0"))  # OFF by default: see PROJECT_LOG (shape, not projection, is wrong)
REFINE_PROFILE = os.environ.get("RHINO_PROFILE_REFINEMENT", "1") == "1"  # bounded nose-depth fit from one supplied profile
USE_PROFILES = os.environ.get("RHINO_FLAME_PROFILES", "0") == "1"  # EXPERIMENT: profiles join the fit (mixed results)
HEAD_SKIN_SEG = os.environ.get("RHINO_HEAD_SKIN_SEG", "0") == "1"  # head texture: face-skin pixels only (beards lost)

_landmarker: Optional[Landmarker] = None
_segmenter = None
_hashes: dict = {}


def _get_landmarker() -> Landmarker:
    global _landmarker
    if _landmarker is None:
        try:
            _landmarker = Landmarker()
        except FileNotFoundError as e:
            raise AdapterUnavailable("checkpoint_missing") from e
    return _landmarker


def _get_segmenter():
    """Selfie Multiclass (Apache-2.0) for hair colour on the scalp; None if the file is absent."""
    global _segmenter
    if _segmenter is None:
        from ai.segmentation import SEGMENTER_MODEL, SelfieMulticlassSegmenter

        if not Path(SEGMENTER_MODEL).exists():
            return None
        _segmenter = SelfieMulticlassSegmenter()
    return _segmenter


def _sha256(p: Path) -> str:
    if p.name not in _hashes:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        _hashes[p.name] = h.hexdigest()
    return _hashes[p.name]


def _check_ready():
    for p in (FLAME_PKL, TEMPLATE_OBJ, MASKS_PKL, LANDMARKER_TASK, *CKPTS, PIXEL3DMM_ROOT / "env.sh"):
        if not Path(p).exists():
            raise AdapterUnavailable("checkpoint_missing")


def _regions(topo):
    n = N_VERTS
    sel = lambda *names: np.isin(np.arange(n), np.concatenate([topo.masks[k] for k in names]))  # noqa: E731
    neck = sel("neck", "boundary")
    face = sel("face", "nose", "lips", "eye_region", "forehead", "left_eyeball", "right_eyeball")
    ears = sel("left_ear", "right_ear")
    return ~neck, ~face & ~ears & ~neck


def _cap_size(img: np.ndarray) -> np.ndarray:
    """Phone photos (12 MP) are scaled to MAX_PHOTO_SIDE: same detail for a 2048 px atlas,
    several times less work for landmarks, segmentation and texture baking."""
    import cv2

    h, w = img.shape[:2]
    s = MAX_PHOTO_SIDE / max(h, w)
    return img if s >= 1 else cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def _skin_seg(probs):
    """Face-skin weighting per view: off for the front (keeps beards/brows), on for the 45s,
    where the landmark hull reaches the temples and would pick up side hair (dark patches)."""
    if probs is None:
        return None
    return list(probs) if HEAD_SKIN_SEG else [None] + list(probs[1:])


def _skin_and_hair_colour(img, lms, probs):
    import cv2

    hull = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.round(lms).astype(np.int32)), 1)
    skin = np.median(img[hull > 0], 0) / 255.0
    hair = None
    if probs is not None:
        h = probs[..., 1] > 0.7
        head = probs[..., [1, 2, 3]].sum(-1) > 0.5
        if head.sum() and h.sum() / head.sum() >= 0.15:
            hair = np.median(img[h], 0) / 255.0
    return skin, hair


def _refine_supplied_profile(res, topo, paths, policy, view_checks):
    """Use one validated profile after the three-view fit; other profiles remain unused.

    Texture stays attached to its original tracked surface correspondences. The change
    is limited to nose depth; the hair shell and tracker cameras remain unchanged.
    """
    from ai.faceverse_adapter import load_rgb
    from ai.profile_fit import image_profile
    from ai.profile_refinement import landmark_indices, refine_profile

    if not paths:
        return res.canonical, {"status": "off", "reason": "no_refinement_profile"}
    seg = _get_segmenter()
    if seg is None:
        return res.canonical, {"status": "skipped", "reason": "segmenter_unavailable"}
    kp = landmark_indices(topo)
    front = next(v for v in res.views if v.name == "front")
    xy, _ = front.camera.project(res.canonical)
    s0 = np.linalg.norm(xy[kp[9]] - xy[kp[152]]) / np.linalg.norm(
        res.canonical[kp[9], :2] - res.canonical[kp[152], :2])
    attempts = {}
    for name in ("left_profile", "right_profile"):
        if name not in paths:
            continue
        img = _cap_size(load_rgb(paths[name]))
        count, pts, yaw = _get_landmarker().detect(img)
        probs = seg.probabilities(img)
        box = pts if count == 1 else profile_box(probs)
        issues = []
        if count > 1 or box is None:
            issues.append("expected one usable profile")
        else:
            sharp, face_px = face_sharpness(img, box), float(np.ptp(box[:, 0]))
            if count == 1:
                issues = check_view(name, yaw, sharp, face_px, policy)
            else:
                if sharp < policy.min_sharpness:
                    issues.append("profile too blurry")
                if face_px < policy.min_face_px:
                    issues.append("profile too small")
        view_checks[name] = {"status": "rejected" if issues else "ok", "problems": issues,
                             "yaw_deg": None if yaw is None else float(yaw), "role": "nose_refinement"}
        if issues:
            attempts[name] = "; ".join(issues)
            continue
        edge = image_profile(probs, nose_left=name == "left_profile")
        vertices, info = refine_profile(res.canonical, topo, edge, s0)
        # Full sampling grids belong to QA results, not runtime metadata.
        if "placement" in info:
            info["placement"] = {k: v for k, v in info["placement"].items() if k not in ("sample_y", "nose_mask")}
        info["view"] = name
        if info["status"] == "applied":
            info["unused_profiles"] = [k for k in paths if k != name]
            info["rejected_profiles"] = attempts
            return vertices, info
        attempts[name] = info["reason"]
    return res.canonical, {"status": "skipped", "reason": "no_usable_improving_profile", "attempts": attempts}


def reconstruct_subject(front_path: str, right_45_path: str, left_45_path: str,
                        right_profile_path: Optional[str] = None, left_profile_path: Optional[str] = None,
                        video_path: Optional[str] = None, output_dir: Optional[str] = None,
                        policy: Optional[ViewPolicy] = None, hair_mesh: bool = False) -> dict:
    """Hair defaults to texture on the head. The retained shell path requires
    RHINO_HAIR_MODE=shell and hair_mesh=True; no shell is exported in scalp_texture mode."""
    import cv2
    import trimesh

    from ai.faceverse_adapter import load_rgb
    from geometry.export import load_editable_glb
    from geometry.nose_regions import RegionMasks, mesh_identity

    if output_dir is None:
        raise ValueError("output_dir is required")
    _check_ready()
    t_all = time.perf_counter()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    timings, log, skipped, view_checks, problems = {}, [], {}, {}, {}
    policy = policy or ViewPolicy()

    # --- 1. photos: landmarks + checks -----------------------------------------------
    t = time.perf_counter()
    lm = _get_landmarker()
    images, lms, profile_paths = {}, {}, {}
    for name, path in (("front", front_path), ("right_45", right_45_path), ("left_45", left_45_path),
                       ("right_profile", right_profile_path), ("left_profile", left_profile_path)):
        if path is None:
            continue
        if name.endswith("_profile") and not USE_PROFILES:
            if REFINE_PROFILE:
                profile_paths[name] = path
            else:
                skipped[name] = "profile geometry disabled"
            continue
        img = _cap_size(load_rgb(path))
        n_faces, pts, yaw = lm.detect(img)
        if n_faces == 0 and name.endswith("_profile") and USE_PROFILES:
            # true profile: MediaPipe sees no face; crop box from face-skin segmentation instead
            seg = _get_segmenter()
            box = profile_box(seg.probabilities(img)) if seg is not None else None
            if box is not None:
                sharp = face_sharpness(img, box)
                issues = [] if sharp >= policy.min_sharpness else [f"too blurry (sharpness {sharp:.1f})"]
                view_checks[name] = {"status": "rejected" if issues else "ok", "yaw_deg": None,
                                     "sharpness": round(sharp, 1), "face_px": round(float(np.ptp(box[:, 0]))),
                                     "problems": issues, "box_from": "segmentation"}
                log.append(f"{name}: profile (no MediaPipe face), box from segmentation, sharpness {sharp:.0f}"
                           + (f" -> REJECTED: {'; '.join(issues)}" if issues else ""))
                if issues:
                    problems[name] = issues
                    continue
                images[name], lms[name] = img, box
                continue
        if n_faces != 1:
            problems[name] = [f"expected exactly 1 face, found {n_faces}"]
            view_checks[name] = {"status": "rejected", "problems": problems[name]}
            continue
        face_px, sharp = float(np.ptp(pts[:, 0])), face_sharpness(img, pts)
        issues = check_view(name, yaw, sharp, face_px, policy)
        view_checks[name] = {"status": "rejected" if issues else "ok", "yaw_deg": round(yaw, 1),
                             "sharpness": round(sharp, 1), "face_px": round(face_px), "problems": issues}
        log.append(f"{name}: yaw {yaw:+.1f} deg (MediaPipe), sharpness {sharp:.0f}, face {face_px:.0f} px"
                   + (f" -> REJECTED: {'; '.join(issues)}" if issues else ""))
        if issues:
            problems[name] = issues
            continue
        images[name], lms[name] = img, pts
    bad = {k: v for k, v in problems.items() if k in REQUIRED_VIEWS}
    if bad:
        raise ViewValidationError(bad)
    for k, v in problems.items():
        skipped[k] = "; ".join(v)
    if video_path:
        skipped["video"] = "provided, not used by this pipeline version"
    timings["views_ms"] = (time.perf_counter() - t) * 1000

    # --- 2. multi-view FLAME fit -----------------------------------------------------
    work = out / "_pixel3dmm"
    if work.exists():
        shutil.rmtree(work)
    res = track(images, lms, work)
    timings.update(res.timings_ms)
    topo = topology()
    log.append(f"geometry: joint FLAME 2023 Open fit over {list(images)} (Pixel3DMM, "
               f"{TRACK_ITERS}+{TRACK_GLOBAL_ITERS} iterations)")

    # --- 3. texture --------------------------------------------------------------------
    t = time.perf_counter()
    tri_id, bary = uv_texel_map(topo.uv, topo.tri_uv, TEX_RES, cache=CACHE_DIR / f"flame_uvmap_{TEX_RES}.npz")
    photo_reg, _ = _regions(topo)
    seg = _get_segmenter()
    probs = [seg.probabilities(images[v.name]) for v in res.views] if seg is not None else None
    prof = [v.name.endswith("_profile") and lms[v.name].shape[0] == 2 for v in res.views]  # box, no landmarks
    fits = [SimpleNamespace(name=v.name, image_rgb=images[v.name], lms2d=None if p else lms[v.name],
                            vs_proj=v.proj, normals_cam=v.normals_cam) for v, p in zip(res.views, prof)]
    extra = None
    if probs is not None and any(prof):  # profiles: face-skin pixels instead of the landmark hull
        from ai.hair_shell import _soft

        extra = [_soft(pr[..., 3]) if p else None for pr, p in zip(probs, prof)]
    skin, hair = _skin_and_hair_colour(images["front"], lms["front"], probs[0] if probs else None)
    # head = skin only: hair is its own mesh (hair.glb), so no hair pixels on the scalp (no dark patches)
    fallback = np.tile(skin, (N_VERTS, 1))
    tex, gen, stats = bake_texture(fits, topo.faces, tri_id, bary, fallback, photo_reg,
                                   seg_probs=_skin_seg(probs), extra_photo_masks=extra,
                                   front_priority=FRONT_PRIORITY, extend_fill_px=EXTEND_FILL_PX)
    scalp_info = None
    if HAIR_MODE == "scalp_texture":
        from ai.scalp_texture import composite_scalp

        tex, gen, scalp_info = composite_scalp(topo, res.canonical, res.views, images, probs, tex, gen, hair)
        log.append(f"hair texture: {scalp_info['status']}; no separate geometry")
    occ = tri_id >= 0
    photo_frac = float((~gen[occ]).mean())
    timings["texture_ms"] = (time.perf_counter() - t) * 1000
    log.append(f"texture: {photo_frac:.1%} of texels from photos; per view {stats['per_view']}; "
               f"unseen: skin colour from the front photo (flagged)")

    # --- 4. mesh, centerline, export ----------------------------------------------------
    t = time.perf_counter()
    refined, profile_info = _refine_supplied_profile(res, topo, profile_paths, policy, view_checks)
    if profile_info.get("status") == "applied":
        log.append(f"profile refinement: {profile_info['view']}, max {profile_info['max_displacement_mm']:.2f} mm")
    elif profile_paths:
        for name in profile_paths:
            skipped[name] = profile_info.get("reason", "not used for refinement")
    timings["profile_refinement_ms"] = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    pos = refined * FLAME_TO_EXPORT
    offset = pos[topo.landmarks["pronasale"]] * [1, 0, 0] + [0, pos[:, 1].mean(), 0]  # x: centre on nose
    pos = pos - offset
    fvd = fvd_like(topo)
    gate = nose_gate(fvd, pos)
    pos, cx, shift, centre = snap_centerline(fvd, pos, gate)
    log.append(f"centerline: {len(centre)} nose-area centerline vertices snapped to x={cx:.4f} (max shift {shift:.3f})")
    nose_proj = None
    if NOSE_PROJ_ALPHA > 0:  # side views: pull the nose projection towards the photo average
        from ai.nose_projection import calibrate

        w0, p0, _ = build_masks(fvd, pos, N_VERTS, gate, cx)
        vh0, th0 = mesh_identity(pos, topo.faces)
        rm0 = RegionMasks(pos, topo.faces, w0, pivot=pos[topo.landmarks["subnasale"]], centerline_x=cx,
                          vertex_order_hash=vh0, topology_id=th0, width_pairs=p0)
        pos, nose_proj = calibrate(pos, topo, rm0, alpha=NOSE_PROJ_ALPHA)
        nose_proj["alpha"] = NOSE_PROJ_ALPHA
        log.append(f"nose projection: ratio {nose_proj['ratio_before']} -> {nose_proj['ratio_after']} "
                   f"(tip {nose_proj['tip_projection_mm']:+.2f} mm, alpha {NOSE_PROJ_ALPHA})")
    tri, uv, seam = split_uv_seams(topo.faces, topo.tri_uv, topo.uv, N_VERTS)
    welded = trimesh.Trimesh(pos, topo.faces, process=False, validate=False)
    wn = np.asarray(welded.vertex_normals)
    vertices = np.concatenate([pos, pos[seam]])
    normals = np.concatenate([wn, wn[seam]])
    export_glb(vertices, tri, uv, normals, tex, str(out / "original.glb"))
    _, mesh = load_editable_glb(out / "original.glb")
    V, Fc = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
    if not np.array_equal(Fc, tri) or len(V) != len(vertices):
        raise RuntimeError("GLB reload changed indexing")
    vertex_order_hash, topology_id = mesh_identity(V, Fc)
    timings["glb_export_ms"] = (time.perf_counter() - t) * 1000

    # --- 4b. hair as its own mesh ------------------------------------------------------
    hair_info = None
    if probs is not None and hair_mesh and HAIR_MODE == "shell":
        t = time.perf_counter()
        from ai.hair_shell import bake_hair, export_hair_glb, fit_shell

        cams = [v.camera for v in res.views]
        shell = fit_shell(topo, res.canonical, cams, probs, log=log)
        hair_rgb = hair if hair is not None else skin
        rgba, huv, htri, hseam, hfrac = bake_hair(topo, res.canonical, shell, cams,
                                                   [images[v.name] for v in res.views], probs,
                                                   hair_rgb, has_hair=hair is not None)
        hv = shell.vertices * FLAME_TO_EXPORT - offset
        hv = np.concatenate([hv, hv[hseam]])
        export_hair_glb(hv, htri, huv, rgba, str(out / "hair.glb"))
        hair_info = dict(shell.info, photo_fraction=round(hfrac, 4), has_hair=hair is not None,
                         alpha_coverage=round(float((rgba[..., 3] > 127).mean()), 4))
        timings["hair_ms"] = (time.perf_counter() - t) * 1000

    # --- 5. masks + landmarks on the reloaded buffers -------------------------------------
    weights, pairs, notes = build_masks(fvd, V, len(V), gate, cx)
    seam_src = np.asarray(seam, np.int64)
    for k in MASK_NAMES:  # seam copies must move with their source vertex
        weights[k][N_VERTS:] = weights[k][seam_src]
    if any(weights[k][N_VERTS:].any() for k in MASK_NAMES):
        notes.append("UV seam copies inside the nose masks carry their source weights")
    lmv = topo.landmarks
    pivot = V[lmv["subnasale"]].tolist()
    RegionMasks(V, Fc, weights, pivot=pivot, centerline_x=cx, vertex_order_hash=vertex_order_hash,
                topology_id=topology_id, width_pairs=pairs)
    log += [f"masks: {m}" for m in notes]
    np.savez(out / "nose_regions.npz", **{k: weights[k] for k in MASK_NAMES})
    (out / "nose_regions.json").write_text(json.dumps({
        "coordinate_system": "RH_Y_UP_Z_FORWARD", "vertex_order_hash": vertex_order_hash,
        "topology_id": topology_id, "pivot": pivot, "pivot_landmark": "subnasale", "centerline_x": cx,
        "width_pairs": pairs.tolist(), "width_pairs_source": "FLAME template exact mirror map",
        "mask_support_vertices": {k: int((weights[k] > 0).sum()) for k in MASK_NAMES}}))
    (out / "landmarks.json").write_text(json.dumps({
        "coordinate_system": "RH_Y_UP_Z_FORWARD",
        "landmarks": {k: {"vertex_index": int(i), "xyz": V[i].tolist(), "mediapipe_index": MP_NOSE[k]}
                      for k, i in lmv.items()},
        "source": "FLAME template vertices picked on the symmetric template profile"}))
    cv2.imwrite(str(out / "albedo.png"), tex[:, :, ::-1])
    cv2.imwrite(str(out / "texture_generated_mask.png"), (gen * 255).astype(np.uint8))  # private QA

    if not KEEP_WORK:
        shutil.rmtree(work, ignore_errors=True)  # cropped photos live there: do not keep them
    timings["total_backend_ms"] = (time.perf_counter() - t_all) * 1000
    timings = {k: round(float(v), 1) for k, v in timings.items()}
    try:
        commit = subprocess.check_output(["git", "-C", str(PIXEL3DMM_DIR), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = None
    files = {p.name: _sha256(p) for p in (FLAME_PKL, *CKPTS, LANDMARKER_TASK)}
    meta = {
        "subject_id": out.name,
        "model_name": "FLAME 2023 Open + Pixel3DMM tracking",
        "model_repo": "https://github.com/SimonGiebenhain/pixel3dmm",
        "model_repo_commit": commit,
        "weights_file": FLAME_PKL.name,
        "weights_sha256": files[FLAME_PKL.name],
        "model_files_sha256": files,
        "license_status": "FLAME 2023 Open CC-BY-4.0; Pixel3DMM code+weights CC BY-NC 4.0 (non-commercial, declared)",
        "coordinate_system": "RH_Y_UP_Z_FORWARD",
        "source_views": list(images) + list(profile_paths),
        "skipped_views": skipped,
        "view_checks": view_checks,
        "geometry_source": "flame_multiview_fit",
        "geometry_views": list(images) + ([profile_info["view"]] if profile_info.get("status") == "applied" else []),
        "profile_refinement": profile_info,
        "texture_views": list(images),
        "texture_source": "projected_user_photos",
        "texture_photo_fraction": round(photo_frac, 4),
        "texture_stats": {"per_view_texels": stats["per_view"], "rejected_by_face_mask": stats["rejected"],
                          "hair_segmentation": seg is not None, "eyes": "projected from photos"},
        "texture_fill": "front-photo skin median, flagged in texture_generated_mask.png",
        "hair": scalp_info or hair_info or {"status": "not requested" if not hair_mesh else "not generated (no segmenter)"},
        "vertex_segments": {"head": {"start": 0, "end": int(len(V)), "flame_count": N_VERTS,
                                     "seam_copies": int(len(seam))}},
        "seam_copies": [[N_VERTS + k, int(s)] for k, s in enumerate(seam)],
        "nose_projection_calibration": nose_proj or {"status": "off"},
        "scale": dict(SCALE),
        "units_note": "FLAME metres x 1000 (millimetre-sized), not calibrated",
        "timings": timings,
        "log": log,
    }
    (out / "reconstruction_metadata.json").write_text(json.dumps(meta, indent=1))
    (out / "timings.json").write_text(json.dumps(timings, indent=1))
    model = {
        "schema_version": "1.0",
        "model_id": f"flame-{vertex_order_hash[:12]}",
        "subject_id": out.name,
        "coordinate_system": "RH_Y_UP_Z_FORWARD",
        "mesh": {"url": "original.glb", "format": "glb", "vertex_count": int(len(V)), "face_count": int(len(Fc)),
                 "topology_id": topology_id, "vertex_order_hash": vertex_order_hash},
        "texture": {"url": "albedo.png", "source": "projected_user_photos", "uv_available": True},
        "landmarks": {"url": "landmarks.json", "coordinate_space": "mesh"},
        "scale": dict(SCALE),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pipeline": {"name": "flame_pixel3dmm_photo_projection", "geometry_source": "flame_multiview_fit",
                     "multiview_fusion": "off"},
    }
    artifacts = {"baseline_glb": "original.glb", "metadata": "reconstruction_metadata.json",
                 "landmarks": "landmarks.json", "nose_regions": "nose_regions.json",
                 "masks": "nose_regions.npz", "texture": "albedo.png"}
    if hair_info is not None:
        artifacts["hair_glb"] = "hair.glb"
    return {"model": model, "artifacts": artifacts}


class FlameAdapter:
    """Inject with ``create_app(adapter=FlameAdapter())``."""

    def __init__(self, policy: Optional[ViewPolicy] = None):
        self.policy = policy

    def reconstruct_subject(self, front_path, right_45_path, left_45_path, right_profile_path=None,
                            left_profile_path=None, video_path=None, output_dir=None, hair_mesh=False) -> dict:
        return reconstruct_subject(front_path, right_45_path, left_45_path, right_profile_path,
                                   left_profile_path, video_path, output_dir, policy=self.policy,
                                   hair_mesh=hair_mesh)

    def warmup(self) -> None:
        from ai.flame_tracking import USE_WORKER, WORKER

        _check_ready()
        _get_landmarker()
        topology()
        if USE_WORKER:
            WORKER.start()
