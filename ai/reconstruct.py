"""Photos -> textured, editable single-primitive GLB + contract artifacts.

Implements the Person 3 side of docs/ai-backend-handoff.md:

    FaceVerseAdapter().reconstruct_subject(front_path, right_45_path, left_45_path,
        right_profile_path=None, left_profile_path=None, video_path=None, output_dir=None)
    -> {"model": <model.schema.json instance>, "artifacts": {key: flat filename}}

Stage honesty: geometry comes from the FRONT view fit by default; every view
that passes validation contributes photo texture only. Identity fusion exists
only as an opt-in experiment (``RHINO_MULTIVIEW_FUSION``, default off); the
metadata says which (``multiview_fusion``, ``geometry_views``, ``texture_views``).
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from ai.faceverse_adapter import (
    FACEVERSE_DIR,
    FACEVERSE_NPY,
    FACEVERSE_PTH,
    LANDMARKER_TASK,
    FaceCountError,
    FaceVerseRunner,
    load_rgb,
)
from ai.head_fit import N_HEAD, FaceVerseCam, HeadSilhouetteFitter, ProfileCam, head_fit_mode, head_mask
from ai.mesh_export import ATLAS_CELLS, build_atlas, build_mesh, export_glb
from ai.multiview import LandmarkFitter, coeffs_with_id, fuse_identity, fusion_mode
from ai.multiview_fit import FitConfig, MultiViewShapeFitter, geometry_fit_mode
from ai.nose_masks import MASK_NAMES, MP_NOSE, build_masks, landmark_vertices, nose_gate, snap_centerline
from ai.profile_fit import CHIN, GLABELLA, ProfileLoss, align, image_profile
from ai.segmentation import LABELS, segmentation_mode
from ai.texture_projection import bake_texture, photo_region, uv_texel_map
from ai.view_validation import (
    REQUIRED_VIEWS,
    ViewPolicy,
    ViewValidationError,
    check_view,
    coeff_layout,
    face_sharpness,
    yaw_deg,
)
from services.api.adapter import AdapterUnavailable

TEX_RES = 2048
CACHE_DIR = Path(__file__).resolve().parents[1] / "models/cache"
SCALE = {"unit": "mm_estimated", "mm_to_world": None, "source": "pending_calibration"}

_runner: Optional[FaceVerseRunner] = None


def get_runner() -> FaceVerseRunner:
    global _runner
    if _runner is None:
        try:
            import torch

            if not torch.cuda.is_available():
                raise AdapterUnavailable("cuda_unavailable")
            _runner = FaceVerseRunner()
        except FileNotFoundError as e:
            raise AdapterUnavailable("checkpoint_missing") from e
    return _runner


def _sha256(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_segmenter = None


def get_segmenter():
    """EXPERIMENTAL Selfie Multiclass segmenter, loaded once. Missing file -> AdapterUnavailable
    (never a silent fall back to the unmasked or hull-only texture)."""
    global _segmenter
    if _segmenter is None:
        from ai.segmentation import SelfieMulticlassSegmenter

        try:
            _segmenter = SelfieMulticlassSegmenter()
        except FileNotFoundError as e:
            raise AdapterUnavailable("checkpoint_missing") from e
    return _segmenter


_WEIGHT_HASHES: dict = {}


def weight_hashes() -> dict:
    if not _WEIGHT_HASHES:
        _WEIGHT_HASHES.update({p.name: _sha256(p) for p in (FACEVERSE_PTH, FACEVERSE_NPY, LANDMARKER_TASK)})
    return _WEIGHT_HASHES


PROFILE_MAX_RMS_PCT = 5.0  # silhouette that cannot be aligned better than this is not a usable profile


def _profile_terms(runner, fitter, front, coeffs, profile_imgs, log):
    """EXPERIMENTAL: one ProfileLoss per profile photo whose person silhouette aligns with the
    current shape. Nose direction is not trusted from the slot name: both are tried."""
    import torch

    info = {}
    try:
        segm = get_segmenter()
    except AdapterUnavailable:
        for k in profile_imgs:
            info[k] = "not used: segmentation model file missing (RHINO_SEGMENTER_MODEL)"
        log.append("geometry: profile silhouettes NOT used (segmentation model missing)")
        return {}, info
    kp = np.asarray(runner.fvd["keypoints_mediapipe"]).reshape(-1)
    L = fitter.L
    c = torch.tensor(np.asarray(coeffs, np.float32)[None], device=runner.device)
    with torch.no_grad():
        vs = fitter.shape(c[:, L["id"]], c[:, L["exp"]], c[:, L["eyes"]])[0].cpu().numpy()
    s0 = (np.linalg.norm(front.lms2d[GLABELLA] - front.lms2d[CHIN])
          / np.linalg.norm(vs[kp[GLABELLA], :2] - vs[kp[CHIN], :2]))
    terms = {}
    for name, img in profile_imgs.items():
        probs = segm.probabilities(img)
        cands = []
        for nose_left in (True, False):
            g = image_profile(probs, nose_left)
            al = align(vs, g, s0, kp, np.asarray(runner.fvd["tri"]))
            if al is not None:
                cands.append((al["all"], nose_left, g, al))
        if not cands:
            info[name] = "not used: no person silhouette found"
            continue
        err, nose_left, g, al = min(cands, key=lambda x: x[0])
        if err > PROFILE_MAX_RMS_PCT:
            info[name] = f"not used: silhouette does not align ({err:.1f}% > {PROFILE_MAX_RMS_PCT}%)"
            continue
        terms[name] = ProfileLoss(g, al, kp)
        terms[name].nose_left, terms[name].probs = nose_left, probs  # reused by the head fit
        info[name] = {"used": True, "nose_points": "left" if nose_left else "right",
                      "initial_rms_pct": round(err, 3), "pitch_deg": al["pitch"], "yaw_offset_deg": al["yaw_off"]}
        log.append(f"geometry: {name} silhouette used (initial profile gap {err:.2f}% of face height)")
    for k, v in info.items():
        if isinstance(v, str):
            log.append(f"geometry: {k} {v}")
    return terms, info


def _hair_mask_soft(probs: np.ndarray, erode_frac: float = 0.006, classes=(1,)) -> np.ndarray:
    """Hair-only photo mask for colouring the fitted scalp, pulled in slightly from the outline
    so texels on the edge do not pick up background. Skin is left out: the scalp shell never
    lines up exactly with a photo's ears/neck/face, and skin there showed as light patches
    behind the ears and, from profile photos, as ghost ears and lips. The FRONT photo also
    gives face skin (``classes=(1, 3)``): it is the only view of the upper forehead between the
    landmark hull and the hairline."""
    import cv2

    m = (probs[..., list(classes)].sum(-1) > 0.5).astype(np.uint8)
    r = max(1, int(round(erode_frac * max(m.shape))))
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), r)


def _with_scalp(runner, fits, disp, layout):
    """ViewFits re-projected with the fitted scalp displacement added to EACH VIEW'S OWN network
    mesh and pose. The face keeps that per-view mesh, which follows its own photo's jaw/cheek
    outline: projecting one shared shape into a 45-degree photo misplaced the jaw by a few pixels
    and painted the photo's jaw shadow onto the cheek as a dark seam."""
    import dataclasses

    import torch

    fvr = runner.fvr
    out = []
    with torch.no_grad():
        for f in fits:
            V = np.array(f.vs_canonical, np.float32, copy=True)
            V[:N_HEAD] += disp
            V = torch.as_tensor(V, device=runner.device)
            n = fvr.compute_norm(V[None], fvr.tri, fvr.point_buf)[0]
            cam = FaceVerseCam(fvr, f.coeffs[layout["angles"]], f.coeffs[layout["trans"]], f.bbox)
            P, depth = cam.project(V)
            vs_proj = torch.cat([P, depth[:, None]], 1).cpu().numpy()
            out.append(dataclasses.replace(f, vs_proj=vs_proj, normals_cam=(n @ cam.rot[0]).cpu().numpy()))
    return out


def _profile_texture_views(runner, terms, profile_imgs, geom_vs):
    """ViewFit-like entries for silhouette-placed profiles (scaled orthographic camera from
    ai.profile_fit.align). No landmarks: only their head+hair mask admits photo colour."""
    import torch

    from ai.faceverse_adapter import ViewFit

    V = torch.as_tensor(np.asarray(geom_vs, np.float32), device=runner.device)
    fvr = runner.fvr
    fits, masks = [], []
    with torch.no_grad():
        n = fvr.compute_norm(V[None], fvr.tri, fvr.point_buf)[0]
        for name, term in terms.items():
            cam = ProfileCam(term.al, term.nose_left, runner.device)
            P, depth = cam.project(V)
            nr = n @ cam.R.T
            sign = cam.sign
            # camera looks along sign * x' (see ProfileCam): put that axis in z, facing = z < 0
            ncam = torch.stack([nr[:, 2], nr[:, 1], sign * nr[:, 0]], 1)
            img = profile_imgs[name]
            fits.append(ViewFit(name=name, image_rgb=img, lms2d=None, coeffs=None, bbox=None, vs_canonical=None,
                                vs_proj=torch.cat([P, depth[:, None]], 1).cpu().numpy(),
                                normals_cam=ncam.cpu().numpy(), model_colors=None))
            masks.append(_hair_mask_soft(term.probs))
    return fits, masks


def _hair_colour(img: np.ndarray, probs: np.ndarray, min_frac: float = 0.15):
    """Median colour of confident hair pixels in the front photo, or None if there is
    too little hair (short hair / bald: keep the skin-like model colour)."""
    hair = probs[..., 1] > 0.7
    head = probs[..., [1, 2, 3]].sum(-1) > 0.5
    if head.sum() == 0 or hair.sum() / head.sum() < min_frac:
        return None
    return np.median(img[hair], 0) / 255.0


def _scalp_vertices(fvd: dict) -> np.ndarray:
    """Head vertices outside the face and ears, above the ear lobes (FaceVerse y points down)."""
    n = N_HEAD
    ms = fvd["meanshape"][:n]
    ears = (fvd["parsing"]["left_ear"][:n] > 0) | (fvd["parsing"]["right_ear"][:n] > 0)
    return ~fvd["face_mask_bigger"][:n].astype(bool) & ~ears & (ms[:, 1] < ms[ears, 1].max())


def _with_hair_fallback(fvd: dict, model_colors: np.ndarray, hair_rgb: np.ndarray) -> np.ndarray:
    """Scalp vertices fall back to hair colour instead of the bald skin model colour where no
    photo sees them."""
    out = np.array(model_colors, copy=True)
    out[:N_HEAD][_scalp_vertices(fvd)] = hair_rgb
    return out


def reconstruct_subject(
    front_path: str,
    right_45_path: str,
    left_45_path: str,
    right_profile_path: Optional[str] = None,
    left_profile_path: Optional[str] = None,
    video_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    policy: Optional[ViewPolicy] = None,
) -> dict:
    import cv2
    import torch

    from geometry.export import load_editable_glb
    from geometry.nose_regions import RegionMasks, mesh_identity

    if output_dir is None:
        raise ValueError("output_dir is required")
    t_all = time.perf_counter()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pseudo_id = out.name  # backend job directory name, never a person's name
    timings: dict = {}
    log: list = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t = time.perf_counter()
    first_load = _runner is None
    runner = get_runner()
    timings["model_load_ms"] = (time.perf_counter() - t) * 1000 if first_load else 0.0
    fvd = runner.fvd

    # --- per-view fit + validation --------------------------------------------------
    policy = policy or ViewPolicy()
    layout = coeff_layout(fvd)
    views = [("front", front_path), ("right_45", right_45_path), ("left_45", left_45_path),
             ("right_profile", right_profile_path), ("left_profile", left_profile_path)]
    fits, skipped, problems, view_checks = [], {}, {}, {}
    profile_imgs = {}  # for the EXPERIMENTAL silhouette term (RHINO_GEOMETRY_FIT=multiview)
    for name, path in views:
        if path is None:
            continue
        t = time.perf_counter()
        img = load_rgb(path)
        if name.endswith("_profile"):
            profile_imgs[name] = img
        try:
            f = runner.fit(img, name)
        except FaceCountError as e:
            problems[name] = [str(e).split(": ", 1)[-1]]
            view_checks[name] = {"status": "rejected", "problems": problems[name]}
            continue
        face_px = float(np.ptp(f.lms2d[:, 0]))
        yaw, sharp = yaw_deg(f.coeffs, layout), face_sharpness(img, f.lms2d)
        issues = check_view(name, yaw, sharp, face_px, policy)
        timings[f"validation_{name}_ms"] = (time.perf_counter() - t) * 1000 - f.timings_ms["landmarks_ms"] \
            - f.timings_ms["inference_ms"]
        timings[f"landmarks_{name}_ms"] = f.timings_ms["landmarks_ms"]
        timings[f"inference_{name}_ms"] = f.timings_ms["inference_ms"]
        view_checks[name] = {"status": "rejected" if issues else "ok", "yaw_deg": round(yaw, 1),
                             "sharpness": round(sharp, 1), "face_px": round(face_px), "problems": issues}
        log.append(f"{name}: yaw {yaw:+.1f} deg, sharpness {sharp:.0f}, face {face_px:.0f} px, "
                   f"image {img.shape[1]}x{img.shape[0]}" + (f" -> REJECTED: {'; '.join(issues)}" if issues else ""))
        if issues:
            problems[name] = issues
            continue
        fits.append(f)
    required_bad = {k: v for k, v in problems.items() if k in REQUIRED_VIEWS}
    if required_bad:
        raise ViewValidationError(required_bad)
    for k, v in problems.items():  # optional profile views: skipped, never used, never advertised
        skipped[k] = "; ".join(v)
    if video_path:
        skipped["video"] = "provided, not used by this pipeline version"
        log.append("video: provided, not used by this pipeline version")
    front = fits[0]

    # --- geometry source: front fit (default) or EXPERIMENTAL identity fusion -------
    t = time.perf_counter()
    mode = fusion_mode()
    gfit = geometry_fit_mode()
    if gfit != "off" and mode != "off":
        raise ValueError("RHINO_GEOMETRY_FIT and RHINO_MULTIVIEW_FUSION cannot both be on")
    geom_vs = front.vs_canonical
    fusion_info = {"mode": "off"}
    geometry_fit_info = {"mode": gfit}
    geometry_view_names = ["front"]
    hmode = head_fit_mode()
    if hmode != "off" and gfit != "multiview":
        raise ValueError("RHINO_HEAD_FIT needs RHINO_GEOMETRY_FIT=multiview (it uses the per-view poses)")
    terms, head_info, head_masks = {}, {"mode": hmode}, None
    fallback_colors = front.model_colors
    if gfit == "multiview":
        # Shape: the FRONT network fit (closest likeness on real QA photos). MediaPipe landmarks of the
        # 45-degree photos are NOT used for shape: fitting identity to them pulled faces towards
        # MediaPipe's own average face (heavier jaw, lips, nose). Only profile silhouettes (true
        # outline data) refine it, anchored to the front identity. The 45-degree photos are textured
        # through their own network meshes, as in production; with RHINO_HEAD_FIT they also get
        # camera poses for the fixed shape (head silhouettes).
        fitter = MultiViewShapeFitter(runner, FitConfig(w_id_net=1e-3))
        coeffs = np.array(front.coeffs, copy=True)
        geometry_fit_info = {"mode": gfit, "shape": "front network fit"}
        if profile_imgs:
            terms, geometry_fit_info["profiles"] = _profile_terms(runner, fitter, front, coeffs, profile_imgs, log)
            if terms:
                coeffs, _, info2 = fitter.fit(
                    [front], steps=300, log=log,
                    extra_loss=lambda vs, it: sum(term(vs, it) for term in terms.values()))
                geometry_fit_info.update(shape="front landmarks + profile silhouettes, anchored to the front "
                                               "network identity", loss_history=info2["loss_history"])
                for k in terms:
                    skipped.pop(k, None)
                    view_checks[k]["silhouette"] = "used for geometry"
                    if view_checks[k]["status"] == "rejected":  # landmarks failed, silhouette did not
                        view_checks[k]["status"] = "silhouette_only"
                    geometry_view_names.append(k)
        c = torch.tensor(coeffs[None], dtype=torch.float32, device=runner.device)
        with torch.no_grad():
            geom_vs = runner.fvr.from_coeffs(c, [front.bbox])[0][0]
        fits_tex = list(fits)  # texture: each photo through its own network mesh, as in production
        if hmode == "silhouette":
            th = time.perf_counter()
            # cameras of the 45-degree photos for the FIXED final shape (head silhouettes need one shape)
            _, per_view_coeffs, pinfo = fitter.fit(fits, init_id=coeffs[layout["id"]],
                                                   init_exp=coeffs[layout["exp"]], steps=200, freeze_shape=True)
            segm = get_segmenter()  # AdapterUnavailable if the model file is missing: never a silent skip
            view_probs = [segm.probabilities(f.image_rgb) for f in fits]
            head_masks = [_hair_mask_soft(view_probs[0], classes=(1, 3))] + [_hair_mask_soft(pr) for pr in view_probs[1:]]
            hviews = [(FaceVerseCam(runner.fvr, pc[layout["angles"]], pc[layout["trans"]], f.bbox), head_mask(pr))
                      for f, pc, pr in zip(fits, per_view_coeffs, view_probs)]
            hviews += [(ProfileCam(term.al, term.nose_left, runner.device), head_mask(term.probs))
                       for term in terms.values()]
            disp, head_info = HeadSilhouetteFitter(fvd, runner.device).fit(geom_vs, hviews, log)
            head_info["views"] = [f.name for f in fits] + list(terms)
            geom_vs = np.array(geom_vs, copy=True)
            geom_vs[:N_HEAD] += disp
            head_info["pose_views"] = pinfo["views"]
            timings["head_fit_ms"] = (time.perf_counter() - th) * 1000
            fits_tex = _with_scalp(runner, fits, disp, layout)
            if terms:  # profiles also give colour to the side/back of the head
                prof_fits, prof_masks = _profile_texture_views(runner, terms, profile_imgs, geom_vs)
                fits_tex += prof_fits
                head_masks += prof_masks
            # scalp no photo sees (back of the head) gets hair colour, not bald skin
            hair_rgb = _hair_colour(fits[0].image_rgb, view_probs[0])
            if hair_rgb is not None:
                fallback_colors = _with_hair_fallback(fvd, front.model_colors, hair_rgb)
                head_info["unseen_scalp_fill"] = "median front-photo hair colour"
        with_profiles = len(geometry_view_names) > 1
        geometry_source = "front_view_fit_profile_refined" if with_profiles else "front_view_fit"
        multiview_fusion = "off"
        log.append("geometry: front-view FaceVerse fit" + (f" refined by EXPERIMENTAL profile silhouettes "
                   f"{geometry_view_names[1:]}" if with_profiles else "") + " (RHINO_GEOMETRY_FIT=multiview)")
    elif mode == "off":
        geometry_source, multiview_fusion = "front_view_fit", "off"
        log.append("geometry: front-view FaceVerse identity+expression; multi-view identity fusion off "
                   "(experimental flag RHINO_MULTIVIEW_FUSION)")
    else:
        id_vec, fusion_info = fuse_identity(fits, LandmarkFitter(runner), mode)
        c = torch.tensor(coeffs_with_id(front.coeffs, id_vec, layout)[None], dtype=torch.float32, device=runner.device)
        with torch.no_grad():
            geom_vs = runner.fvr.from_coeffs(c, [front.bbox])[0][0]
        geometry_source, multiview_fusion = "front_expression_pose_multiview_identity", f"experimental_{mode}"
        log.append(f"geometry: EXPERIMENTAL identity fusion '{mode}' over {[f.name for f in fits]}; "
                   "front view's expression/eyes kept; not validated as more accurate")
    timings["multiview_fit_ms"] = (time.perf_counter() - t) * 1000

    # --- texture ------------------------------------------------------------------
    t = time.perf_counter()
    head_t = int(fvd["tri_inds"][0])
    tri_id, bary = uv_texel_map(fvd["uv"], fvd["tri_uv"][:head_t], TEX_RES,
                                cache=CACHE_DIR / f"faceverse_v4_head_uvmap_{TEX_RES}.npz")
    seg_mode = segmentation_mode()
    seg_probs, seg_info = None, {"mode": "off"}
    if seg_mode == "selfie_multiclass":
        ts = time.perf_counter()
        segm = get_segmenter()
        seg_probs = [segm.probabilities(f.image_rgb) for f in fits]
        timings["segmentation_ms"] = (time.perf_counter() - ts) * 1000
        seg_info = {"mode": seg_mode, "model_file": segm.model_path.name,
                    "model_sha256": _sha256(segm.model_path), "labels": list(LABELS),
                    "policy": "face-skin only (smoothstep 0.3..0.7 of its probability) on top of the landmark "
                              "hull; hair, body-skin, clothes, background, others rejected",
                    "license": "Apache-2.0 (model card 2023-03-15)"}
    tex, gen, tex_stats = bake_texture(fits_tex if gfit != "off" else fits, fvd["tri"][:head_t], tri_id, bary,
                                       fallback_colors, photo_region(fvd), seg_probs=seg_probs,
                                       scalp_region=None if head_masks is None else _scalp_vertices(fvd),
                                       scalp_photo_masks=head_masks,
                                       # front photo: forehead between the landmark hull and hairline
                                       extra_photo_masks=None if head_masks is None
                                       else [head_masks[0]] + [None] * (len(head_masks) - 1))
    per_view = tex_stats["per_view"]
    atlas = build_atlas(tex, fvd)
    gen_atlas = np.ones(atlas.shape[:2], bool)  # eyes (template) + empty = generated
    gen_atlas[:, :TEX_RES] = gen
    timings["texture_ms"] = (time.perf_counter() - t) * 1000
    occ = tri_id >= 0
    photo_frac = float((~gen[occ]).mean())
    for k, v in per_view.items():
        log.append(f"texture: {k} contributed {v} texels, {tex_stats['rejected'][k]} rejected by photo-space face mask"
                   + (f", {tex_stats['rejected_seg'][k]} more by EXPERIMENTAL skin segmentation"
                      if seg_probs is not None else ""))
    log.append(f"texture: {photo_frac:.1%} of head texels from photos; rest FaceVerse model colour (flagged)")

    # --- geometry, centerline snap, export ----------------------------------------
    t = time.perf_counter()
    vertices, faces, uv, normals, segments, seam_src = build_mesh(fvd, geom_vs)
    n_head = int(fvd["ver_inds"][0])
    gate = nose_gate(fvd, vertices[:n_head])
    head_snapped, cx, shift, centre = snap_centerline(fvd, vertices[:n_head], gate)
    vertices[:n_head] = head_snapped
    log.append(f"centerline: {len(centre)} nose-area centerline vertices snapped to x={cx:.4f} (max shift {shift:.3f})")
    glb_name = "original.glb"
    export_glb(vertices, faces, uv, normals, atlas, str(out / glb_name))
    _, mesh = load_editable_glb(out / glb_name)  # backend's own loader: one primitive, identity transform
    V = np.asarray(mesh.vertices, dtype=np.float64)
    Fc = np.asarray(mesh.faces, dtype=np.int64)
    if not np.array_equal(Fc, faces) or len(V) != len(vertices):
        raise RuntimeError("GLB reload changed indexing")
    vertex_order_hash, topology_id = mesh_identity(V, Fc)
    timings["glb_export_ms"] = (time.perf_counter() - t) * 1000

    # --- masks, landmarks (on reloaded float32-quantised buffers) -----------------
    weights, pairs, notes = build_masks(fvd, V, len(V), gate, cx)
    lm_idx = landmark_vertices(fvd)
    pivot = V[lm_idx["subnasale"]].tolist()
    RegionMasks(V, Fc, weights, pivot=pivot, centerline_x=cx, vertex_order_hash=vertex_order_hash,
                topology_id=topology_id, width_pairs=pairs)  # same binder the backend runs
    log += [f"masks: {m}" for m in notes]
    np.savez(out / "nose_regions.npz", **{k: weights[k] for k in MASK_NAMES})
    (out / "nose_regions.json").write_text(json.dumps({
        "coordinate_system": "RH_Y_UP_Z_FORWARD",
        "vertex_order_hash": vertex_order_hash,
        "topology_id": topology_id,
        "pivot": pivot,
        "pivot_landmark": "subnasale",
        "centerline_x": cx,
        "width_pairs": pairs.tolist(),
        "width_pairs_source": "FaceVerse V4 symm (topological mirror map)",
        "mask_support_vertices": {k: int((weights[k] > 0).sum()) for k in MASK_NAMES},
    }))
    (out / "landmarks.json").write_text(json.dumps({
        "coordinate_system": "RH_Y_UP_Z_FORWARD",
        "landmarks": {k: {"vertex_index": int(i), "xyz": V[i].tolist(), "mediapipe_index": MP_NOSE[k]}
                      for k, i in lm_idx.items()},
        "source": "FaceVerse V4 keypoints_mediapipe vertex correspondence",
    }))
    cv2.imwrite(str(out / "albedo.png"), atlas[:, :, ::-1])
    cv2.imwrite(str(out / "texture_generated_mask.png"), (gen_atlas * 255).astype(np.uint8))  # private QA

    timings["total_backend_ms"] = (time.perf_counter() - t_all) * 1000
    if torch.cuda.is_available():
        timings["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20
    import resource

    timings["peak_ram_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    timings = {k: round(float(v), 1) for k, v in timings.items()}

    try:
        commit = subprocess.check_output(["git", "-C", str(FACEVERSE_DIR), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = None
    hashes = weight_hashes()
    meta = {
        "subject_id": pseudo_id,
        "model_name": "FaceVerse V4",
        "model_repo": "https://github.com/LizhenWangT/FaceVerse_v4",
        "model_repo_commit": commit,
        "weights_file": FACEVERSE_PTH.name,
        "weights_sha256": hashes[FACEVERSE_PTH.name],
        "model_files_sha256": hashes,
        "license_status": "weights_license_requires_confirmation",
        "coordinate_system": "RH_Y_UP_Z_FORWARD",
        "source_views": [f.name for f in fits],
        "skipped_views": skipped,
        "view_checks": view_checks,
        "view_policy": {"yaw_ranges_deg": policy.yaw_ranges_deg, "min_sharpness": policy.min_sharpness,
                        "min_face_px": policy.min_face_px, "yaw_source": "FaceVerse angles[1]"},
        "geometry_source": geometry_source,
        "multiview_fusion": multiview_fusion,
        "multiview_fusion_info": fusion_info,
        "geometry_fit": geometry_fit_info,
        "head_fit": head_info,
        "geometry_views": [f.name for f in fits] if mode != "off" else geometry_view_names,
        "texture_views": [f.name for f in fits],
        "texture_source": "projected_user_photos",
        "texture_photo_fraction_head": round(photo_frac, 4),
        "texture_stats": {
            "photo_space_mask": "per-view convex hull of MediaPipe 478 landmarks, 3% feather"
                                + (" x Selfie Multiclass face-skin weight (EXPERIMENTAL)" if seg_probs is not None else ""),
            "segmentation": seg_info,
            "rejected_by_segmentation": tex_stats.get("rejected_seg"),
            "sample_class_counts": tex_stats.get("class_counts"),
            "head_texels": int(occ.sum()),
            "photo_fraction_head": round(photo_frac, 4),
            "fallback_fraction_head": round(1 - photo_frac, 4),
            "per_view_texels": per_view,
            "rejected_by_face_mask": tex_stats["rejected"],
            "eyes": "template",
        },
        "texture_fill": "FaceVerse model colour, gain-matched, flagged in private texture_generated_mask.png",
        "eyes_texture": "FaceVerse template (not from photos)",
        "atlas_cells": ATLAS_CELLS,
        "vertex_segments": segments,
        "seam_copies": [[a, b] for a, b in seam_src],
        "scale": dict(SCALE),
        "units_note": "FaceVerse model units, roughly mm-sized, not calibrated",
        "timings": timings,
        "log": log,
    }
    (out / "reconstruction_metadata.json").write_text(json.dumps(meta, indent=1))
    (out / "timings.json").write_text(json.dumps(timings, indent=1))  # private QA copy

    model = {
        "schema_version": "1.0",
        "model_id": f"fv4-{vertex_order_hash[:12]}",
        "subject_id": pseudo_id,
        "coordinate_system": "RH_Y_UP_Z_FORWARD",
        "mesh": {"url": glb_name, "format": "glb", "vertex_count": int(len(V)), "face_count": int(len(Fc)),
                 "topology_id": topology_id, "vertex_order_hash": vertex_order_hash},
        "texture": {"url": "albedo.png", "source": "projected_user_photos", "uv_available": True},
        "landmarks": {"url": "landmarks.json", "coordinate_space": "mesh"},
        "scale": dict(SCALE),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pipeline": {"name": "faceverse_v4_photo_projection", "geometry_source": geometry_source,
                     "multiview_fusion": multiview_fusion},
    }
    artifacts = {
        "baseline_glb": glb_name,
        "metadata": "reconstruction_metadata.json",
        "landmarks": "landmarks.json",
        "nose_regions": "nose_regions.json",
        "masks": "nose_regions.npz",
        "texture": "albedo.png",
    }
    return {"model": model, "artifacts": artifacts}


class FaceVerseAdapter:
    """Object to inject: ``create_app(adapter=FaceVerseAdapter())``. Loads the model lazily once.
    ``policy`` overrides the view checks (yaw ranges, blur, face size); default ``ViewPolicy()``."""

    def __init__(self, policy: Optional[ViewPolicy] = None):
        self.policy = policy

    def reconstruct_subject(
        self,
        front_path: str,
        right_45_path: str,
        left_45_path: str,
        right_profile_path: Optional[str] = None,
        left_profile_path: Optional[str] = None,
        video_path: Optional[str] = None,
        output_dir: Optional[str] = None,
        hair_mesh: bool = False,
    ) -> dict:
        """``hair_mesh`` (FLAME pipeline only): also build hair.glb; off = bald head, skin-coloured scalp."""
        if pipeline_mode() == "flame":  # FLAME 2023 Open + Pixel3DMM (ai.flame_reconstruct)
            from ai.flame_reconstruct import reconstruct_subject as flame_reconstruct

            return flame_reconstruct(front_path, right_45_path, left_45_path, right_profile_path,
                                     left_profile_path, video_path, output_dir, policy=self.policy,
                                     hair_mesh=hair_mesh)
        return reconstruct_subject(front_path, right_45_path, left_45_path, right_profile_path,
                                   left_profile_path, video_path, output_dir, policy=self.policy)

    def warmup(self) -> None:
        if pipeline_mode() == "flame":
            from ai.flame_reconstruct import FlameAdapter

            FlameAdapter().warmup()
            return
        get_runner()


def pipeline_mode() -> str:
    """``RHINO_PIPELINE``: ``faceverse`` (default) or ``flame``. Read per job, so the API's
    adapter composition stays unchanged."""
    mode = os.environ.get("RHINO_PIPELINE", "faceverse").strip().lower()
    if mode not in ("faceverse", "flame"):
        raise ValueError(f"RHINO_PIPELINE must be 'faceverse' or 'flame', got {mode!r}")
    return mode
