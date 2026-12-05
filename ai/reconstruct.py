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
    FaceVerseRunner,
    load_rgb,
)
from ai.mesh_export import ATLAS_CELLS, build_atlas, build_mesh, export_glb
from ai.multiview import LandmarkFitter, coeffs_with_id, fuse_identity, fusion_mode
from ai.nose_masks import MASK_NAMES, MP_NOSE, build_masks, landmark_vertices, nose_gate, snap_centerline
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
    for name, path in views:
        if path is None:
            continue
        t = time.perf_counter()
        img = load_rgb(path)
        try:
            f = runner.fit(img, name)
        except ValueError as e:  # not exactly one face / no landmarks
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
    geom_vs = front.vs_canonical
    fusion_info = {"mode": "off"}
    if mode == "off":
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
    tex, gen, tex_stats = bake_texture(fits, fvd["tri"][:head_t], tri_id, bary, front.model_colors,
                                       photo_region(fvd), seg_probs=seg_probs)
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
        "geometry_views": [f.name for f in fits] if mode != "off" else ["front"],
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
    ) -> dict:
        return reconstruct_subject(front_path, right_45_path, left_45_path, right_profile_path,
                                   left_profile_path, video_path, output_dir, policy=self.policy)

    def warmup(self) -> None:
        get_runner()
