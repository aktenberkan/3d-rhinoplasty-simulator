"""Photos -> textured, editable single-primitive GLB + contract artifacts.

Implements the Person 3 side of docs/ai-backend-handoff.md:

    FaceVerseAdapter().reconstruct_subject(front_path, right_45_path, left_45_path,
        right_profile_path=None, left_profile_path=None, video_path=None, output_dir=None)
    -> {"model": <model.schema.json instance>, "artifacts": {key: flat filename}}

Stage honesty: geometry comes from the FRONT view fit; every supplied view
with exactly one face contributes photo texture. Multi-view identity fusion
is not implemented and the metadata says so (``multiview_fusion``).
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
from ai.nose_masks import MASK_NAMES, MP_NOSE, build_masks, landmark_vertices, nose_gate, snap_centerline
from ai.texture_projection import bake_texture, photo_region, uv_texel_map
from services.api.adapter import AdapterUnavailable

TEX_RES = 2048
CACHE_DIR = Path(__file__).resolve().parents[1] / "models/cache"
SCALE = {"unit": "mm_estimated", "mm_to_world": None, "source": "pending_calibration"}
YAW_INDEX = 156 + 177 + 251 + 27 + 1  # id, exp, tex, gamma, then angles (x, y, z)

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

    # --- per-view fit -----------------------------------------------------------
    views = [("front", front_path), ("right_45", right_45_path), ("left_45", left_45_path),
             ("right_profile", right_profile_path), ("left_profile", left_profile_path)]
    fits, skipped = [], {}
    for name, path in views:
        if path is None:
            continue
        t = time.perf_counter()
        img = load_rgb(path)
        timings[f"validation_{name}_ms"] = (time.perf_counter() - t) * 1000
        try:
            f = runner.fit(img, name)
        except ValueError as e:
            if name in ("front", "right_45", "left_45"):
                raise ValueError(f"{name}: face not usable ({e})") from None
            skipped[name] = "no single face"
            continue
        fits.append(f)
        timings[f"landmarks_{name}_ms"] = f.timings_ms["landmarks_ms"]
        timings[f"inference_{name}_ms"] = f.timings_ms["inference_ms"]
        log.append(f"{name}: fitted, est. yaw {np.rad2deg(f.coeffs[YAW_INDEX]):+.1f} deg, "
                   f"image {img.shape[1]}x{img.shape[0]}")
    if video_path:
        log.append("video: provided, not used by this pipeline version")
    front = fits[0]
    timings["multiview_fit_ms"] = 0.0
    log.append("geometry: front-view FaceVerse identity+expression; multi-view identity fusion not implemented")

    # --- texture ------------------------------------------------------------------
    t = time.perf_counter()
    head_t = int(fvd["tri_inds"][0])
    tri_id, bary = uv_texel_map(fvd["uv"], fvd["tri_uv"][:head_t], TEX_RES,
                                cache=CACHE_DIR / f"faceverse_v4_head_uvmap_{TEX_RES}.npz")
    tex, gen, per_view = bake_texture(fits, fvd["tri"][:head_t], tri_id, bary, front.model_colors, photo_region(fvd))
    atlas = build_atlas(tex, fvd)
    gen_atlas = np.ones(atlas.shape[:2], bool)  # eyes (template) + empty = generated
    gen_atlas[:, :TEX_RES] = gen
    timings["texture_ms"] = (time.perf_counter() - t) * 1000
    occ = tri_id >= 0
    photo_frac = float((~gen[occ]).mean())
    for k, v in per_view.items():
        log.append(f"texture: {k} contributed {v} texels")
    log.append(f"texture: {photo_frac:.1%} of head texels from photos; rest FaceVerse model colour (flagged)")

    # --- geometry, centerline snap, export ----------------------------------------
    t = time.perf_counter()
    vertices, faces, uv, normals, segments, seam_src = build_mesh(fvd, front.vs_canonical)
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
        "geometry_source": "front_view_fit",
        "multiview_fusion": "not_implemented",
        "texture_source": "projected_user_photos",
        "texture_photo_fraction_head": round(photo_frac, 4),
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
        "pipeline": {"name": "faceverse_v4_photo_projection", "geometry_source": "front_view_fit",
                     "multiview_fusion": "not_implemented"},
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
    """Object to inject: ``create_app(adapter=FaceVerseAdapter())``. Loads the model lazily once."""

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
                                   left_profile_path, video_path, output_dir)

    def warmup(self) -> None:
        get_runner()
