"""Offline 7-item diagnostic report for personal-photo FLAME preview runs (stays outside Git)."""

from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from PIL import Image, ImageDraw

from ai.flame2023.asset_loader import load_asset
from ai.flame2023.cameras import project
from ai.flame2023.config import FitConfig
from ai.flame2023.detection import TASK_SHA256, FaceDetector, view_problems
from ai.flame2023.fitting import fit
from ai.flame2023.landmarks import SurfaceLandmarks
from ai.flame2023.model import FlameModel
from ai.flame2023.preview_adapter import (
    DEFAULT_LANDMARKER_TASK,
    PREVIEW_DOMINANT_RATIO,
    PREVIEW_MIN_NORMAL_Z,
    PREVIEW_NORMAL_POWER,
    PREVIEW_VIEW_WEIGHTS,
    apply_preview_landmark_weights,
    estimate_preview_visibility,
    prepare_image,
    preview_fit_config,
    resolve_preview_mapping_path,
)
from ai.flame2023.texture_projection import bake, bilinear, face_skin_mask, triangle_atlas
from ai.flame2023.visibility import normals, rasterize, render_mesh
from scripts.inspect_london_face_set import private_output

# Standard MediaPipe FaceMesh regional contour indices for diagnostic error breakdown.
REGION_DETECTOR_INDICES = {
    "nose": [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 129, 358],
    "eye": [33, 133, 159, 145, 263, 362, 386, 374],
    "cheek": [50, 101, 118, 123, 205, 206, 280, 330, 347, 352, 425, 426],
    "jaw": [152, 148, 176, 149, 150, 136, 172, 58, 132, 377, 400, 378, 379, 365, 397, 288, 361],
    "ear_boundary": [234, 127, 93, 454, 356, 323],
}

VIEW_COLORS = {
    "front": np.array([59, 130, 246], dtype=np.uint8),
    "right_45": np.array([34, 197, 94], dtype=np.uint8),
    "left_45": np.array([249, 115, 22], dtype=np.uint8),
    "right_profile": np.array([168, 85, 247], dtype=np.uint8),
    "left_profile": np.array([6, 182, 212], dtype=np.uint8),
}


def _low_conf_probe(task_path: Path, rgb: np.ndarray) -> dict:
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(task_path), delegate=mp.tasks.BaseOptions.Delegate.CPU
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=2,
        output_facial_transformation_matrixes=True,
        min_face_detection_confidence=0.2,
        min_face_presence_confidence=0.2,
    )
    runner = mp.tasks.vision.FaceLandmarker.create_from_options(options)
    try:
        res = runner.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        count = len(res.face_landmarks)
        yaw = None
        if count == 1 and res.facial_transformation_matrixes:
            mat = np.asarray(res.facial_transformation_matrixes[0])
            u, _, vt = np.linalg.svd(mat[:3, :3])
            rot = u @ vt
            yaw = float(np.rad2deg(np.arctan2(rot[0, 2], rot[2, 2])))
        return dict(min_confidence=0.2, face_count=count, yaw_deg=yaw)
    finally:
        runner.close()


def _render_textured(verts: np.ndarray, faces: np.ndarray, uv: np.ndarray, tex: np.ndarray, size: int, yaw: float) -> np.ndarray:
    clay, ids, bary, _ = render_mesh(verts, faces, size, yaw, 0)
    out = clay.copy()
    keep = ids >= 0
    pts = (uv[faces[ids[keep]]] * bary[keep, :, None]).sum(1)
    out[keep] = np.clip(bilinear(tex, pts * [tex.shape[1], tex.shape[0]] - 0.5), 0, 255).astype(np.uint8)
    return out


def _draw_overlays(
    rgb: np.ndarray,
    mp_points: np.ndarray | None,
    flame_proj_px: np.ndarray | None,
    flame_lm_px: np.ndarray | None,
    faces: np.ndarray,
    mapping: SurfaceLandmarks,
) -> tuple[Image.Image, Image.Image]:
    mp_img = Image.fromarray(rgb.copy())
    mp_draw = ImageDraw.Draw(mp_img)
    if mp_points is not None:
        r = max(2, min(rgb.shape[:2]) // 320)
        for pt in mp_points:
            x, y = float(pt[0]), float(pt[1])
            mp_draw.ellipse((x - r, y - r, x + r, y + r), fill=(60, 220, 120))
        region_colors = {
            "nose": (255, 70, 70),
            "eye": (59, 130, 246),
            "cheek": (250, 204, 21),
            "jaw": (249, 115, 22),
            "ear_boundary": (168, 85, 247),
        }
        for reg, idxs in REGION_DETECTOR_INDICES.items():
            c = region_colors[reg]
            for idx in idxs:
                x, y = float(mp_points[idx, 0]), float(mp_points[idx, 1])
                mp_draw.ellipse((x - r * 1.6, y - r * 1.6, x + r * 1.6, y + r * 1.6), outline=c, width=2)

    fl_img = Image.fromarray(rgb.copy())
    fl_draw = ImageDraw.Draw(fl_img)
    if flame_proj_px is not None:
        # Subsample mesh wireframe edges lightly so the underlying face stays readable.
        edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        for a, b in edges[::4]:
            p0, p1 = flame_proj_px[a], flame_proj_px[b]
            fl_draw.line((float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])), fill=(125, 211, 252), width=1)
    if flame_lm_px is not None and mp_points is not None:
        r = max(3, min(rgb.shape[:2]) // 240)
        for i, name in enumerate(mapping.names):
            fx, fy = float(flame_lm_px[i, 0]), float(flame_lm_px[i, 1])
            det = int(mapping.detector_indices[i])
            mx, my = float(mp_points[det, 0]), float(mp_points[det, 1])
            fl_draw.line((mx, my, fx, fy), fill=(255, 255, 0), width=2)
            fl_draw.ellipse((mx - r, my - r, mx + r, my + r), outline=(34, 197, 94), width=2)
            fl_draw.ellipse((fx - r, fy - r, fx + r, fy + r), outline=(239, 68, 68), width=2)
            fl_draw.text((fx + r + 2, fy - r), name, fill=(255, 220, 220))
    return mp_img, fl_img


def _analyze_texture_contributions(
    orig_faces: np.ndarray,
    uv: np.ndarray,
    export_faces: np.ndarray,
    size: int,
    texture_views: list[dict],
    *,
    normal_power: float = 2.0,
    min_normal_z: float = 0.0,
    dominant_ratio: float | None = None,
) -> dict:
    chart = np.column_stack((np.round(uv * size - 0.5, 9), np.zeros(len(uv))))
    _, ids, bary = rasterize(chart, export_faces, size, size)
    yy, xx = np.nonzero(ids >= 0)
    face_ids = ids[yy, xx]
    b = bary[yy, xx]

    per_view_colors = []
    per_view_weights = []
    off_hull_counts = {}
    for v in texture_views:
        image = np.asarray(v["image"], dtype=float)
        projected = np.asarray(v["projected"])
        depth, depth_face, _ = rasterize(projected, orig_faces, *image.shape[:2])
        xyz = (projected[orig_faces[face_ids]] * b[:, :, None]).sum(1)
        xy = xyz[:, :2]
        pixels = np.rint(xy).astype(int)
        good = (
            (pixels[:, 0] >= 0)
            & (pixels[:, 0] < image.shape[1])
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < image.shape[0])
        )
        clipped = np.column_stack(
            (np.clip(pixels[:, 0], 0, image.shape[1] - 1), np.clip(pixels[:, 1], 0, image.shape[0] - 1))
        )
        z = depth[clipped[:, 1], clipped[:, 0]]
        span = max(np.ptp(projected[:, 2]), 1e-8)
        t = projected[orig_faces]
        ab = t[:, 1] - t[:, 0]
        ac = t[:, 2] - t[:, 0]
        det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        safe = np.where(np.abs(det) > 1e-12, det, np.inf)
        dzdx = (ab[:, 2] * ac[:, 1] - ac[:, 2] * ab[:, 1]) / safe
        dzdy = (ab[:, 0] * ac[:, 2] - ac[:, 0] * ab[:, 2]) / safe
        tolerance = 1e-3 * span + 0.75 * (np.abs(dzdx[face_ids]) + np.abs(dzdy[face_ids]))
        same_face = depth_face[clipped[:, 1], clipped[:, 0]] == face_ids
        good &= np.isfinite(z) & (same_face | (np.abs(z - xyz[:, 2]) <= tolerance))
        n = normals(np.asarray(v["vertices"]), orig_faces)
        normal = (n[orig_faces[face_ids]] * b[:, :, None]).sum(1)
        if min_normal_z > 0:
            good &= normal[:, 2] >= float(min_normal_z)
        mask_factor = 1.0
        if v.get("mask") is not None:
            mask_arr = np.asarray(v["mask"], dtype=float)
            if mask_arr.ndim == 2:
                mask_arr = mask_arr[..., None]
            mvals = np.clip(bilinear(mask_arr, xy)[:, 0], 0.0, 1.0)
            good &= mvals > 1e-3
            mask_factor = mvals
        v_weight = float(v.get("weight", 1.0))
        weight = (np.maximum(normal[:, 2], 0) ** normal_power) * good * v_weight * mask_factor
        color = bilinear(image, xy)
        per_view_colors.append(color)
        per_view_weights.append(weight)

        # Check how many active projected texels fall outside MediaPipe's 478-point face hull.
        mp_pts = np.asarray(v["mp_landmarks"])[:, :2]
        hull = cv2.convexHull(np.round(mp_pts).astype(np.int32))
        hull_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(hull_mask, hull, 1)
        active = weight > 0
        in_hull = hull_mask[clipped[active, 1], clipped[active, 0]] > 0
        off_hull_counts[v["name"]] = dict(
            active_texels=int(active.sum()),
            outside_mediapipe_hull_texels=int((~in_hull).sum()),
            outside_hull_fraction=float((~in_hull).mean()) if active.any() else 0.0,
        )

    weights = np.stack(per_view_weights, axis=0)  # [V, N]
    colors = np.stack(per_view_colors, axis=0)  # [V, N, 3]
    if dominant_ratio is not None and len(weights):
        w_max = weights.max(axis=0)
        weights = np.where((w_max[None, :] > 0) & (weights >= float(dominant_ratio) * w_max[None, :]), weights, 0.0)
    total_w = weights.sum(0)
    observed = total_w > 0

    dom_atlas = np.full((size, size, 3), 40, np.uint8)
    cov_atlas = np.full((size, size, 3), 35, np.uint8)
    conflict_atlas = np.full((size, size, 3), 35, np.uint8)

    dom_idx = np.argmax(weights, axis=0)
    for vi, v in enumerate(texture_views):
        sel = observed & (dom_idx == vi)
        dom_atlas[yy[sel], xx[sel]] = VIEW_COLORS.get(v["name"], np.array([220, 220, 220], np.uint8))

    cov_atlas[yy[observed], xx[observed]] = np.array([34, 197, 94], np.uint8)
    cov_atlas[yy[~observed], xx[~observed]] = np.array([150, 150, 150], np.uint8)

    # Multi-view RGB spread where >=2 views contribute >10% of max view weight at that texel.
    max_w = np.maximum(weights.max(0), 1e-12)
    contributing = weights > (0.15 * max_w[None, :])
    multi_mask = contributing.sum(0) >= 2
    spread = np.zeros(len(yy), dtype=float)
    for idx in np.flatnonzero(multi_mask):
        active_c = colors[contributing[:, idx], idx]
        spread[idx] = float(np.linalg.norm(active_c.max(0) - active_c.min(0)))
    conflict_atlas[yy[observed], xx[observed]] = np.array([50, 75, 110], np.uint8)
    high_conflict = observed & (spread > 35.0)
    conflict_atlas[yy[high_conflict], xx[high_conflict]] = np.array([239, 68, 68], np.uint8)

    return dict(
        dominant_atlas=dom_atlas,
        coverage_atlas=cov_atlas,
        conflict_atlas=conflict_atlas,
        off_hull_counts=off_hull_counts,
        multi_view_conflict_texels=int(high_conflict.sum()),
        observed_texels=int(observed.sum()),
        occupied_texels=int(len(yy)),
    )


def run_diagnosis(
    inputs: dict[str, Path],
    output_dir: Path,
    *,
    mapping_path: Path,
    task_path: Path,
    baseline_mode: bool = False,
) -> Path:
    out = private_output(output_dir / "diagnostic_report.json").parent
    out.mkdir(parents=True, exist_ok=True, mode=0o700)

    arrays, asset = load_asset()
    mapping_doc = json.loads(mapping_path.read_text())
    mapping = SurfaceLandmarks(mapping_doc, arrays["f"], asset["weights_sha256"], allow_unverified=True)
    model = FlameModel(
        arrays,
        identity_components=asset["identity_components"],
        basis_layout_source=asset["basis_layout_source"],
    ).to("cpu")
    detector = FaceDetector(task_path)

    views = []
    skipped = {}
    all_view_rows = {}
    try:
        for role in ("front", "right_45", "left_45", "right_profile", "left_profile"):
            path = inputs.get(role)
            if path is None:
                continue
            prep = prepare_image(path)
            rgb = prep["image"]
            obs = detector.observe(rgb)
            issues = list(obs["problems"])
            if obs["valid"]:
                obs["validated_yaw_deg"] = float(obs["yaw_deg"])
                issues = view_problems(role, obs["validated_yaw_deg"], obs["sharpness"], obs["crop_size"][0], obs["face_count"])
            probe = None
            if not obs["valid"] or issues:
                probe = _low_conf_probe(task_path, rgb)
                if role in ("front", "right_45", "left_45"):
                    raise ValueError(f"Required view {role} failed validation: {issues}")
                skipped[role] = dict(issues=issues, low_conf_probe=probe)
                all_view_rows[role] = dict(
                    accepted=False,
                    issues=issues,
                    low_conf_probe=probe,
                    original_size=prep["original_size"],
                    working_size=prep["working_size"],
                    image=rgb,
                    mp_landmarks=None,
                )
                continue

            norm_extent = float(max(rgb.shape[0], rgb.shape[1]))
            pts = np.asarray(obs["landmarks"], dtype=float)
            xy_norm = pts[:, :2] / norm_extent
            vis = estimate_preview_visibility(model, mapping, xy_norm, obs["validated_yaw_deg"])
            iod = float(np.linalg.norm(xy_norm[33] - xy_norm[263]))
            views.append(
                dict(
                    name=role,
                    image=rgb,
                    norm_extent=norm_extent,
                    xy_norm=xy_norm,
                    mp_landmarks=pts,
                    observation=obs,
                    visible=vis,
                    iod=iod,
                    original_size=prep["original_size"],
                    working_size=prep["working_size"],
                )
            )
            all_view_rows[role] = dict(
                accepted=True,
                yaw_deg=obs["validated_yaw_deg"],
                sharpness=float(obs["sharpness"]),
                original_size=prep["original_size"],
                working_size=prep["working_size"],
                visible_landmarks=int((vis > 0).sum()),
                image=rgb,
                mp_landmarks=pts,
            )
    finally:
        detector.close()

    target = torch.as_tensor(np.asarray([v["xy_norm"][mapping.detector_indices] for v in views]), dtype=torch.float32)
    visible = torch.as_tensor(np.asarray([v["visible"] for v in views]), dtype=torch.float32)
    if not baseline_mode:
        visible = apply_preview_landmark_weights(visible, mapping.names)
    normalizer = torch.as_tensor(np.asarray([v["iod"] for v in views]), dtype=torch.float32)
    yaw = [float(v["observation"]["validated_yaw_deg"]) for v in views]

    params, fit_report = fit(
        model,
        mapping,
        target,
        visible,
        normalizer,
        yaw_degrees=yaw,
        config=FitConfig() if baseline_mode else preview_fit_config(),
        nose_aware=False,
    )
    with torch.no_grad():
        posed = model(params.identity, params.expression, params.pose)
        xy_proj_norm = project(posed, params.log_scale, params.translation).cpu().numpy()
        lm_proj_norm = project(mapping(posed), params.log_scale, params.translation).cpu().numpy()
        posed_np = posed.cpu().numpy()
        canonical = model(params.identity, torch.zeros_like(params.expression[:1]), torch.zeros_like(params.pose[:1]))[0].cpu().numpy()

    uv, export_faces, source, size = triangle_atlas(arrays["f"])
    if baseline_mode:
        texture_views = [
            dict(
                name=v["name"],
                image=v["image"],
                mp_landmarks=v["mp_landmarks"],
                vertices=posed_np[i],
                projected=np.column_stack((xy_proj_norm[i] * v["norm_extent"], posed_np[i, :, 2])),
            )
            for i, v in enumerate(views)
        ]
        texture, coverage = bake(arrays["f"], uv, export_faces, size, texture_views)
        diag_tex = _analyze_texture_contributions(arrays["f"], uv, export_faces, size, texture_views)
    else:
        texture_views = [
            dict(
                name=v["name"],
                image=v["image"],
                mp_landmarks=v["mp_landmarks"],
                vertices=posed_np[i],
                projected=np.column_stack((xy_proj_norm[i] * v["norm_extent"], posed_np[i, :, 2])),
                mask=face_skin_mask(v["image"].shape[:2], v["mp_landmarks"], erode_fraction=0.012, feather_fraction=0.03),
                weight=PREVIEW_VIEW_WEIGHTS.get(v["name"], 1.0),
            )
            for i, v in enumerate(views)
        ]
        texture, coverage = bake(
            arrays["f"],
            uv,
            export_faces,
            size,
            texture_views,
            normal_power=PREVIEW_NORMAL_POWER,
            min_normal_z=PREVIEW_MIN_NORMAL_Z,
            dominant_ratio=PREVIEW_DOMINANT_RATIO,
        )
        diag_tex = _analyze_texture_contributions(
            arrays["f"],
            uv,
            export_faces,
            size,
            texture_views,
            normal_power=PREVIEW_NORMAL_POWER,
            min_normal_z=PREVIEW_MIN_NORMAL_Z,
            dominant_ratio=PREVIEW_DOMINANT_RATIO,
        )

    Image.fromarray(texture).save(out / "combined_albedo.png")
    Image.fromarray(diag_tex["dominant_atlas"]).save(out / "atlas_dominant_view.png")
    Image.fromarray(diag_tex["coverage_atlas"]).save(out / "atlas_uv_coverage.png")
    Image.fromarray(diag_tex["conflict_atlas"]).save(out / "atlas_conflict_map.png")

    # Regional error breakdown & overlays per accepted view
    regional_errors = {}
    view_panels = []
    canonical_export_verts = canonical[source]
    canon_uv = uv.copy()
    for role, row in all_view_rows.items():
        rgb = row["image"]
        v_idx = next((i for i, v in enumerate(views) if v["name"] == role), None)
        if v_idx is not None:
            v = views[v_idx]
            mesh_px = xy_proj_norm[v_idx] * v["norm_extent"]
            lm_px = lm_proj_norm[v_idx] * v["norm_extent"]
            mp_img, fl_img = _draw_overlays(rgb, v["mp_landmarks"], mesh_px, lm_px, arrays["f"], mapping)

            # Mapped landmark errors (nose, eye, mouth_chin)
            iod_px = float(np.linalg.norm(v["mp_landmarks"][33, :2] - v["mp_landmarks"][263, :2]))
            mapped = {}
            for li, lname in enumerate(mapping.names):
                det = int(mapping.detector_indices[li])
                err_px = float(np.linalg.norm(lm_px[li] - v["mp_landmarks"][det, :2]))
                mapped[lname] = dict(
                    error_px=err_px,
                    error_iod=err_px / max(iod_px, 1e-6),
                    visible_in_fit=bool(v["visible"][li] > 0),
                )

            # Unmapped contour nearest-vertex distances for cheek, jaw, ear_boundary
            contour_dist = {}
            for reg_name in ("nose", "eye", "cheek", "jaw", "ear_boundary"):
                det_idxs = REGION_DETECTOR_INDICES[reg_name]
                pts_2d = v["mp_landmarks"][det_idxs, :2]
                dists = np.linalg.norm(pts_2d[:, None, :] - mesh_px[None, :, :], axis=-1).min(axis=1)
                contour_dist[reg_name] = dict(
                    mean_nearest_mesh_px=float(dists.mean()),
                    max_nearest_mesh_px=float(dists.max()),
                    mean_nearest_mesh_iod=float(dists.mean() / max(iod_px, 1e-6)),
                )

            nose_mapped = [
                val["error_px"]
                for li, (k, val) in enumerate(mapped.items())
                if mapping.nose[li] and val["visible_in_fit"]
            ]
            eye_mapped = [
                val["error_px"]
                for k, val in mapped.items()
                if (k.startswith("eye_") or k.startswith("brow_")) and val["visible_in_fit"]
            ]
            mouth_chin_mapped = [
                val["error_px"]
                for k, val in mapped.items()
                if (k.startswith("mouth_") or k.startswith("lip_") or k == "chin") and val["visible_in_fit"]
            ]
            cheek_mapped = [
                val["error_px"]
                for k, val in mapped.items()
                if (k.startswith("malar_") or k.startswith("cheek_")) and val["visible_in_fit"]
            ]
            jaw_mapped = [
                val["error_px"]
                for k, val in mapped.items()
                if (k.startswith("jaw_") or k.startswith("gonion_") or k.startswith("chin_side"))
                and val["visible_in_fit"]
            ]
            ear_mapped = [
                val["error_px"]
                for k, val in mapped.items()
                if (k.startswith("temple_") or k.startswith("zygoma_") or k.startswith("cheek_mid_") or k.startswith("jaw_upper_"))
                and val["visible_in_fit"]
            ]
            regional_errors[role] = dict(
                iod_px=iod_px,
                mapped_mean_px=dict(
                    nose=float(np.mean(nose_mapped)) if nose_mapped else None,
                    eye=float(np.mean(eye_mapped)) if eye_mapped else None,
                    mouth_chin=float(np.mean(mouth_chin_mapped)) if mouth_chin_mapped else None,
                    cheek=float(np.mean(cheek_mapped)) if cheek_mapped else "unmapped_in_v1",
                    jaw=float(np.mean(jaw_mapped)) if jaw_mapped else "unmapped_in_v1",
                    ear=float(np.mean(ear_mapped)) if ear_mapped else "unmapped_in_v1",
                ),
                mapped_points=mapped,
                contour_nearest_mesh=contour_dist,
            )

            # Per-view isolated single-photo texture render
            single_tex, _ = bake(
                arrays["f"],
                uv,
                export_faces,
                size,
                [texture_views[v_idx]],
                normal_power=2.0 if baseline_mode else PREVIEW_NORMAL_POWER,
                min_normal_z=0.0 if baseline_mode else PREVIEW_MIN_NORMAL_Z,
            )
            single_render = _render_textured(canonical_export_verts, export_faces, canon_uv, single_tex, 512, row["yaw_deg"])
            Image.fromarray(single_render).save(out / f"single_tex_{role}.png")
        else:
            mp_img, fl_img = _draw_overlays(rgb, None, None, None, arrays["f"], mapping)

        mp_img.resize((512, int(round(512 * rgb.shape[0] / rgb.shape[1])))).save(out / f"overlay_mp_{role}.png")
        fl_img.resize((512, int(round(512 * rgb.shape[0] / rgb.shape[1])))).save(out / f"overlay_flame_{role}.png")
        Image.fromarray(rgb).resize((512, int(round(512 * rgb.shape[0] / rgb.shape[1])))).save(out / f"input_{role}.png")

        angle_yaw = {"front": 0, "right_45": 45, "left_45": -45, "right_profile": 90, "left_profile": -90}[role]
        clay_img, _, _, _ = render_mesh(canonical, arrays["f"], 512, angle_yaw, 0)
        tex_img = _render_textured(canonical_export_verts, export_faces, canon_uv, texture, 512, angle_yaw)
        Image.fromarray(clay_img).save(out / f"clay_{role}.png")
        Image.fromarray(tex_img).save(out / f"textured_{role}.png")
        view_panels.append(role)

    # Render dominant-view map and conflict map onto the 3D head
    for angle_name, yaw_deg in (("front", 0), ("right45", 45), ("left45", -45), ("right_profile", 90), ("left_profile", -90)):
        dom_r = _render_textured(canonical_export_verts, export_faces, canon_uv, diag_tex["dominant_atlas"], 384, yaw_deg)
        conf_r = _render_textured(canonical_export_verts, export_faces, canon_uv, diag_tex["conflict_atlas"], 384, yaw_deg)
        Image.fromarray(dom_r).save(out / f"contrib_{angle_name}.png")
        Image.fromarray(conf_r).save(out / f"conflict_{angle_name}.png")

    report = dict(
        reference_kind="personal_photos_2d_diagnostic_baseline",
        mapping_protocol=mapping_doc.get("protocol_version"),
        mapping_points=len(mapping.names),
        asset_sha256=asset["weights_sha256"],
        landmarker_sha256=TASK_SHA256,
        source_views=[v["name"] for v in views],
        skipped_views=skipped,
        shape_norm=float(params.identity.norm()),
        fit_face_nme=fit_report["face_nme"],
        fit_nose_nme=fit_report["nose_nme"],
        texture_coverage=coverage,
        off_hull_sampling=diag_tex["off_hull_counts"],
        multi_view_conflict_texels=diag_tex["multi_view_conflict_texels"],
        regional_errors=regional_errors,
        view_validations={k: {kk: vv for kk, vv in val.items() if kk not in {"image", "mp_landmarks"}} for k, val in all_view_rows.items()},
    )
    (out / "diagnostic_report.json").write_text(json.dumps(report, indent=2))

    # Build comprehensive offline HTML
    view_rows_html = []
    for role in view_panels:
        info = report["view_validations"][role]
        err = regional_errors.get(role)
        err_summary = (
            f"Mapped px: nose={err['mapped_mean_px']['nose']:.1f}, eye={err['mapped_mean_px']['eye']:.1f}, mouth/chin={err['mapped_mean_px']['mouth_chin']:.1f} | "
            f"Contour nearest px: cheek={err['contour_nearest_mesh']['cheek']['mean_nearest_mesh_px']:.1f}, jaw={err['contour_nearest_mesh']['jaw']['mean_nearest_mesh_px']:.1f}, ear={err['contour_nearest_mesh']['ear_boundary']['mean_nearest_mesh_px']:.1f}"
            if err
            else f"SKIPPED: {html.escape(json.dumps(info.get('issues')))}; low-conf probe: {html.escape(json.dumps(info.get('low_conf_probe')))}"
        )
        single_cell = f"<img src='single_tex_{role}.png'>" if err else "<em>Skipped</em>"
        view_rows_html.append(
            f"<tr><td><strong>{role}</strong><br>accepted={info['accepted']}<br>yaw={info.get('yaw_deg')}</td>"
            f"<td><img src='input_{role}.png'></td>"
            f"<td><img src='overlay_mp_{role}.png'></td>"
            f"<td><img src='overlay_flame_{role}.png'><br><small>{err_summary}</small></td>"
            f"<td><img src='clay_{role}.png'></td>"
            f"<td><img src='textured_{role}.png'></td>"
            f"<td>{single_cell}</td></tr>"
        )

    html_doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Personal FLAME Preview — 7-Item Baseline Diagnosis</title>
<style>
  body {{ font-family: -apple-system, sans-serif; margin: 20px; background: #f8fafc; color: #0f172a; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; font-size: 12px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 6px; vertical-align: top; }}
  th {{ background: #e2e8f0; }}
  td img {{ width: 180px; height: auto; display: block; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 12px 0; }}
  .grid img {{ width: 100%; border: 1px solid #cbd5e1; }}
  pre {{ background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 11px; }}
</style></head>
<body>
<h1>FLAME 2023 Preview — Baseline 7-Item Diagnostic Report</h1>
<p>Views accepted: <code>{html.escape(str(report['source_views']))}</code> | Skipped: <code>{html.escape(str(list(skipped)))}</code> | shape_norm: <code>{report['shape_norm']:.3f}</code> | photo_fraction: <code>{coverage['photo_fraction']*100:.2f}%</code></p>
<h2>1–3 & 7. Input Views, MediaPipe Landmarks, FLAME Projections, Clay & Textured Renders</h2>
<table>
  <thead><tr><th>View / Status</th><th>1. Input</th><th>2. MediaPipe 478</th><th>3. FLAME Overlay & Regional Error</th><th>7a. Clay Geometry</th><th>7b. Textured</th><th>Single-View Tex</th></tr></thead>
  <tbody>{''.join(view_rows_html)}</tbody>
</table>
<h2>4. Regional Error Summary & Off-Hull Background/Collar Leakage</h2>
<pre>{html.escape(json.dumps({"regional_errors": regional_errors, "off_hull_sampling": diag_tex["off_hull_counts"], "multi_view_conflict_texels": diag_tex["multi_view_conflict_texels"]}, indent=2))}</pre>
<h2>5–6. Texture Contribution Maps & UV Coverage</h2>
<p>Dominant view colors: front=blue, right_45=green, left_45=orange, right_profile=purple, left_profile=cyan. Conflict map highlights texels where &ge;2 views disagree by &gt;35 RGB levels.</p>
<div class="grid">
  <div><strong>UV Coverage (green=photo, gray=unobserved)</strong><img src="atlas_uv_coverage.png"></div>
  <div><strong>Dominant View UV Atlas</strong><img src="atlas_dominant_view.png"></div>
  <div><strong>Multi-View Conflict UV Atlas</strong><img src="atlas_conflict_map.png"></div>
  <div><strong>Combined Albedo</strong><img src="combined_albedo.png"></div>
  <div><strong>Contrib: Front</strong><img src="contrib_front.png"></div>
  <div><strong>Contrib: Right 45</strong><img src="contrib_right45.png"></div>
  <div><strong>Contrib: Left 45</strong><img src="contrib_left45.png"></div>
  <div><strong>Contrib: Left Profile</strong><img src="contrib_left_profile.png"></div>
  <div><strong>Conflict: Front</strong><img src="conflict_front.png"></div>
  <div><strong>Conflict: Right Profile</strong><img src="conflict_right_profile.png"></div>
  <div><strong>Conflict: Left Profile</strong><img src="conflict_left_profile.png"></div>
</div>
</body></html>"""
    (out / "index.html").write_text(html_doc, encoding="utf-8")
    return out / "index.html"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", default=None, help="Captured personal-qa-capture/<job_id> folder")
    parser.add_argument("--front", default=None)
    parser.add_argument("--right45", default=None)
    parser.add_argument("--left45", default=None)
    parser.add_argument("--right-profile", default=None)
    parser.add_argument("--left-profile", default=None)
    parser.add_argument("--mapping", default=None)
    parser.add_argument("--task", default=os.getenv("FACE_LANDMARKER_PATH", DEFAULT_LANDMARKER_TASK))
    parser.add_argument("--baseline-mode", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    inputs: dict[str, Path] = {}
    if args.capture_dir:
        cdir = Path(args.capture_dir)
        for role in ("front", "right_45", "left_45", "right_profile", "left_profile"):
            matches = sorted(cdir.glob(f"input_{role}.*"))
            if matches:
                inputs[role] = matches[0]
    else:
        for role, val in (
            ("front", args.front),
            ("right_45", args.right45),
            ("left_45", args.left45),
            ("right_profile", args.right_profile),
            ("left_profile", args.left_profile),
        ):
            if val:
                inputs[role] = Path(val)
    if not {"front", "right_45", "left_45"} <= inputs.keys():
        raise ValueError("front, right_45, and left_45 inputs are required")
    mapping_path = resolve_preview_mapping_path(args.mapping)
    index = run_diagnosis(
        inputs,
        Path(args.output),
        mapping_path=mapping_path,
        task_path=Path(args.task),
        baseline_mode=args.baseline_mode,
    )
    print(json.dumps(dict(diagnostic_html=str(index))))


if __name__ == "__main__":
    main()
