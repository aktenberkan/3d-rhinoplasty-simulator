"""P0 diagnostic pack for personal 3-view FLAME fitting, contours, and texture holes.

Stays strictly local and writes all outputs under a private directory outside Git.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from ai.flame2023.cameras import project
from ai.flame2023.preview_adapter import Flame2023LocalPreviewAdapter, prepare_image
from ai.flame2023.visibility import normals, rasterize, render_mesh
from scripts.inspect_london_face_set import private_output

DEFAULT_PRIVATE_PHOTOS = {
    "front": "/tmp/flame2023-private/london-goal-20261206/personal_three/captures/selected_low_hybrid/input_front.jpeg",
    "right_45": "/tmp/flame2023-private/london-goal-20261206/personal_three/captures/selected_low_hybrid/input_right_45.jpeg",
    "left_45": "/tmp/flame2023-private/london-goal-20261206/personal_three/captures/selected_low_hybrid/input_left_45.jpeg",
}


def _render_same_camera_clay(vertices_np: np.ndarray, faces_np: np.ndarray, xy_proj_norm: np.ndarray, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    extent = float(max(h, w))
    projected = np.column_stack((xy_proj_norm * extent, vertices_np[:, 2]))
    _, ids, bary = rasterize(projected, faces_np, h, w)
    n = normals(vertices_np, faces_np)
    image = np.full((h, w, 3), [25, 29, 36], np.uint8)
    keep = ids >= 0
    normal = (n[faces_np[ids[keep]]] * bary[keep, :, None]).sum(1)
    light = np.array([-0.35, 0.35, 1.0])
    light /= np.linalg.norm(light)
    intensity = 0.3 + 0.7 * np.maximum(normal @ light, 0)
    image[keep] = np.clip(intensity[:, None] * [205, 193, 180], 0, 255).astype(np.uint8)
    return image, keep


def _region_color(region: str) -> tuple[int, int, int]:
    if region == "nose":
        return (56, 189, 248)
    if region == "eye":
        return (168, 85, 247)
    if region == "mouth":
        return (244, 114, 182)
    if region in {"cheek", "malar"}:
        return (250, 204, 21)
    if region in {"jaw", "chin"}:
        return (249, 115, 22)
    return (34, 197, 94)


def run_p0(out_root: Path) -> dict:
    private_output(out_root)
    out_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    p0_dir = out_root / "p0_diagnostics"
    p0_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    run_out = out_root / "p0_adapter_out"
    cap_root = out_root / "p0_capture"

    os.environ["FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW"] = "1"
    os.environ["FLAME_PREVIEW_DIAGNOSTIC_CAPTURE"] = "1"
    os.environ["NOSE_PREVIEW_DIAGNOSTIC_ROOT"] = str(cap_root)

    adapter = Flame2023LocalPreviewAdapter(allow_unverified=True, texture_mode="hybrid_fullhead")
    try:
        res = adapter.reconstruct_subject(
            front_path=DEFAULT_PRIVATE_PHOTOS["front"],
            right_45_path=DEFAULT_PRIVATE_PHOTOS["right_45"],
            left_45_path=DEFAULT_PRIVATE_PHOTOS["left_45"],
            output_dir=run_out,
        )
        meta = json.loads((run_out / "reconstruction_metadata.json").read_text())
        cap_dir = cap_root / run_out.name
        npz = np.load(cap_dir / "fitted_parameters.npz")
        raw_obs = json.loads((cap_dir / "detected_observations.json").read_text())

        model = adapter.model
        mapping = adapter.mapping
        faces_np = adapter.arrays["f"]
        assert model is not None and mapping is not None

        identity = torch.as_tensor(npz["identity"], dtype=torch.float32)
        expression = torch.as_tensor(npz["expression"], dtype=torch.float32)
        pose = torch.as_tensor(npz["pose"], dtype=torch.float32)
        log_scale = torch.as_tensor(npz["log_scale"], dtype=torch.float32)
        translation = torch.as_tensor(npz["translation"], dtype=torch.float32)
        visible = npz["visible"]
        normalizer = npz["normalizer"]
        view_names = [str(x) for x in npz["views"]]

        with torch.no_grad():
            posed_fit = model(identity, expression, pose)
            proj_fit_all = project(posed_fit, log_scale, translation).cpu().numpy()
            proj_fit_lm = project(mapping(posed_fit), log_scale, translation).cpu().numpy()
            posed_neutral = model(torch.zeros_like(identity), expression, pose)
            proj_neutral_all = project(posed_neutral, log_scale, translation).cpu().numpy()
            canon_fit = model.neutral_identity(identity).cpu().numpy()
            canon_neutral = model.v_template.cpu().numpy()

        # 6-view clay comparison: neutral template vs fitted baseline
        clay_rows = []
        for tag, verts in [("neutral_template", canon_neutral), ("baseline_fitted", canon_fit)]:
            tiles = []
            for yaw in (0, 45, -45, 90, -90, 180):
                img, _, _, _ = render_mesh(verts, faces_np, size=360, yaw=yaw)
                pil = Image.fromarray(img)
                ImageDraw.Draw(pil).text((10, 10), f"{tag} yaw={yaw}", fill=(255, 255, 255))
                tiles.append(pil)
            strip = Image.new("RGB", (360 * len(tiles), 360), (25, 29, 36))
            for idx, tile in enumerate(tiles):
                strip.paste(tile, (idx * 360, 0))
            clay_rows.append(strip)
        clay_compare = Image.new("RGB", (clay_rows[0].width, clay_rows[0].height * 2), (25, 29, 36))
        clay_compare.paste(clay_rows[0], (0, 0))
        clay_compare.paste(clay_rows[1], (0, clay_rows[0].height))
        clay_compare.save(p0_dir / "clay_neutral_vs_baseline_6views.png")

        per_view_residuals = {}
        for vi, role in enumerate(view_names):
            prep = prepare_image(DEFAULT_PRIVATE_PHOTOS[role])
            rgb = prep["image"]
            h, w = rgb.shape[:2]
            extent = float(max(h, w))
            Image.fromarray(rgb).save(p0_dir / f"orig_{role}.png")

            obs = raw_obs[role]
            mp_pts = np.asarray(obs["landmarks"], dtype=np.float32)

            # 1. MediaPipe + 51-pt residual overlay
            ov = Image.fromarray(rgb.copy())
            draw = ImageDraw.Draw(ov)
            for pt in mp_pts:
                draw.ellipse((pt[0] - 1.5, pt[1] - 1.5, pt[0] + 1.5, pt[1] + 1.5), fill=(180, 180, 180))
            lm_rows = []
            for li, row in enumerate(mapping.document["points"]):
                det_pt = mp_pts[row["detector_index"], :2]
                pred_pt = proj_fit_lm[vi, li] * extent
                err_px = float(np.linalg.norm(pred_pt - det_pt))
                err_iod = err_px / (float(normalizer[vi]) * extent)
                vis_w = float(visible[vi, li])
                region = str(row.get("region", "other"))
                lm_rows.append(
                    dict(
                        name=row["name"],
                        region=region,
                        weight=vis_w,
                        err_px=round(err_px, 2),
                        err_iod=round(err_iod, 4),
                    )
                )
                color = _region_color(region) if vis_w > 0 else (120, 120, 120)
                draw.line((*det_pt, *pred_pt), fill=(255, 235, 59) if vis_w > 0 else (120, 120, 120), width=2)
                draw.ellipse((det_pt[0] - 3, det_pt[1] - 3, det_pt[0] + 3, det_pt[1] + 3), outline=color, width=2)
                draw.ellipse((pred_pt[0] - 3, pred_pt[1] - 3, pred_pt[0] + 3, pred_pt[1] + 3), fill=(239, 68, 68))
            ov.save(p0_dir / f"landmarks_residuals_{role}.png")
            per_view_residuals[role] = lm_rows

            # 2. Segmentation overlay
            probs = adapter.segmenter.probabilities(rgb)
            seg_vis = rgb.astype(np.float32) * 0.45
            # face_skin: green, body_skin: cyan, hair: amber, bad(bg+clothes+others): red
            seg_vis[..., 1] += probs[..., 3] * 140.0
            seg_vis[..., 1] += probs[..., 2] * 70.0
            seg_vis[..., 2] += probs[..., 2] * 140.0
            seg_vis[..., 0] += probs[..., 1] * 140.0
            seg_vis[..., 1] += probs[..., 1] * 90.0
            bad = np.clip(probs[..., 0] + probs[..., 4] + probs[..., 5], 0.0, 1.0)
            seg_vis[..., 0] += bad * 110.0
            Image.fromarray(np.clip(seg_vis, 0, 255).astype(np.uint8)).save(p0_dir / f"segmentation_{role}.png")

            # 3. Same-camera clay renders + silhouette overlay on photo
            clay_fit, mask_fit = _render_same_camera_clay(posed_fit[vi].cpu().numpy(), faces_np, proj_fit_all[vi], h, w)
            clay_neu, mask_neu = _render_same_camera_clay(posed_neutral[vi].cpu().numpy(), faces_np, proj_neutral_all[vi], h, w)
            side = Image.new("RGB", (w * 2, h), (25, 29, 36))
            side.paste(Image.fromarray(clay_neu), (0, 0))
            side.paste(Image.fromarray(clay_fit), (w, 0))
            d_side = ImageDraw.Draw(side)
            d_side.text((16, 16), f"{role}: neutral template", fill=(255, 255, 255))
            d_side.text((w + 16, 16), f"{role}: baseline fitted", fill=(255, 255, 255))
            side.save(p0_dir / f"samecam_clay_compare_{role}.png")

            sil_img = rgb.copy()
            # Draw face-region-only silhouette vs full-head silhouette
            face_mask_verts = np.zeros(len(faces_np), dtype=bool)
            face_mask_verts = adapter.face_regions == 0
            _, ids_face, _ = rasterize(
                np.column_stack((proj_fit_all[vi] * extent, posed_fit[vi, :, 2].cpu().numpy())),
                faces_np[face_mask_verts],
                h,
                w,
            )
            full_edge = cv2.Canny((mask_fit.astype(np.uint8) * 255), 50, 150)
            face_edge = cv2.Canny(((ids_face >= 0).astype(np.uint8) * 255), 50, 150)
            skin_bin = ((probs[..., 3] >= 0.5) & (bad < 0.45)).astype(np.uint8) * 255
            skin_edge = cv2.Canny(skin_bin, 50, 150)
            # Dilate edges 1px for crisp visibility
            k3 = np.ones((3, 3), np.uint8)
            sil_img[cv2.dilate(full_edge, k3) > 0] = [56, 189, 248]    # cyan: full FLAME head silhouette
            sil_img[cv2.dilate(face_edge, k3) > 0] = [239, 68, 68]     # red: FLAME face-region silhouette
            sil_img[cv2.dilate(skin_edge, k3) > 0] = [34, 197, 94]     # green: SelfieMulticlass face_skin boundary
            Image.fromarray(sil_img).save(p0_dir / f"silhouette_overlay_{role}.png")

        id_vec = npz["identity"]
        pose_deg = np.rad2deg(npz["pose"])
        diag = dict(
            effective_mapping_file=meta.get("effective_mapping_file"),
            mapping_sha256=meta.get("mapping_sha256"),
            mapping_point_count=meta.get("mapping_point_count"),
            effective_fit_config=meta.get("effective_fit_config"),
            camera_model=meta.get("camera_model"),
            device=meta.get("device"),
            source_views=meta.get("source_views"),
            not_provided_views=meta.get("not_provided_views"),
            skipped_views=meta.get("skipped_views"),
            identity_stats=dict(
                dim=int(len(id_vec)),
                l2_norm=float(np.linalg.norm(id_vec)),
                min=float(id_vec.min()),
                max=float(id_vec.max()),
                mean=float(id_vec.mean()),
                std=float(id_vec.std()),
                bound_hits_ge_2_99=int(np.sum(np.abs(id_vec) >= 2.99)),
                count_ge_1_0=int(np.sum(np.abs(id_vec) >= 1.0)),
                first_20=[round(float(x), 4) for x in id_vec[:20]],
                top_20_abs=[[int(i), round(float(id_vec[i]), 4)] for i in np.argsort(-np.abs(id_vec))[:20]],
                norm_first_20=float(np.linalg.norm(id_vec[:20])),
                norm_20_to_100=float(np.linalg.norm(id_vec[20:100])),
                norm_100_to_300=float(np.linalg.norm(id_vec[100:])),
            ),
            per_view_nuisance={
                role: dict(
                    expression_l2=float(np.linalg.norm(npz["expression"][vi])),
                    root_pose_deg=[round(float(x), 2) for x in pose_deg[vi, 0]],
                    neck_pose_deg=[round(float(x), 2) for x in pose_deg[vi, 1]],
                    jaw_pose_deg=[round(float(x), 2) for x in pose_deg[vi, 2]],
                    log_scale=float(npz["log_scale"][vi]),
                    translation=[round(float(x), 4) for x in npz["translation"][vi]],
                )
                for vi, role in enumerate(view_names)
            },
            per_view_landmark_residuals=per_view_residuals,
            texture_summary=meta.get("texture"),
            glb_sha256_present=bool(res["model"]["mesh"]["vertex_order_hash"]),
        )
        (p0_dir / "p0_identity_diagnostics.json").write_text(json.dumps(diag, indent=2))
        return diag
    finally:
        adapter.close()


if __name__ == "__main__":
    out_path = Path("/tmp/flame2023-private/hackathon-finish-20261206")
    summary = run_p0(out_path)
    print(json.dumps({
        "effective_mapping_file": summary["effective_mapping_file"],
        "mapping_point_count": summary["mapping_point_count"],
        "shape_prior": summary["effective_fit_config"]["shape_prior"],
        "identity_l2_norm": summary["identity_stats"]["l2_norm"],
        "norm_first_20": summary["identity_stats"]["norm_first_20"],
        "norm_20_to_100": summary["identity_stats"]["norm_20_to_100"],
        "norm_100_to_300": summary["identity_stats"]["norm_100_to_300"],
        "per_view_nuisance": summary["per_view_nuisance"],
    }, indent=2))
