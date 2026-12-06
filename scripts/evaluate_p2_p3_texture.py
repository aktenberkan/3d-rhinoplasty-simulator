"""P2 & P3 evaluation script: 7-class gray-hole diagnostic, alternate-view fallback, and region-aware completion."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from ai.flame2023.cameras import project
from ai.flame2023.detection import load_rgb
from ai.flame2023.face_contour_refinement import (
    build_non_nasal_contour_candidates,
    extract_reliable_face_boundary,
    refine_non_nasal_contours,
)
from ai.flame2023.fitting import fit
from ai.flame2023.preview_adapter import (
    PREVIEW_FULLHEAD_DOMINANT_RATIO,
    PREVIEW_FULLHEAD_MIN_NORMAL_Z,
    PREVIEW_FULLHEAD_NORMAL_POWER,
    PREVIEW_FULLHEAD_PHOTOMETRIC_MAX_DIFF,
    PREVIEW_FULLHEAD_VIEW_WEIGHTS,
    Flame2023LocalPreviewAdapter,
    estimate_preview_visibility,
    prepare_image,
    preview_fit_config,
    preview_landmark_weights,
)
from ai.flame2023.preview_segmentation import compose_hybrid_region_masks
from ai.flame2023.texture_completion import complete_texture_atlas, flame_protected_feature_faces
from ai.flame2023.texture_projection import bake, bilinear
from ai.flame2023.visibility import normals, rasterize
from scripts.diagnose_hackathon_contour_texture import DEFAULT_PRIVATE_PHOTOS
from scripts.inspect_london_face_set import private_output


def render_textured_mesh(vertices, faces, uv, export_faces, texture, size=480, yaw=0.0, pitch=0.0):
    from ai.flame2023.cameras import yaw_matrix

    a = np.deg2rad(pitch)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    rotation = yaw_matrix(float(yaw)).numpy() @ rx
    center = (vertices.max(0) + vertices.min(0)) / 2
    view = (vertices - center) @ rotation.T
    scale = size * 0.85 / np.ptp(vertices, axis=0).max()
    projected = np.column_stack((view[:, 0] * scale + size / 2, -view[:, 1] * scale + size / 2, view[:, 2]))
    _, ids, bary = rasterize(projected, faces, size, size)
    n = normals(view, faces)
    image = np.full((size, size, 3), [25, 29, 36], np.uint8)
    keep = ids >= 0
    fids = ids[keep]
    b = bary[keep]
    normal = (n[faces[fids]] * b[:, :, None]).sum(1)
    light = np.array([-0.3, 0.35, 1.0])
    light /= np.linalg.norm(light)
    shade = 0.52 + 0.48 * np.maximum(normal @ light, 0)
    tex_uv = (uv[export_faces[fids]] * b[:, :, None]).sum(1)
    tex_xy = tex_uv * texture.shape[0] - 0.5
    sampled = bilinear(texture.astype(np.float32), tex_xy)
    image[keep] = np.clip(sampled * shade[:, None], 0, 255).astype(np.uint8)
    return image


def run_p2_p3(out_dir: Path) -> dict:
    private_output(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.environ["FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW"] = "1"
    adapter = Flame2023LocalPreviewAdapter(allow_unverified=True, texture_mode="hybrid_fullhead")
    adapter._initialize()
    try:
        model = adapter.model
        mapping = adapter.mapping
        detector = adapter.detector
        segmenter = adapter.segmenter
        assert model is not None and mapping is not None and detector is not None and segmenter is not None
        device = model.v_template.device
        faces_np = adapter.arrays["f"]
        uv, ef, source, tex_size = adapter.atlas

        views = []
        for role in ("front", "right_45", "left_45"):
            prep = prepare_image(DEFAULT_PRIVATE_PHOTOS[role])
            rgb = prep["image"]
            obs = detector.observe(rgb)
            yaw_deg = float(obs["yaw_deg"])
            ext = float(max(rgb.shape[:2]))
            pts = np.asarray(obs["landmarks"], dtype=np.float32)
            xy_norm = pts[:, :2] / ext
            vis = estimate_preview_visibility(model, mapping, xy_norm, yaw_deg)
            iod = float(np.linalg.norm(xy_norm[33] - xy_norm[263]))
            probs = segmenter.probabilities(rgb)
            boundary = extract_reliable_face_boundary(
                rgb.shape[:2], pts, probs, yaw_deg=yaw_deg, normalizer=iod, norm_extent=ext
            )
            views.append(
                dict(
                    name=role,
                    image=rgb,
                    source_image=load_rgb(DEFAULT_PRIVATE_PHOTOS[role]),
                    norm_extent=ext,
                    xy_norm=xy_norm,
                    mp_landmarks=pts,
                    yaw_deg=yaw_deg,
                    sharpness=float(obs["sharpness"]),
                    visible=vis,
                    iod=iod,
                    probs=probs,
                    boundary=boundary,
                )
            )

        def t(x):
            return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

        targets = t([v["xy_norm"][mapping.detector_indices] for v in views])
        vis_w = preview_landmark_weights(t([v["visible"] for v in views]), mapping.names, "phase2_experiment_e_robust_51pt")
        normalizer = t([v["iod"] for v in views])
        cfg = preview_fit_config()
        params, _ = fit(model, mapping, targets, vis_w, normalizer, yaw_degrees=[v["yaw_deg"] for v in views], config=cfg, nose_aware=False)
        cand = build_non_nasal_contour_candidates(adapter.arrays["v_template"], faces_np, adapter.face_regions, mapping)
        params, _ = refine_non_nasal_contours(
            model,
            mapping,
            params,
            targets,
            vis_w,
            normalizer,
            [v["boundary"] for v in views],
            [v["norm_extent"] for v in views],
            cand,
            cfg,
            contour_weight=0.25,
        )

        with torch.no_grad():
            posed = model(params.identity, params.expression, params.pose)
            proj_xy = project(posed, params.log_scale, params.translation).cpu().numpy()
            posed_np = posed.cpu().numpy()
            canonical = model.neutral_identity(params.identity).cpu().numpy()

        tex_views = []
        for i, v in enumerate(views):
            rmasks = compose_hybrid_region_masks(v["image"].shape[:2], v["mp_landmarks"], v["probs"])
            tex_views.append(
                dict(
                    name=v["name"],
                    image=v["image"],
                    source_image=v["source_image"],
                    vertices=posed_np[i],
                    projected=np.column_stack((proj_xy[i] * v["norm_extent"], posed_np[i, :, 2])),
                    region_masks=rmasks,
                    selfie_probs=v["probs"],
                    sharpness=v["sharpness"],
                    weight=PREVIEW_FULLHEAD_VIEW_WEIGHTS.get(v["name"], 1.0),
                )
            )
        raw_tex, cov, diag = bake(
            faces_np,
            uv,
            ef,
            tex_size,
            tex_views,
            normal_power=PREVIEW_FULLHEAD_NORMAL_POWER,
            min_normal_z=PREVIEW_FULLHEAD_MIN_NORMAL_Z,
            dominant_ratio=PREVIEW_FULLHEAD_DOMINANT_RATIO,
            face_regions=adapter.face_regions,
            photometric_max_rgb_diff=PREVIEW_FULLHEAD_PHOTOMETRIC_MAX_DIFF,
            return_diagnostics=True,
        )
        comp = complete_texture_atlas(
            raw_tex,
            faces_np,
            canonical,
            uv,
            ef,
            adapter.face_regions,
            tex_views,
            diag,
            enable_synthetic_completion=True,
        )
        # Verify byte-for-byte preservation of originally observed texels!
        yy, xx, sourced = diag["yy"], diag["xx"], diag["sourced"]
        assert np.array_equal(comp["completed_atlas"][yy[sourced], xx[sourced]], raw_tex[yy[sourced], xx[sourced]])

        Image.fromarray(raw_tex).save(out_dir / "albedo_raw.png")
        Image.fromarray(comp["completed_atlas"]).save(out_dir / "albedo_completed.png")
        Image.fromarray(comp["provenance_image"]).save(out_dir / "provenance_map.png")
        Image.fromarray(comp["diagnostic_image"]).save(out_dir / "diagnostic_7class.png")

        # Save 6-view comparison strips (raw vs completed vs provenance)
        rows = []
        for label_row, atlas in [("raw_observed", raw_tex), ("completed", comp["completed_atlas"]), ("provenance", comp["provenance_image"])]:
            tiles = []
            for yaw in (0, 45, -45, 90, -90, 180):
                im = render_textured_mesh(canonical, faces_np, uv, ef, atlas, size=360, yaw=yaw)
                pil = Image.fromarray(im)
                ImageDraw.Draw(pil).text((10, 10), f"{label_row} yaw={yaw}", fill=(255, 255, 255))
                tiles.append(pil)
            strip = Image.new("RGB", (360 * len(tiles), 360), (25, 29, 36))
            for idx, tile in enumerate(tiles):
                strip.paste(tile, (idx * 360, 0))
            rows.append(strip)
        comp6 = Image.new("RGB", (rows[0].width, rows[0].height * 3), (25, 29, 36))
        for r_idx, strip in enumerate(rows):
            comp6.paste(strip, (0, r_idx * rows[0].height))
        comp6.save(out_dir / "texture_6views_compare.png")

        # Also save a protected-feature mask render check
        prot = flame_protected_feature_faces(canonical, faces_np)
        prot_atlas = np.full_like(raw_tex, 160)
        for fi in np.flatnonzero(prot):
            prot_atlas[diag["ids"] == fi] = [168, 85, 247]
        prot_tiles = [Image.fromarray(render_textured_mesh(canonical, faces_np, uv, ef, prot_atlas, size=360, yaw=y)) for y in (0, 45, -45)]
        prot_strip = Image.new("RGB", (360 * 3, 360), (25, 29, 36))
        for idx, tile in enumerate(prot_tiles):
            prot_strip.paste(tile, (idx * 360, 0))
        prot_strip.save(out_dir / "protected_features_check.png")

        report = dict(raw_coverage=cov, completion_summary=comp["summary"])
        (out_dir / "p2_p3_report.json").write_text(json.dumps(report, indent=2))
        return report
    finally:
        adapter.close()


if __name__ == "__main__":
    out = Path("/tmp/flame2023-private/hackathon-finish-20261206/p2_p3_texture")
    rep = run_p2_p3(out)
    print(json.dumps(rep["completion_summary"], indent=2))
