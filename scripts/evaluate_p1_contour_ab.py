"""P1 controlled A/B evaluation: baseline vs non-nasal contour refinement on personal 3-view photos."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from ai.flame2023.cameras import project
from ai.flame2023.face_contour_refinement import (
    build_non_nasal_contour_candidates,
    extract_reliable_face_boundary,
    extract_view_contour_vertices,
    refine_non_nasal_contours,
)
from ai.flame2023.fitting import fit
from ai.flame2023.losses import nme
from ai.flame2023.preview_adapter import (
    Flame2023LocalPreviewAdapter,
    estimate_preview_visibility,
    prepare_image,
    preview_fit_config,
    preview_landmark_weights,
)
from ai.flame2023.validation import mesh_integrity
from ai.flame2023.visibility import render_mesh
from scripts.diagnose_hackathon_contour_texture import DEFAULT_PRIVATE_PHOTOS, _render_same_camera_clay
from scripts.inspect_london_face_set import private_output

REGION_COLORS = {
    "forehead_temple": (56, 189, 248),
    "cheek": (250, 204, 21),
    "jaw": (249, 115, 22),
    "chin": (34, 197, 94),
}


def run_ab(out_dir: Path, weights=(0.25,)) -> dict:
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

        views = []
        for role in ("front", "right_45", "left_45"):
            prep = prepare_image(DEFAULT_PRIVATE_PHOTOS[role])
            rgb = prep["image"]
            obs = detector.observe(rgb)
            yaw_deg = float(obs["yaw_deg"])
            norm_extent = float(max(rgb.shape[:2]))
            pts = np.asarray(obs["landmarks"], dtype=np.float32)
            xy_norm = pts[:, :2] / norm_extent
            vis = estimate_preview_visibility(model, mapping, xy_norm, yaw_deg)
            iod = float(np.linalg.norm(xy_norm[33] - xy_norm[263]))
            probs = segmenter.probabilities(rgb)
            boundary = extract_reliable_face_boundary(
                rgb.shape[:2],
                pts,
                probs,
                yaw_deg=yaw_deg,
                normalizer=iod,
                norm_extent=norm_extent,
            )
            views.append(
                dict(
                    name=role,
                    image=rgb,
                    norm_extent=norm_extent,
                    xy_norm=xy_norm,
                    mp_landmarks=pts,
                    yaw_deg=yaw_deg,
                    visible=vis,
                    iod=iod,
                    boundary=boundary,
                )
            )

        def tensor(v):
            return torch.as_tensor(np.asarray(v), dtype=torch.float32, device=device)

        targets = tensor([v["xy_norm"][mapping.detector_indices] for v in views])
        visible = preview_landmark_weights(tensor([v["visible"] for v in views]), mapping.names, "phase2_experiment_e_robust_51pt")
        normalizer = tensor([v["iod"] for v in views])
        yaws = [v["yaw_deg"] for v in views]
        cfg = preview_fit_config()

        params_a, fit_report_a = fit(model, mapping, targets, visible, normalizer, yaw_degrees=yaws, config=cfg, nose_aware=False)
        candidates = build_non_nasal_contour_candidates(adapter.arrays["v_template"], faces_np, adapter.face_regions, mapping)
        boundary_obs = [v["boundary"] for v in views]
        norm_extents = [v["norm_extent"] for v in views]

        def proj_fn(pts, prms):
            return project(pts, prms.log_scale, prms.translation)

        with torch.no_grad():
            canon_a = model.neutral_identity(params_a.identity).cpu().numpy()
            posed_a = model(params_a.identity, params_a.expression, params_a.pose)
            proj_a = proj_fn(posed_a, params_a).cpu().numpy()

        # Save extracted observed boundary check image per view
        for _vi, v in enumerate(views):
            ov = Image.fromarray(v["image"].copy())
            d = ImageDraw.Draw(ov)
            obs = v["boundary"]
            if obs is not None:
                for (xn, yn), reg in zip(obs.points_norm, obs.regions):
                    px, py = xn * v["norm_extent"], yn * v["norm_extent"]
                    col = REGION_COLORS[reg]
                    d.ellipse((px - 3, py - 3, px + 3, py + 3), fill=col)
            ov.save(out_dir / f"observed_boundary_{v['name']}.png")

        results = {"baseline": dict(fit_report=fit_report_a)}
        for w_c in weights:
            tag = f"cand_w{str(w_c).replace('.', '_')}"
            cand_dir = out_dir / tag
            cand_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            params_b, report_b = refine_non_nasal_contours(
                model,
                mapping,
                params_a,
                targets,
                visible,
                normalizer,
                boundary_obs,
                norm_extents,
                candidates,
                cfg,
                contour_weight=w_c,
                proj_fn=proj_fn,
            )
            with torch.no_grad():
                canon_b = model.neutral_identity(params_b.identity).cpu().numpy()
                posed_b = model(params_b.identity, params_b.expression, params_b.pose)
                proj_b = proj_fn(posed_b, params_b).cpu().numpy()
            integ = mesh_integrity(canon_b, faces_np, reference=adapter.arrays["v_template"])

            # 6-view clay strip A vs B
            rows = []
            for label_row, verts in [("A_baseline", canon_a), (tag, canon_b)]:
                tiles = []
                for yaw in (0, 45, -45, 90, -90, 180):
                    im, _, _, _ = render_mesh(verts, faces_np, size=360, yaw=yaw)
                    pil = Image.fromarray(im)
                    ImageDraw.Draw(pil).text((10, 10), f"{label_row} yaw={yaw}", fill=(255, 255, 255))
                    tiles.append(pil)
                strip = Image.new("RGB", (360 * len(tiles), 360), (25, 29, 36))
                for idx, tile in enumerate(tiles):
                    strip.paste(tile, (idx * 360, 0))
                rows.append(strip)
            comp6 = Image.new("RGB", (rows[0].width, rows[0].height * 2), (25, 29, 36))
            comp6.paste(rows[0], (0, 0))
            comp6.paste(rows[1], (0, rows[0].height))
            comp6.save(cand_dir / "clay_ab_6views.png")

            # Same-camera clay comparison + silhouette overlay per view
            for vi, v in enumerate(views):
                rgb = v["image"]
                h, w = rgb.shape[:2]
                clay_a, _ = _render_same_camera_clay(posed_a[vi].cpu().numpy(), faces_np, proj_a[vi], h, w)
                clay_b, _ = _render_same_camera_clay(posed_b[vi].cpu().numpy(), faces_np, proj_b[vi], h, w)
                side = Image.new("RGB", (w * 2, h), (25, 29, 36))
                side.paste(Image.fromarray(clay_a), (0, 0))
                side.paste(Image.fromarray(clay_b), (w, 0))
                ds = ImageDraw.Draw(side)
                ds.text((16, 16), f"{v['name']} A: baseline", fill=(255, 255, 255))
                ds.text((w + 16, 16), f"{v['name']} B: {tag}", fill=(255, 255, 255))
                side.save(cand_dir / f"samecam_clay_{v['name']}.png")

                sil = Image.fromarray(rgb.copy())
                dsil = ImageDraw.Draw(sil)
                obs = v["boundary"]
                if obs is not None:
                    for xn, yn in obs.points_norm:
                        px, py = xn * v["norm_extent"], yn * v["norm_extent"]
                        dsil.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(34, 197, 94))
                    idx_a = extract_view_contour_vertices(
                        posed_a[vi].cpu().numpy(), faces_np, candidates, proj_a[vi], obs, float(normalizer[vi].item())
                    )
                    for vid in idx_a:
                        px, py = proj_a[vi, vid] * v["norm_extent"]
                        dsil.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(239, 68, 68))
                    idx_b = extract_view_contour_vertices(
                        posed_b[vi].cpu().numpy(), faces_np, candidates, proj_b[vi], obs, float(normalizer[vi].item())
                    )
                    for vid in idx_b:
                        px, py = proj_b[vi, vid] * v["norm_extent"]
                        dsil.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(56, 189, 248))
                sil.save(cand_dir / f"contour_overlay_{v['name']}.png")

            pose_b_deg = np.rad2deg(params_b.pose.detach().cpu().numpy())
            disp = np.linalg.norm(canon_b - canon_a, axis=1)
            nose_disp = disp[candidates["nose_verts"]]
            non_nose_mask = np.ones(len(disp), dtype=bool)
            non_nose_mask[candidates["nose_verts"]] = False
            groups = {
                "nose": lambda n: n in ("nasion", "pronasale", "subnasale", "columella") or n.startswith(("nose_", "alar_", "alare_")),
                "eye": lambda n: n.startswith("eye_"),
                "brow": lambda n: n.startswith("brow_"),
                "mouth": lambda n: n.startswith(("mouth_", "lip_")),
                "cheek": lambda n: n.startswith(("cheek_", "malar_", "zygoma_")),
                "jaw_chin": lambda n: n.startswith(("jaw_", "gonion_", "chin")),
                "temple_fh": lambda n: n.startswith(("temple_", "forehead_")),
            }
            group_nme = {}
            with torch.no_grad():
                lm_a = proj_fn(mapping(posed_a), params_a)
                lm_b = proj_fn(mapping(posed_b), params_b)
                for g, gfn in groups.items():
                    gm = torch.tensor([gfn(n) for n in mapping.names], device=device)
                    ea = nme(lm_a[:, gm], targets[:, gm], visible[:, gm], normalizer).mean().item()
                    eb = nme(lm_b[:, gm], targets[:, gm], visible[:, gm], normalizer).mean().item()
                    group_nme[g] = dict(before=round(ea, 5), after=round(eb, 5), diff=round(eb - ea, 5))
            results[tag] = dict(
                report=report_b,
                group_nme=group_nme,
                integrity=integ,
                jaw_pose_deg_after={v["name"]: [round(float(x), 2) for x in pose_b_deg[vi, 2]] for vi, v in enumerate(views)},
                canon_disp_nose_mean=round(float(nose_disp.mean()), 6),
                canon_disp_nose_max=round(float(nose_disp.max()), 6),
                canon_disp_non_nose_mean=round(float(disp[non_nose_mask].mean()), 6),
                canon_disp_non_nose_max=round(float(disp[non_nose_mask].max()), 6),
            )
        (out_dir / "p1_ab_metrics.json").write_text(json.dumps(results, indent=2))
        return results
    finally:
        adapter.close()


if __name__ == "__main__":
    out = Path("/tmp/flame2023-private/hackathon-finish-20261206/p1_ab")
    res = run_ab(out)
    compact = {
        k: {
            "before_contour": v["report"]["before_contour"],
            "after_contour": v["report"]["after_contour"],
            "nose_nme_rel_pct": v["report"]["nose_nme_relative_change_pct"],
            "face_nme_before": v["report"]["face_nme_before"],
            "face_nme_after": v["report"]["face_nme_after"],
            "group_nme": v["group_nme"],
            "jaw_pose_deg_after": v["jaw_pose_deg_after"],
            "canon_disp_nose_mean": v["canon_disp_nose_mean"],
            "canon_disp_non_nose_mean": v["canon_disp_non_nose_mean"],
        }
        for k, v in res.items()
        if k != "baseline"
    }
    print(json.dumps(compact, indent=2))
