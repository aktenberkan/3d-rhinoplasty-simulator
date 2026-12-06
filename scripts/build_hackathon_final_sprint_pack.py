"""Generate the final private 2048x2048 hackathon presentation pack & HTML report outside Git."""

from __future__ import annotations

import html
import io
import json
import os
import shutil
import struct
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from ai.flame2023.mesh_export import export_checked
from ai.flame2023.preview_adapter import Flame2023LocalPreviewAdapter
from ai.flame2023.visibility import normals, render_mesh
from scripts.diagnose_hackathon_contour_texture import DEFAULT_PRIVATE_PHOTOS
from scripts.evaluate_p2_p3_texture import render_textured_mesh
from scripts.inspect_london_face_set import private_output

FINAL_PACK_ROOT = Path("/tmp/flame2023-private/hackathon-final-20261206")

VIEWS_2K = [
    ("front", 0.0, False),
    ("right_45", 45.0, False),
    ("left_45", -45.0, False),
    ("right_profile", 90.0, True),
    ("left_profile", -90.0, True),
    ("posterior_head", 180.0, True),
]


def _verify_png_size(path: Path, expected: tuple[int, int] = (2048, 2048)) -> list[int]:
    with Image.open(path) as im:
        dims = [int(im.size[0]), int(im.size[1])]
    if tuple(dims) != expected:
        raise AssertionError(f"{path.name} expected {expected}, got {tuple(dims)}")
    return dims


def _verify_glb_2k(glb_path: Path, expected: tuple[int, int] = (2048, 2048)) -> dict:
    raw = glb_path.read_bytes()
    jlen = struct.unpack_from("<I", raw, 12)[0]
    tree = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    blen = struct.unpack_from("<I", raw, 20 + jlen)[0]
    bin_chunk = raw[28 + jlen : 28 + jlen + blen]
    bv = tree["bufferViews"][tree["images"][0]["bufferView"]]
    offset = int(bv.get("byteOffset", 0))
    img_bytes = bin_chunk[offset : offset + int(bv["byteLength"])]
    with Image.open(io.BytesIO(img_bytes)) as emb:
        emb_size = [int(emb.size[0]), int(emb.size[1])]
    if tuple(emb_size) != expected:
        raise AssertionError(f"{glb_path.name} embedded image expected {expected}, got {tuple(emb_size)}")
    scene = trimesh.load(glb_path, force="scene", process=False)
    mesh = next(iter(scene.geometry.values()))
    return {
        "embedded_texture_dimensions": emb_size,
        "mime_type": tree["images"][0].get("mimeType"),
        "vertex_count": int(len(mesh.vertices)),
        "face_count": int(len(mesh.faces)),
        "uv_valid": bool(mesh.visual.uv is not None and np.isfinite(mesh.visual.uv).all()),
    }


def _annotate(img: np.ndarray, banner: str, color: tuple[int, int, int] = (248, 250, 252)) -> Image.Image:
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    draw.rectangle((0, 0, pil.width, 46), fill=(15, 20, 28))
    draw.text((16, 15), banner, fill=color)
    return pil


def _render_wireframe_2k(verts: np.ndarray, faces: np.ndarray, size: int = 2048) -> np.ndarray:
    clay, _, _, _ = render_mesh(verts, faces, size=size, yaw=0.0)
    center = (verts.max(0) + verts.min(0)) / 2
    view = verts - center
    scale = size * 0.85 / np.ptp(verts, axis=0).max()
    pts = np.column_stack((view[:, 0] * scale + size / 2, -view[:, 1] * scale + size / 2))
    pil = Image.fromarray(clay)
    draw = ImageDraw.Draw(pil)
    for f in faces:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        p0 = (float(pts[a, 0]), float(pts[a, 1]))
        p1 = (float(pts[b, 0]), float(pts[b, 1]))
        p2 = (float(pts[c, 0]), float(pts[c, 1]))
        # Front-face culling in screen space avoids back-of-head wires showing through front.
        if (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]) >= 0:
            continue
        draw.line([p0, p1, p2, p0], fill=(20, 28, 36), width=1)
    return np.asarray(pil)


def _crop_pair(
    raw_im: np.ndarray,
    comp_im: np.ndarray,
    box: tuple[float, float, float, float],
    title: str,
    out_path: Path,
) -> None:
    h, w = raw_im.shape[:2]
    x0, y0 = max(0, int(box[0] * w)), max(0, int(box[1] * h))
    x1, y1 = min(w, int(box[2] * w)), min(h, int(box[3] * h))
    left = Image.fromarray(raw_im[y0:y1, x0:x1]).resize((420, 420), Image.Resampling.BICUBIC)
    right = Image.fromarray(comp_im[y0:y1, x0:x1]).resize((420, 420), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (848, 456), (20, 25, 34))
    canvas.paste(left, (0, 32))
    canvas.paste(right, (428, 32))
    d = ImageDraw.Draw(canvas)
    d.text((10, 8), f"{title} — Observed Only (2K)", fill=(226, 232, 240))
    d.text((438, 8), "Completed Preview (Observed + Synthetic 2K)", fill=(94, 234, 212))
    canvas.save(out_path)


def build_final_sprint_pack(root: Path = FINAL_PACK_ROOT) -> Path:
    """Run final 2K reconstruction + baseline comparison, export 2K renders, closeups & HTML report."""
    private_output(root)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    tex_dir = root / "textures"
    glb_dir = root / "glb"
    r2k_dir = root / "renders_2k"
    close_dir = root / "closeups"
    cmp_dir = root / "comparisons"
    for d in (tex_dir, glb_dir, r2k_dir, close_dir, cmp_dir):
        d.mkdir(parents=True, exist_ok=True, mode=0o700)

    os.environ["FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW"] = "1"
    os.environ["FLAME_PREVIEW_TEXTURE_MODE"] = "hybrid_fullhead"
    os.environ["FLAME_PREVIEW_SEGMENTER_MODEL"] = "/tmp/flame2023-private/models/selfie_multiclass_256x256.tflite"
    os.environ["FLAME_PREVIEW_ATLAS_SIZE"] = "2048"

    base_out = root / "work_baseline"
    final_out = root / "work_final"

    base_adapter = Flame2023LocalPreviewAdapter(
        allow_unverified=True,
        texture_mode="hybrid_fullhead",
        contour_refine=False,
        texture_completion=True,
    )
    base_adapter.reconstruct_subject(
        DEFAULT_PRIVATE_PHOTOS["front"],
        DEFAULT_PRIVATE_PHOTOS["right_45"],
        DEFAULT_PRIVATE_PHOTOS["left_45"],
        output_dir=base_out,
    )
    base_adapter.close()

    e2e_outputs = sorted((root / "e2e" / "runtime" / "outputs").glob("*"))
    if e2e_outputs and (e2e_outputs[0] / "albedo_completed_UNVERIFIED.png").is_file():
        final_out = e2e_outputs[0]
    else:
        final_adapter = Flame2023LocalPreviewAdapter(
            allow_unverified=True,
            texture_mode="hybrid_fullhead",
            contour_refine=True,
            texture_completion=True,
        )
        final_adapter.reconstruct_subject(
            DEFAULT_PRIVATE_PHOTOS["front"],
            DEFAULT_PRIVATE_PHOTOS["right_45"],
            DEFAULT_PRIVATE_PHOTOS["left_45"],
            output_dir=final_out,
        )
        final_adapter.close()

    base_meta = json.loads((base_out / "reconstruction_metadata.json").read_text())
    final_meta = json.loads((final_out / "reconstruction_metadata.json").read_text())

    # Copy & verify 2048x2048 PNG textures.
    tex_map = {
        "albedo_observed_2k.png": final_out / "albedo_UNVERIFIED.png",
        "albedo_completed_2k.png": final_out / "albedo_completed_UNVERIFIED.png",
        "texture_provenance_2k.png": final_out / "texture_provenance_UNVERIFIED.png",
        "texture_coverage_2k.png": final_out / "texture_coverage_UNVERIFIED.png",
    }
    verified_textures = {}
    for dst_name, src_path in tex_map.items():
        dst_path = tex_dir / dst_name
        shutil.copy2(src_path, dst_path)
        verified_textures[dst_name] = _verify_png_size(dst_path, (2048, 2048))

    # Verify observed GLB and also export a completed 2K GLB cleanly for 2K inspection.
    obs_glb_dst = glb_dir / "flame_experimental_observed_2k_UNVERIFIED.glb"
    shutil.copy2(final_out / "flame_experimental_UNVERIFIED.glb", obs_glb_dst)

    scene_f = trimesh.load(obs_glb_dst, force="scene", process=False)
    mesh_f = next(iter(scene_f.geometry.values()))
    verts_f = np.asarray(mesh_f.vertices, dtype=np.float64)
    faces_f = np.asarray(mesh_f.faces, dtype=np.int64)
    uv_gl_f = np.asarray(mesh_f.visual.uv, dtype=np.float64)
    uv_td_f = np.column_stack((uv_gl_f[:, 0], 1.0 - uv_gl_f[:, 1]))
    raw_atlas = np.asarray(Image.open(tex_dir / "albedo_observed_2k.png").convert("RGB"))
    comp_atlas = np.asarray(Image.open(tex_dir / "albedo_completed_2k.png").convert("RGB"))

    comp_glb_dst = glb_dir / "flame_experimental_completed_2k_UNVERIFIED.glb"
    export_checked(comp_glb_dst, verts_f, faces_f, uv_td_f, comp_atlas, normals(verts_f, faces_f))
    verified_glbs = {
        obs_glb_dst.name: _verify_glb_2k(obs_glb_dst, (2048, 2048)),
        comp_glb_dst.name: _verify_glb_2k(comp_glb_dst, (2048, 2048)),
    }

    # Load baseline GLB for paired comparison renders.
    scene_b = trimesh.load(base_out / "flame_experimental_UNVERIFIED.glb", force="scene", process=False)
    mesh_b = next(iter(scene_b.geometry.values()))
    verts_b = np.asarray(mesh_b.vertices, dtype=np.float64)
    faces_b = np.asarray(mesh_b.faces, dtype=np.int64)

    # Render all 6 views at 2048x2048 for clay, observed, completed + 2048x2048 wireframe.
    verified_renders: dict[str, list[int]] = {}
    cached_obs: dict[str, np.ndarray] = {}
    cached_comp: dict[str, np.ndarray] = {}
    cached_clay_f: dict[str, np.ndarray] = {}
    cached_clay_b: dict[str, np.ndarray] = {}

    for vname, yaw, inferred in VIEWS_2K:
        suffix = " (INFERRED - no 90deg/back photo)" if inferred else " (photo-observed sector)"
        clay_f, _, _, _ = render_mesh(verts_f, faces_f, size=2048, yaw=yaw)
        clay_b, _, _, _ = render_mesh(verts_b, faces_b, size=2048, yaw=yaw)
        obs_im = render_textured_mesh(verts_f, faces_f, uv_td_f, faces_f, raw_atlas, size=2048, yaw=yaw)
        comp_im = render_textured_mesh(verts_f, faces_f, uv_td_f, faces_f, comp_atlas, size=2048, yaw=yaw)

        cached_clay_f[vname] = clay_f
        cached_clay_b[vname] = clay_b
        cached_obs[vname] = obs_im
        cached_comp[vname] = comp_im

        c_path = r2k_dir / f"clay_{vname}_2k.png"
        _annotate(clay_f, f"Final Clay (Contour Refined) | {vname}{suffix}").save(c_path)
        verified_renders[c_path.name] = _verify_png_size(c_path, (2048, 2048))

        o_path = r2k_dir / f"observed_{vname}_2k.png"
        _annotate(obs_im, f"Observed Photo Texture Only | {vname}{suffix}").save(o_path)
        verified_renders[o_path.name] = _verify_png_size(o_path, (2048, 2048))

        p_path = r2k_dir / f"completed_{vname}_2k.png"
        _annotate(comp_im, f"Completed Preview (Observed + Synthetic Unseen) | {vname}{suffix}", (94, 234, 212)).save(
            p_path
        )
        verified_renders[p_path.name] = _verify_png_size(p_path, (2048, 2048))

    wire_im = _render_wireframe_2k(verts_f, faces_f, size=2048)
    w_path = r2k_dir / "wireframe_front_2k.png"
    _annotate(wire_im, "Final Topology Wireframe | front (9976 faces / 29928 export vertices)").save(w_path)
    verified_renders[w_path.name] = _verify_png_size(w_path, (2048, 2048))

    # Build paired baseline vs final 6-view clay comparison strip & downsampled preview grids.
    strip_tiles_b = [Image.fromarray(cached_clay_b[v]).resize((360, 360), Image.Resampling.BICUBIC) for v, _, _ in VIEWS_2K]
    strip_tiles_f = [Image.fromarray(cached_clay_f[v]).resize((360, 360), Image.Resampling.BICUBIC) for v, _, _ in VIEWS_2K]
    strip_tiles_c = [Image.fromarray(cached_comp[v]).resize((360, 360), Image.Resampling.BICUBIC) for v, _, _ in VIEWS_2K]
    clay_cmp = Image.new("RGB", (360 * len(VIEWS_2K), 720), (20, 25, 34))
    for i in range(len(VIEWS_2K)):
        clay_cmp.paste(strip_tiles_b[i], (i * 360, 0))
        clay_cmp.paste(strip_tiles_f[i], (i * 360, 360))
    d_cmp = ImageDraw.Draw(clay_cmp)
    d_cmp.text((12, 10), "Previous Baseline (51-pt, shape_prior=0.0001)", fill=(250, 204, 21))
    d_cmp.text((12, 370), "Final Candidate (contour_w=0.30, nose_preserve=20.0)", fill=(94, 234, 212))
    clay_cmp.save(cmp_dir / "baseline_vs_final_clay_6views.png")

    comp_strip = Image.new("RGB", (360 * len(VIEWS_2K), 720), (20, 25, 34))
    for i, (v, _, _) in enumerate(VIEWS_2K):
        comp_strip.paste(Image.fromarray(cached_obs[v]).resize((360, 360), Image.Resampling.BICUBIC), (i * 360, 0))
        comp_strip.paste(strip_tiles_c[i], (i * 360, 360))
    d_tx = ImageDraw.Draw(comp_strip)
    d_tx.text((12, 10), "Observed Texture Only (2K)", fill=(248, 250, 252))
    d_tx.text((12, 370), "Completed Preview 2K (Observed + Smooth Synthetic Head/Neck)", fill=(94, 234, 212))
    comp_strip.save(cmp_dir / "observed_vs_completed_2k_6views.png")

    # Original vs baseline vs final strip across Front, Right +45, Left -45.
    tri_rows = []
    for role in ("front", "right_45", "left_45"):
        orig_im = Image.open(DEFAULT_PRIVATE_PHOTOS[role]).convert("RGB")
        ow, oh = orig_im.size
        sq = min(ow, oh)
        crop_orig = orig_im.crop(((ow - sq) // 2, int((oh - sq) * 0.18), (ow - sq) // 2 + sq, int((oh - sq) * 0.18) + sq))
        t_orig = crop_orig.resize((400, 400), Image.Resampling.BICUBIC)
        t_base = Image.fromarray(cached_clay_b[role]).resize((400, 400), Image.Resampling.BICUBIC)
        t_fin_clay = Image.fromarray(cached_clay_f[role]).resize((400, 400), Image.Resampling.BICUBIC)
        t_fin_comp = Image.fromarray(cached_comp[role]).resize((400, 400), Image.Resampling.BICUBIC)
        row = Image.new("RGB", (1600, 400), (20, 25, 34))
        for idx, tile in enumerate((t_orig, t_base, t_fin_clay, t_fin_comp)):
            row.paste(tile, (idx * 400, 0))
        d_r = ImageDraw.Draw(row)
        d_r.text((10, 8), f"Original Photo ({role}, {ow}x{oh})", fill=(248, 250, 252))
        d_r.text((410, 8), "Baseline Clay", fill=(250, 204, 21))
        d_r.text((810, 8), "Final Clay (Contour + Nose)", fill=(94, 234, 212))
        d_r.text((1210, 8), "Final Completed 2K", fill=(94, 234, 212))
        tri_rows.append(np.asarray(row))
    Image.fromarray(np.vstack(tri_rows)).save(cmp_dir / "original_baseline_final_3views.png")

    # 11 required diagnostic closeups cropped from true 2048x2048 renders.
    closeup_specs = [
        ("closeup_eyes.png", "front", (0.28, 0.25, 0.72, 0.50), "Eyes & Orbital Rim"),
        ("closeup_nose.png", "front", (0.36, 0.34, 0.64, 0.60), "Nose, Bridge & Alar Base"),
        ("closeup_mouth_lower.png", "front", (0.32, 0.48, 0.68, 0.72), "Mouth & Lower Face"),
        ("closeup_jawline.png", "right_45", (0.26, 0.48, 0.68, 0.80), "Jawline Contour (Right +45)"),
        ("closeup_chin_submental.png", "left_45", (0.24, 0.52, 0.66, 0.86), "Chin & Submental (Left -45)"),
        ("closeup_neck_upper_lower.png", "front", (0.22, 0.56, 0.78, 0.94), "Upper & Lower Neck Termination"),
        ("closeup_ear_right.png", "right_profile", (0.28, 0.28, 0.58, 0.66), "Right Ear & Temple"),
        ("closeup_ear_left.png", "left_profile", (0.42, 0.28, 0.72, 0.66), "Left Ear & Temple"),
        ("closeup_retroauricular.png", "right_profile", (0.20, 0.22, 0.55, 0.64), "Retroauricular & Nape Transition"),
        ("closeup_hairline_scalp.png", "front", (0.25, 0.08, 0.75, 0.38), "Forehead Hairline & Scalp"),
        ("closeup_posterior_head.png", "posterior_head", (0.18, 0.10, 0.82, 0.88), "Posterior Scalp & Neck"),
    ]
    for fname, view_key, box, title in closeup_specs:
        _crop_pair(cached_obs[view_key], cached_comp[view_key], box, title, close_dir / fname)

    # Read optional E2E report if already run.
    e2e_report_path = root / "e2e" / "report.json"
    e2e_report = json.loads(e2e_report_path.read_text()) if e2e_report_path.is_file() else {}
    geom_ab_path = root / "geometry_ab" / "ab_summary.json"
    geom_ab = json.loads(geom_ab_path.read_text()) if geom_ab_path.is_file() else {}

    report = {
        "root_dir": str(root),
        "production_allowed": False,
        "editable_mesh_clinical": False,
        "experimental_nose_preview_mode": "normalized_preview_units_landmark_gated",
        "mm_to_world": None,
        "source_views": final_meta.get("source_views"),
        "not_provided_views": final_meta.get("not_provided_views"),
        "source_image_dimensions": final_meta.get("texture", {}).get("source_image_dimensions"),
        "verified_textures_2k": verified_textures,
        "verified_glbs_2k": verified_glbs,
        "verified_renders_2k": verified_renders,
        "timings": final_meta.get("timings"),
        "contour_refinement": final_meta.get("contour_refinement"),
        "geometry_ab": geom_ab,
        "baseline_shape_norm": base_meta.get("shape_norm"),
        "final_shape_norm": final_meta.get("shape_norm"),
        "texture_coverage": final_meta.get("texture"),
        "texture_completion": {
            k: v
            for k, v in final_meta.get("texture_completion", {}).items()
            if k != "diagnostic_classes"
        },
        "mesh_integrity": final_meta.get("mesh_integrity"),
        "e2e_report": e2e_report,
    }
    (root / "report.json").write_text(json.dumps(report, indent=2))

    cr = final_meta.get("contour_refinement", {})
    bc = cr.get("before_contour", {})
    ac = cr.get("after_contour", {})
    tc = final_meta.get("texture_completion", {})
    tim = final_meta.get("timings", {})

    html_doc = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>Final Hackathon Sprint Acceptance Report — Pending Berkan Review</title>
<style>
  body{{max-width:1480px;margin:28px auto;padding:0 20px;background:#121720;color:#e8ecf2;font:15px/1.55 system-ui}}
  h1,h2,h3{{color:#f8fafc}} h2{{margin-top:34px;border-bottom:1px solid #334155;padding-bottom:6px}}
  .banner{{padding:14px 18px;background:#2b2316;border-left:4px solid #f59e0b;margin:14px 0}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}}
  figure{{margin:0;background:#1b222d;padding:10px;border-radius:8px}}
  figcaption{{font-size:13px;color:#cbd5e1;margin-top:6px}}
  img{{max-width:100%;height:auto;border-radius:4px}}
  table{{border-collapse:collapse;width:100%;margin:12px 0;font-variant-numeric:tabular-nums}}
  th,td{{border:1px solid #3b4658;padding:8px 10px;text-align:left}} th{{background:#1e2634}}
  code{{background:#0f141c;padding:2px 5px;border-radius:4px;font-size:13px}}
</style>
<h1>Final Hackathon Sprint — 2K Visual & Technical Acceptance Report</h1>
<div class="banner">
  <strong>Experimental Local Demo Only</strong> —
  <code>production_allowed=False</code> · <code>mm_to_world=None</code> ·
  <code>source_views={html.escape(str(final_meta.get("source_views")))}</code> ·
  <code>not_provided_views={html.escape(str(final_meta.get("not_provided_views")))}</code>
  <br>Profile (90 deg) and posterior geometry/texture are <strong>inferred or synthetically completed visual approximations</strong>.
  6-tool nose adjustments run in <strong>normalized preview units</strong> (never calibrated mm) strictly for interactive preview.
</div>

<h2>1. Verified 2048x2048 Assets &amp; Metrics</h2>
<table>
  <tr><th>Metric</th><th>Value</th></tr>
  <tr><td>2K Textures Verified</td><td>{", ".join(f"{k}: {v[0]}x{v[1]}" for k, v in verified_textures.items())}</td></tr>
  <tr><td>2K GLB Embedded Images</td><td>{", ".join(f"{k}: {v['embedded_texture_dimensions'][0]}x{v['embedded_texture_dimensions'][1]} ({v['vertex_count']}v/{v['face_count']}f)" for k, v in verified_glbs.items())}</td></tr>
  <tr><td>2K View Renders</td><td>{len(verified_renders)} PNG files verified at 2048x2048</td></tr>
  <tr><td>Face Contour Symmetric Error</td><td>{bc.get("mean_symmetric_iod")} IOD ({bc.get("mean_symmetric_px")} px) &rarr; {ac.get("mean_symmetric_iod")} IOD ({ac.get("mean_symmetric_px")} px)</td></tr>
  <tr><td>Nose NME Preservation / Canon Drift</td><td>{cr.get("nose_nme_before")} &rarr; {cr.get("nose_nme_after")} ({cr.get("nose_nme_relative_change_pct")}%) / mean {cr.get("nose_canon_mean_drift_rel")}</td></tr>
  <tr><td>Texture Provenance Breakdown</td><td>Observed={round(tc.get("observed_fraction", 0)*100, 1)}% · AltView={round(tc.get("alternate_view_fraction", 0)*100, 1)}% · Synthetic={round(tc.get("synthetic_fraction", 0)*100, 1)}% · Excluded/Unobs={round(tc.get("unobserved_fraction", 0)*100, 1)}%</td></tr>
  <tr><td>Backend Timing (2048x2048)</td><td>Total {round(tim.get("total_backend_ms", 0)/1000, 2)}s (Fit {round(tim.get("multiview_fit_ms", 0)/1000, 2)}s, Bake {round(tim.get("texture_ms", 0)/1000, 2)}s, Complete {round(tim.get("texture_completion_ms", 0)/1000, 2)}s)</td></tr>
</table>

<h2>2. Original vs Baseline vs Final Candidate</h2>
<figure><img src="comparisons/original_baseline_final_3views.png"><figcaption>Original Photos vs Previous Baseline Clay vs Final Contour+Nose Clay vs Completed 2K</figcaption></figure>
<figure style="margin-top:12px"><img src="comparisons/baseline_vs_final_clay_6views.png"><figcaption>Baseline vs Final Clay across 6 views (profiles &amp; back inferred from 3 input views)</figcaption></figure>
<figure style="margin-top:12px"><img src="comparisons/observed_vs_completed_2k_6views.png"><figcaption>Observed 2K Texture vs Completed 2K Preview across 6 views</figcaption></figure>

<h2>3. Diagnostic Close-ups (Raw 2K Observed vs Completed 2K Preview)</h2>
<div class="grid">
  {"".join(f'<figure><img src="closeups/{fn}"><figcaption>{html.escape(t)}</figcaption></figure>' for fn, _, _, t in closeup_specs)}
</div>

<h2>4. Atlas Provenance &amp; Coverage Maps (2048x2048)</h2>
<div class="grid">
  <figure><img src="textures/albedo_observed_2k.png"><figcaption>albedo_observed_2k.png (2048x2048)</figcaption></figure>
  <figure><img src="textures/albedo_completed_2k.png"><figcaption>albedo_completed_2k.png (2048x2048)</figcaption></figure>
  <figure><img src="textures/texture_provenance_2k.png"><figcaption>texture_provenance_2k.png (Green=Observed, Blue=AltView, Orange=Synthetic, Purple=Excluded)</figcaption></figure>
  <figure><img src="textures/texture_coverage_2k.png"><figcaption>texture_coverage_2k.png (7-class diagnostic coverage)</figcaption></figure>
</div>
</html>
"""
    html_path = root / "index.html"
    html_path.write_text(html_doc)
    print(f"Wrote final sprint pack to: {root}")
    print(f"Verified 2K textures: {verified_textures}")
    print(f"Verified 2K GLBs: {verified_glbs}")
    print(f"Verified 2K renders count: {len(verified_renders)}")
    return html_path


if __name__ == "__main__":
    build_final_sprint_pack()
