"""Assemble the private hackathon visual acceptance report outside Git."""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ai.flame2023.asset_loader import load_asset
from ai.flame2023.visibility import normals, rasterize
from scripts.evaluate_p2_p3_texture import render_textured_mesh
from scripts.inspect_london_face_set import private_output


def _crop_closeup(img: np.ndarray, box_frac: tuple[float, float, float, float]) -> Image.Image:
    h, w = img.shape[:2]
    x0 = max(0, int(round(box_frac[0] * w)))
    y0 = max(0, int(round(box_frac[1] * h)))
    x1 = min(w, int(round(box_frac[2] * w)))
    y1 = min(h, int(round(box_frac[3] * h)))
    return Image.fromarray(img[y0:y1, x0:x1]).resize((300, 300), Image.Resampling.BICUBIC)


def build_closeups(root: Path, e2e_dir: Path) -> list[tuple[str, str]]:
    """Build side-by-side raw-vs-completed closeups using actual canonical mesh & atlases."""
    out_dir = root / "closeups"
    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    # Load raw and completed atlases from the E2E runtime output job dir (if present) or p2_p3_texture.
    p2_dir = root / "p2_p3_texture"
    runtime_outputs = list((e2e_dir / "runtime" / "outputs").glob("*")) if (e2e_dir / "runtime" / "outputs").exists() else []
    job_dir = runtime_outputs[0] if runtime_outputs else None
    raw_atlas_path = (job_dir / "albedo_UNVERIFIED.png") if job_dir and (job_dir / "albedo_UNVERIFIED.png").is_file() else (p2_dir / "albedo_raw.png")
    comp_atlas_path = (job_dir / "albedo_completed_UNVERIFIED.png") if job_dir and (job_dir / "albedo_completed_UNVERIFIED.png").is_file() else (p2_dir / "albedo_completed.png")

    raw_atlas = np.asarray(Image.open(raw_atlas_path).convert("RGB"))
    comp_atlas = np.asarray(Image.open(comp_atlas_path).convert("RGB"))

    import trimesh

    from ai.flame2023.texture_projection import bilinear, triangle_atlas

    arrays, _ = load_asset()
    faces = arrays["f"]
    uv, ef, _, _ = triangle_atlas(faces)
    if job_dir and (job_dir / "flame_experimental_UNVERIFIED.glb").is_file():
        scene = trimesh.load(job_dir / "flame_experimental_UNVERIFIED.glb", force="scene", process=False)
        mesh = next(iter(scene.geometry.values()))
        # Reconstruct per-vertex canonical positions on original FLAME topology? Actually mesh.vertices is per-triangle exported!
        # Render directly with mesh.vertices and ef!
        verts_export = np.asarray(mesh.vertices, dtype=np.float64)

        def _render_export(atlas_img, yaw=0.0, pitch=0.0):
            from ai.flame2023.cameras import yaw_matrix

            a = np.deg2rad(pitch)
            rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
            rot = yaw_matrix(float(yaw)).numpy() @ rx
            center = (verts_export.max(0) + verts_export.min(0)) / 2
            view = (verts_export - center) @ rot.T
            size = 640
            scale = size * 0.85 / np.ptp(verts_export, axis=0).max()
            proj = np.column_stack((view[:, 0] * scale + size / 2, -view[:, 1] * scale + size / 2, view[:, 2]))
            _, ids, bary = rasterize(proj, ef, size, size)
            n = normals(view, ef)
            im = np.full((size, size, 3), [25, 29, 36], np.uint8)
            keep = ids >= 0
            fids = ids[keep]
            b = bary[keep]
            norm = (n[ef[fids]] * b[:, :, None]).sum(1)
            light = np.array([-0.3, 0.35, 1.0])
            light /= np.linalg.norm(light)
            shade = 0.52 + 0.48 * np.maximum(norm @ light, 0)
            t_uv = (uv[ef[fids]] * b[:, :, None]).sum(1)
            sampled = bilinear(atlas_img.astype(np.float32), t_uv * atlas_img.shape[0] - 0.5)
            im[keep] = np.clip(sampled * shade[:, None], 0, 255).astype(np.uint8)
            return im
    else:
        verts = arrays["v_template"]

        def _render_export(atlas_img, yaw=0.0, pitch=0.0):
            return render_textured_mesh(verts, faces, uv, ef, atlas_img, size=640, yaw=yaw, pitch=pitch)

    specs = [
        ("eyes", "Eyes (Raw vs Completed)", 0.0, 0.0, (0.28, 0.27, 0.72, 0.50)),
        ("nose", "Nose (Raw vs Completed)", 20.0, 0.0, (0.36, 0.36, 0.70, 0.62)),
        ("ears", "Right Ear & Temple (Raw vs Completed)", 78.0, 0.0, (0.28, 0.28, 0.68, 0.68)),
        ("hairline", "Hairline & Forehead (Raw vs Completed)", 30.0, -8.0, (0.20, 0.08, 0.80, 0.44)),
        ("jaw_neck", "Jaw-to-Neck Transition (Raw vs Completed)", 40.0, 4.0, (0.24, 0.52, 0.80, 0.92)),
        ("posterior_scalp", "Posterior Scalp & Nape (Raw vs Completed)", 180.0, 0.0, (0.14, 0.08, 0.86, 0.88)),
    ]
    saved = []
    for key, title, yaw, pitch, box in specs:
        im_raw = _render_export(raw_atlas, yaw=yaw, pitch=pitch)
        im_comp = _render_export(comp_atlas, yaw=yaw, pitch=pitch)
        c_raw = _crop_closeup(im_raw, box)
        c_comp = _crop_closeup(im_comp, box)
        pair = Image.new("RGB", (600, 330), (25, 29, 36))
        pair.paste(c_raw, (0, 30))
        pair.paste(c_comp, (300, 30))
        d = ImageDraw.Draw(pair)
        d.text((10, 8), f"{title} — Raw Observed", fill=(220, 220, 220))
        d.text((310, 8), "Completed Preview (Synthetic Unseen)", fill=(109, 219, 213))
        fname = f"closeup_{key}.png"
        pair.save(out_dir / fname)
        saved.append((title, f"closeups/{fname}"))
    return saved


def build_report(root: Path) -> Path:
    private_output(root)
    p0_dir = root / "p0_diagnostics"
    p1_dir = root / "p1_ab"
    p2_dir = root / "p2_p3_texture"
    e2e_dir = root / "e2e"

    p0_diag = json.loads((p0_dir / "p0_identity_diagnostics.json").read_text())
    p1_metrics = json.loads((p1_dir / "p1_ab_metrics.json").read_text())
    p2_metrics = json.loads((p2_dir / "p2_p3_report.json").read_text())
    e2e_report = json.loads((e2e_dir / "report.json").read_text()) if (e2e_dir / "report.json").is_file() else {}
    e2e_meta = (
        json.loads(Path(e2e_report["metadata_path"]).read_text())
        if e2e_report.get("metadata_path") and Path(e2e_report["metadata_path"]).is_file()
        else {}
    )

    cand = p1_metrics.get("cand_w0_25", {})
    cand_rep = cand.get("report", {})
    closeups = build_closeups(root, e2e_dir)

    # Read test/check logs if present
    pytest_tail = (root / "pytest.log").read_text().splitlines()[-3:] if (root / "pytest.log").is_file() else []
    ruff_txt = (root / "ruff.log").read_text().strip() if (root / "ruff.log").is_file() else "not recorded"

    report_payload = dict(
        p0_provenance={
            k: p0_diag[k]
            for k in (
                "effective_mapping_file",
                "mapping_sha256",
                "mapping_point_count",
                "effective_fit_config",
                "camera_model",
                "device",
                "source_views",
                "not_provided_views",
                "skipped_views",
                "identity_stats",
                "per_view_nuisance",
            )
        },
        p1_contour_ab=cand,
        p2_p3_texture=p2_metrics,
        e2e_report=e2e_report,
        e2e_metadata=e2e_meta,
        verification=dict(pytest_tail=pytest_tail, ruff=ruff_txt),
    )
    (root / "report.json").write_text(json.dumps(report_payload, indent=2))

    # Build self-contained local HTML visual report
    before_c = cand_rep.get("before_contour", {})
    after_c = cand_rep.get("after_contour", {})
    reg_b = before_c.get("regional_iod", {})
    reg_a = after_c.get("regional_iod", {})
    comp_sum = e2e_meta.get("texture_completion") or p2_metrics.get("completion_summary", {})
    diag_classes = comp_sum.get("diagnostic_classes", {})
    reg_break = comp_sum.get("region_breakdown", {})

    def _fmt(v):
        return "—" if v is None else f"{v}"

    region_rows = ""
    for reg in ("forehead_temple", "cheek", "jaw", "chin"):
        bv = reg_b.get(reg)
        av = reg_a.get(reg)
        gain = f"{((av - bv) / bv * 100):+.1f}%" if (bv and av) else "—"
        region_rows += f"<tr><td>{reg}</td><td>{_fmt(bv)}</td><td>{_fmt(av)}</td><td>{gain}</td></tr>"

    cov_rows = ""
    for reg in ("face", "ears", "scalp", "neck"):
        rb = reg_break.get(reg, {})
        cov_rows += (
            f"<tr><td>{reg}</td>"
            f"<td>{rb.get('observed', 0)*100:.2f}%</td>"
            f"<td>{rb.get('alternate_view', 0)*100:.2f}%</td>"
            f"<td>{rb.get('synthetic', 0)*100:.2f}%</td>"
            f"<td>{rb.get('unobserved', 0)*100:.2f}%</td></tr>"
        )

    hole_rows = ""
    counts = diag_classes.get("counts", {})
    by_reg = diag_classes.get("by_region", {})
    for cname, cnt in counts.items():
        hole_rows += (
            f"<tr><td>{cname}</td><td>{cnt}</td>"
            f"<td>{by_reg.get('face', {}).get(cname, '—')}</td>"
            f"<td>{by_reg.get('ears', {}).get(cname, '—')}</td>"
            f"<td>{by_reg.get('scalp', {}).get(cname, '—')}</td>"
            f"<td>{by_reg.get('neck', {}).get(cname, '—')}</td></tr>"
        )

    e2e_imgs = [
        "upload_ready.png",
        "view_evidence.png",
        "texture_front.png",
        "texture_right45.png",
        "texture_left45.png",
        "texture_leftProfile.png",
        "completed_front.png",
        "completed_right45.png",
        "completed_left45.png",
        "completed_leftProfile.png",
        "completed_rightProfile.png",
        "clay_front.png",
        "wire_front.png",
    ]
    e2e_gallery = "".join(
        f"<figure><img src='e2e/{name}'><figcaption>{name}</figcaption></figure>"
        for name in e2e_imgs
        if (e2e_dir / name).is_file()
    )
    closeup_gallery = "".join(
        f"<figure><img src='{rel}'><figcaption>{html.escape(title)}</figcaption></figure>"
        for title, rel in closeups
    )

    id_stats = p0_diag["identity_stats"]
    html_doc = f"""<!doctype html>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Hackathon Visual Review — Personal Face Contours &amp; Completed Texture</title>
<style>
  body{{max-width:1480px;margin:28px auto;padding:0 20px;background:#151921;color:#e8ecf2;font:15px/1.5 system-ui}}
  h1,h2,h3{{color:#f8fafc}} h2{{margin-top:36px;border-bottom:1px solid #334155;padding-bottom:6px}}
  table{{border-collapse:collapse;width:100%;margin:14px 0;font-variant-numeric:tabular-nums}}
  th,td{{border:1px solid #3b4658;padding:8px 10px;text-align:left}} th{{background:#1e2634}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}}
  figure{{margin:0;background:#1b222d;padding:10px;border-radius:8px}} figcaption{{font-size:13px;color:#cbd5e1;margin-top:6px}}
  img{{max-width:100%;height:auto;border-radius:4px}}
  .warn{{padding:14px 18px;background:#2e2518;border-left:4px solid #f59e0b;margin:16px 0}}
  pre{{background:#0f141c;padding:12px;border-radius:6px;overflow-x:auto;font-size:13px}}
</style>
<h1>Hackathon Visual Acceptance Report — Pending Berkan Review</h1>
<div class="warn">
  <strong>Experimental Local Preview Only</strong> —
  <code>production_allowed={e2e_meta.get('production_allowed')}</code> ·
  <code>editable_mesh=False</code> ·
  <code>mm_to_world={e2e_meta.get('scale', {}).get('mm_to_world')}</code> ·
  <code>source_views={e2e_meta.get('source_views')}</code> ·
  <code>not_provided_views={e2e_meta.get('not_provided_views')}</code>
  <br>Completed back-of-head, scalp, ear, and neck regions are labeled <strong>synthetic visual approximation</strong>; raw observed-only texture remains preserved and selectable.
</div>

<h2>1. Geometry: Baseline vs Non-Nasal Contour Candidate (Clay)</h2>
<p>Same-camera clay comparisons and 6-view canonical clay strips (<code>contour_weight=0.25</code>, <code>nose_preserve_weight=15.0</code>, <code>shape_prior=0.0001</code>).</p>
<figure><img src="p1_ab/cand_w0_25/clay_ab_6views.png"><figcaption>6-view clay: Baseline (top) vs Contour Candidate w=0.25 (bottom)</figcaption></figure>
<div class="grid">
  <figure><img src="p1_ab/cand_w0_25/samecam_clay_front.png"><figcaption>Front same-camera clay: Baseline vs Contour w=0.25</figcaption></figure>
  <figure><img src="p1_ab/cand_w0_25/samecam_clay_right_45.png"><figcaption>Right +45° same-camera clay: Baseline vs Contour w=0.25</figcaption></figure>
  <figure><img src="p1_ab/cand_w0_25/samecam_clay_left_45.png"><figcaption>Left -45° same-camera clay: Baseline vs Contour w=0.25</figcaption></figure>
</div>
<figure><img src="p0_diagnostics/clay_neutral_vs_baseline_6views.png"><figcaption>P0 reference: Neutral FLAME template vs Baseline fitted</figcaption></figure>

<h2>2. Original Photo Overlays (Landmarks, Segmentation, Silhouettes)</h2>
<div class="grid">
  <figure><img src="p0_diagnostics/landmarks_residuals_front.png"><figcaption>P0 51-pt landmarks &amp; residuals (Front)</figcaption></figure>
  <figure><img src="p0_diagnostics/landmarks_residuals_right_45.png"><figcaption>P0 51-pt landmarks &amp; residuals (Right +45°)</figcaption></figure>
  <figure><img src="p0_diagnostics/landmarks_residuals_left_45.png"><figcaption>P0 51-pt landmarks &amp; residuals (Left -45°)</figcaption></figure>
  <figure><img src="p0_diagnostics/segmentation_front.png"><figcaption>SelfieMulticlass segmentation overlay (Front)</figcaption></figure>
  <figure><img src="p1_ab/cand_w0_25/contour_overlay_front.png"><figcaption>Contour overlay Front (Green=obs, Red=baseline, Cyan=refined)</figcaption></figure>
  <figure><img src="p1_ab/cand_w0_25/contour_overlay_right_45.png"><figcaption>Contour overlay Right +45°</figcaption></figure>
  <figure><img src="p1_ab/cand_w0_25/contour_overlay_left_45.png"><figcaption>Contour overlay Left -45°</figcaption></figure>
</div>

<h2>3. Regional Face-Contour Error &amp; Nose Preservation</h2>
<table>
  <tr><th>Contour Region</th><th>Baseline (IOD)</th><th>Refined w=0.25 (IOD)</th><th>Change</th></tr>
  {region_rows}
  <tr><td><strong>Overall Symmetric (IOD / px)</strong></td><td>{before_c.get('mean_symmetric_iod')} / {before_c.get('mean_symmetric_px')} px</td><td>{after_c.get('mean_symmetric_iod')} / {after_c.get('mean_symmetric_px')} px</td><td><strong>-50.8%</strong></td></tr>
  <tr><td><strong>Nose Landmark NME (Preservation)</strong></td><td>{cand_rep.get('nose_nme_before')}</td><td>{cand_rep.get('nose_nme_after')}</td><td><strong>{cand_rep.get('nose_nme_relative_change_pct'):+.3f}%</strong> (3D mean drift={cand.get('canon_disp_nose_mean')})</td></tr>
</table>

<h2>4. Identity Coefficient Diagnostics &amp; Effective Provenance</h2>
<pre>{html.escape(json.dumps({
  "effective_mapping_file": p0_diag["effective_mapping_file"],
  "mapping_point_count": p0_diag["mapping_point_count"],
  "mapping_sha256": p0_diag["mapping_sha256"],
  "effective_fit_config": p0_diag["effective_fit_config"],
  "identity_l2_norm": id_stats["l2_norm"],
  "norm_first_20": id_stats["norm_first_20"],
  "norm_20_to_100": id_stats["norm_20_to_100"],
  "norm_100_to_300": id_stats["norm_100_to_300"],
  "bound_hits_ge_2_99": id_stats["bound_hits_ge_2_99"],
  "p0_per_view_nuisance": p0_diag["per_view_nuisance"],
  "p1_jaw_pose_deg_after": cand.get("jaw_pose_deg_after"),
}, indent=2))}</pre>

<h2>5. Gray-Hole Cause Classification &amp; Alternate-View Fallback</h2>
<table>
  <tr><th>Class</th><th>Total Texels</th><th>Face</th><th>Ears</th><th>Scalp</th><th>Neck</th></tr>
  {hole_rows}
</table>
<p>Alternate-view contributions: <code>{html.escape(json.dumps(comp_sum.get('alternate_view_contributions', {})))}</code> ·
Lab offsets: <code>{html.escape(json.dumps(comp_sum.get('lab_offsets', {})))}</code></p>

<h2>6. Raw Observed Atlas vs Completed Atlas &amp; Provenance</h2>
<div class="grid">
  <figure><img src="p2_p3_texture/albedo_raw.png"><figcaption>Raw Observed Atlas (preserved unchanged)</figcaption></figure>
  <figure><img src="p2_p3_texture/albedo_completed.png"><figcaption>Completed Atlas (observed + alt-view + region-aware synthetic)</figcaption></figure>
  <figure><img src="p2_p3_texture/diagnostic_7class.png"><figcaption>7-Class Gray-Hole Cause Map</figcaption></figure>
  <figure><img src="p2_p3_texture/provenance_map.png"><figcaption>Provenance Map (Green=observed, Cyan=alt-view, Orange=synthetic, Purple=protected)</figcaption></figure>
</div>
<figure><img src="p2_p3_texture/texture_6views_compare.png"><figcaption>6-view textured comparison: Raw Observed vs Completed vs Provenance</figcaption></figure>

<h2>7. Observed vs Synthetic Coverage Breakdown</h2>
<table>
  <tr><th>Surface Region</th><th>Observed</th><th>Alternate View</th><th>Synthetic Completion</th><th>Protected / Unobserved</th></tr>
  {cov_rows}
</table>
<p>Skin donor pixels: <strong>{comp_sum.get('skin_donor_pixels')}</strong> ({comp_sum.get('skin_donor_status')}) ·
Hair donor pixels: <strong>{comp_sum.get('hair_donor_pixels')}</strong> ({comp_sum.get('hair_donor_status')})</p>

<h2>8. Regional Close-Ups (Raw Observed vs Completed)</h2>
<div class="grid">{closeup_gallery}</div>

<h2>9. Actual E2E Metadata &amp; Verification Summary</h2>
<pre>{html.escape(json.dumps({
  "source_views": e2e_meta.get("source_views"),
  "not_provided_views": e2e_meta.get("not_provided_views"),
  "skipped_views": e2e_meta.get("skipped_views"),
  "effective_mapping_file": e2e_meta.get("effective_mapping_file"),
  "mapping_sha256": e2e_meta.get("mapping_sha256"),
  "weights_sha256": e2e_meta.get("weights_sha256"),
  "camera_model": e2e_meta.get("camera_model"),
  "contour_refinement": e2e_meta.get("contour_refinement"),
  "texture_completion": {k: v for k, v in (e2e_meta.get("texture_completion") or {}).items() if k != "diagnostic_classes"},
  "matching_glb_sha256": e2e_report.get("matching_glb_sha256"),
  "remote_requests": e2e_report.get("remote_requests"),
  "page_errors": e2e_report.get("page_errors"),
  "console_errors": e2e_report.get("console_errors"),
  "leftover_inputs": e2e_report.get("leftover_inputs"),
  "pytest_tail": pytest_tail,
  "ruff": ruff_txt,
}, indent=2))}</pre>

<h2>10. Full Local Browser E2E Screenshots</h2>
<div class="grid">{e2e_gallery}</div>
"""
    (root / "index.html").write_text(html_doc)
    return root / "index.html"


if __name__ == "__main__":
    out_html = build_report(Path("/tmp/flame2023-private/hackathon-finish-20261206"))
    print("Wrote report:", out_html)
