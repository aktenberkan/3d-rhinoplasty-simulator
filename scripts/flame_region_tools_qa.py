"""Private official-template engineering QA; no personal reconstruction or calibrated mm."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ai.flame2023.asset_loader import load_asset, sha256_file
from ai.flame2023.mesh_export import export_checked
from ai.flame2023.provenance import code_provenance, runtime_provenance
from ai.flame2023.region_compiler import compile_candidates
from ai.flame2023.texture_projection import triangle_atlas
from ai.flame2023.validation import mesh_integrity
from ai.flame2023.visibility import normals, render_mesh
from geometry.deform import LIMITS, apply_nose_modifications_with_report
from geometry.export import load_editable_glb
from geometry.nose_regions import RegionMasks, mesh_identity
from scripts.flame_nose_mapping_qa import ROI_COLORS
from scripts.inspect_london_face_set import private_output

VIEWS = [
    ("front", 0, 0),
    ("right45", 45, 0),
    ("left45", -45, 0),
    ("right_profile", 90, 0),
    ("left_profile", -90, 0),
    ("underside", 0, -55),
]


def sheet(path, v, f, title, weights=None):
    size = 384
    output = Image.new("RGB", (size * 3, size * 2))
    colors = np.full((len(v), 3), [190, 183, 174], float)
    if weights is not None:
        for name, w in weights.items():
            colors = colors * (1 - 0.65 * w[:, None]) + np.asarray(ROI_COLORS[name]) * 0.65 * w[:, None]
    for i, (name, yaw, pitch) in enumerate(VIEWS):
        rgb, ids, bary, _ = render_mesh(v, f, size, yaw, pitch)
        if weights is not None:
            valid = ids >= 0
            rgb[valid] = np.clip(
                0.75 * (colors[f[ids[valid]]] * bary[valid, :, None]).sum(1) + 0.25 * rgb[valid], 0, 255
            )
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        draw.text((8, 8), "UNVERIFIED TEMPLATE | " + name, fill="white")
        draw.text((8, 26), title, fill="white")
        draw.text((8, 44), "Engineering units; NOT calibrated mm", fill="white")
        output.paste(image, ((i % 3) * size, (i // 3) * size))
    output.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--raw-weights", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = private_output(Path(args.output) / "report.json").parent
    arrays, asset = load_asset()
    mapping = json.loads(Path(args.mapping).read_text())
    if mapping.get("model_sha256") != asset["weights_sha256"]:
        raise ValueError("mapping model hash mismatch")
    lm = {p["name"]: p["vertex_index"] for p in mapping["points"]}
    with np.load(args.raw_weights, allow_pickle=False) as archive:
        masks, doc = compile_candidates(arrays["v_template"], arrays["f"], dict(archive), lm)
    v, f = arrays["v_template"], arrays["f"]
    uv, ef, source, atlas_size = triangle_atlas(f, cell=8)
    baseline_path = out / "template_UNVERIFIED.glb"
    export_checked(
        baseline_path,
        v[source],
        ef,
        uv,
        np.full((atlas_size, atlas_size, 3), 170, np.uint8),
        normals(v, f)[source],
    )
    _, mesh = load_editable_glb(baseline_path)
    bv, bf = mesh.vertices.copy(), mesh.faces.copy()
    occurrences = {i: np.flatnonzero(source == i) for i in range(len(v))}
    pairs = []
    for a, b in masks.width_pairs:
        if len(occurrences[a]) != len(occurrences[b]):
            raise ValueError("active mirror seam multiplicity mismatch")
        pairs.extend(zip(occurrences[a], occurrences[b]))
    fixed = np.concatenate([occurrences[i] for i in masks.width_fixed_vertices])
    vh, th = mesh_identity(bv, bf)
    expanded = RegionMasks(
        bv,
        bf,
        {k: a[source] for k, a in masks.items()},
        pivot=bv[occurrences[lm["subnasale"]][0]],
        centerline_x=0,
        vertex_order_hash=vh,
        topology_id=th,
        width_pairs=np.array(pairs),
        width_fixed_vertices=fixed,
    )
    # Diagnostic scale injection is local to this script. No API metadata is calibrated.
    engineering_scale = float(np.ptp(v[:, 1]) * 0.001)
    report = dict(
        code=code_provenance(),
        runtime=runtime_provenance(),
        reference_kind="official_template_mask_geometry_QA_not_person",
        review_status="unverified",
        production_allowed=False,
        mm_to_world=None,
        test_only_world_units_per_nominal_unit=engineering_scale,
        model_sha256=asset["weights_sha256"],
        source_mapping_sha256=sha256_file(args.mapping),
        template_integrity=mesh_integrity(v, f),
        final_vertex_order_hash=vh,
        final_topology_id=th,
        compiler=doc,
        cases={},
    )
    sheet(out / "regions_six_views.unverified.png", v, f, "Compiled region candidates", masks)
    sheet(out / "baseline_six_views.unverified.png", v, f, "Baseline; coordinates preserved")
    changed = {}
    for parameter in LIMITS:
        params = dict.fromkeys(LIMITS, 0.0)
        params[parameter] = 2.0 if parameter == "tip_rotation_deg" else 1.0
        edited, diagnostic = apply_nose_modifications_with_report(bv, bf, expanded, params, engineering_scale)
        np.testing.assert_array_equal(bv, mesh.vertices)
        replay, _ = apply_nose_modifications_with_report(bv, bf, expanded, params, engineering_scale)
        np.testing.assert_array_equal(edited, replay)
        unique = v.astype(np.float32).copy()
        for original, copies in occurrences.items():
            np.testing.assert_array_equal(
                edited[copies], np.broadcast_to(edited[copies[0]], (len(copies), 3))
            )
            unique[original] = edited[copies[0]]
        active_names = {
            "dorsal_hump_mm": ["dorsal_hump"],
            "tip_projection_mm": ["tip"],
            "tip_rotation_deg": ["tip"],
            "tip_width_mm": ["tip"],
            "alar_width_mm": ["alar_left", "alar_right"],
            "bridge_width_mm": ["bridge"],
        }[parameter]
        active = np.any(np.stack([expanded[k] > 0 for k in active_names]), axis=0)
        np.testing.assert_array_equal(edited[~active], bv[~active])
        if parameter.endswith("width_mm"):
            np.testing.assert_array_equal(edited[fixed, 0], bv[fixed, 0])
            a, b = expanded.width_pairs.T
            delta = edited.astype(float) - bv
            np.testing.assert_allclose(delta[a, 0], -delta[b, 0], atol=1e-8)
        integrity = mesh_integrity(edited, bf, bv)
        assert (
            integrity["collapsed_faces"]
            == integrity["inverted_relative_to_reference"]
            == integrity["invalid_vertex_normals"]
            == 0
        )
        moved = int(np.count_nonzero(np.any(edited != bv, axis=1)))
        assert moved > 0
        path = out / (parameter + "_UNVERIFIED.glb")
        export_checked(
            path,
            edited,
            bf,
            uv,
            np.full((atlas_size, atlas_size, 3), 170, np.uint8),
            normals(unique, f)[source],
        )
        sheet(out / (parameter + ".unverified.png"), unique, f, parameter + " = " + str(params[parameter]))
        changed[parameter] = moved
        report["cases"][parameter] = dict(
            moved_export_vertices=moved,
            diagnostic=diagnostic,
            integrity=integrity,
            exported_sha256=sha256_file(path),
            uv_seams_coincident=True,
            outside_support_unchanged=True,
            baseline_replay_identical=True,
        )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    links = "".join(f'<li><a href="{p.name}">{p.name}</a></li>' for p in sorted(out.glob("*.png")))
    (out / "index.html").write_text(
        '<meta charset="utf-8"><h1>UNVERIFIED FLAME template geometry QA</h1>'
        "<p>Engineering test units only. No anatomy approval, clinical scale or personal likeness evidence.</p>"
        '<p><a href="../surface_picker.html">Review landmark positions and vertex coordinates</a> | '
        '<a href="../index.html">Individual landmark sheets</a></p>'
        '<p>ROI colors: hump red; tip yellow; left alar green; right alar blue; bridge purple.</p><ul>'
        + links
        + "</ul>"
    )
    print(json.dumps(dict(review_status="unverified", cases=changed, report=str(out / "report.json"))))


if __name__ == "__main__":
    main()
