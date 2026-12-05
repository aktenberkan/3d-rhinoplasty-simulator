"""Private per-view photo/eye registration diagnostic, never anatomy or likeness acceptance."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from ai.flame2023.asset_loader import sha256_file
from ai.flame2023.landmarks import SurfaceLandmarks
from ai.flame2023.observation_cache import validate_cached_observation
from ai.flame2023.provenance import code_provenance, runtime_provenance
from ai.flame2023.texture_projection import bake, bilinear
from ai.flame2023.visibility import render_mesh
from scripts.inspect_london_face_set import private_output
from scripts.rebake_flame_checkpoint import replay_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--benchmark-report", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--observations", required=True)
    parser.add_argument("--allow-unverified", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--normal-power", type=float, default=2.0)
    args = parser.parse_args()
    out = private_output(Path(args.output) / "report.json").parent
    if (out / "report.json").exists():
        raise FileExistsError("choose a new private diagnostic output directory")
    context = replay_checkpoint(args.manifest, args.benchmark_report, args.subject)
    faces = context["arrays"]["f"]
    mapping = SurfaceLandmarks(
        json.loads(Path(args.mapping).read_text()),
        faces,
        context["asset"]["weights_sha256"],
        allow_unverified=args.allow_unverified,
    )
    eyes = np.array([name.startswith("eye_") for name in mapping.names])
    if eyes.sum() < 4:
        raise ValueError("four candidate eye corners required for eye registration diagnostic")
    base, ids, bary, projected = render_mesh(context["neutral"], faces, 512, 0, 0)
    keep = ids >= 0
    canonical_eye_xy = (projected[mapping.triangles[eyes]] * mapping.barycentric[eyes, :, None]).sum(1)[:, :2]
    low = np.maximum(np.floor(canonical_eye_xy.min(0) - [18, 16]).astype(int), 0)
    high = np.minimum(np.ceil(canonical_eye_xy.max(0) + [18, 16]).astype(int), 512)
    report = dict(
        reference_kind="london_2d_only_per_view_registration_diagnostic",
        review_status="unverified",
        production_allowed=False,
        mm_to_world=None,
        geometry_exactly_unchanged=True,
        fitting_rerun=False,
        ground_truth_3d=False,
        source_checkpoint_sha256=sha256_file(context["checkpoint"]),
        source_mapping_sha256=sha256_file(args.mapping),
        code=code_provenance(),
        runtime=runtime_provenance(),
        caveat="Candidate corner errors are unreviewed and may include hidden points; no acceptance NME. No eyelid contour constraint exists in this mapping.",
        views={},
    )
    render_tiles = []
    selections = [(v["name"], [v]) for v in context["views"]] + [("all_views_blend", context["views"])]
    for label, views in selections:
        texture, coverage = bake(
            faces, context["uv"], context["ef"], context["size"], views, normal_power=args.normal_power
        )
        rgb = base.copy()
        uv = (context["uv"][context["ef"][ids[keep]]] * bary[keep, :, None]).sum(1)
        rgb[keep] = np.clip(bilinear(texture, uv * context["size"] - 0.5), 0, 255).astype(np.uint8)
        tile = Image.fromarray(rgb)
        draw = ImageDraw.Draw(tile)
        draw.text((10, 10), "UNVERIFIED fixed geometry | " + label, fill="white")
        tile.save(out / (label + "_canonical_front.png"))
        detail = tile.crop((int(low[0]), int(low[1]), int(high[0]), int(high[1])))
        detail = ImageOps.contain(detail, (512, 180))
        crop = Image.new("RGB", (512, 180), (25, 29, 36))
        crop.paste(detail, ((512 - detail.width) // 2, (180 - detail.height) // 2))
        ImageDraw.Draw(crop).text((6, 6), label + " | eye crop, unapproved", fill="yellow")
        crop.save(out / (label + "_eyes.png"))
        render_tiles.append((tile, crop))
        report["views"][label] = dict(texture_coverage=coverage)
        if label == "all_views_blend":
            continue
        view = views[0]
        row = context["rows"][label]
        observation_path = Path(args.observations) / f"{args.subject}_{label}.json"
        observation = json.loads(observation_path.read_text())
        validate_cached_observation(
            observation, row, context["manifest"]["archive_sha256"], view["image"].shape
        )
        target = np.asarray(observation["landmarks"])[mapping.detector_indices, :2]
        prediction = (view["projected"][mapping.triangles] * mapping.barycentric[:, :, None]).sum(1)[:, :2]
        errors = np.linalg.norm(target - prediction, axis=1)
        photo = Image.fromarray(view["image"].copy())
        draw = ImageDraw.Draw(photo)
        for name, a, b in zip(mapping.names, target, prediction):
            draw.line((float(a[0]), float(a[1]), float(b[0]), float(b[1])), fill="yellow", width=2)
            draw.ellipse((a[0] - 3, a[1] - 3, a[0] + 3, a[1] + 3), outline="lime", width=2)
            draw.ellipse((b[0] - 3, b[1] - 3, b[0] + 3, b[1] + 3), outline="red", width=2)
            draw.text((b[0] + 4, b[1]), name, fill="yellow")
        draw.rectangle((0, 0, photo.width, 60), fill="black")
        draw.text((10, 10), "UNVERIFIED: green detector / red projected candidate surface", fill="white")
        draw.text((10, 30), "Visibility unreviewed; not a heldout accuracy score", fill="white")
        photo.save(out / (label + "_registration.png"))
        report["views"][label].update(
            observation_sha256=sha256_file(observation_path),
            candidate_eye_corner_mean_error_px=float(errors[eyes].mean()),
            candidate_eye_corner_max_error_px=float(errors[eyes].max()),
            points=[
                dict(
                    name=name,
                    detector_xy=a.tolist(),
                    projected_xy=b.tolist(),
                    error_px=float(e),
                    visibility_status="unreviewed",
                )
                for name, a, b, e in zip(mapping.names, target, prediction, errors)
            ],
        )
    sheet = Image.new("RGB", (512 * len(render_tiles), 692))
    for i, (tile, crop) in enumerate(render_tiles):
        sheet.paste(tile, (512 * i, 0))
        sheet.paste(crop, (512 * i, 512))
    sheet.save(out / "per_view_texture_registration.unverified.png")
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "index.html").write_text(
        '<meta charset="utf-8"><h1>UNVERIFIED eye/texture registration</h1>'
        "<p>Same fitted geometry; each photo contribution is shown separately. No new fitting, visibility approval or anatomical/likeness acceptance. Green=detector, red=projected candidate.</p>"
        '<a href="per_view_texture_registration.unverified.png"><img width="100%" src="per_view_texture_registration.unverified.png"></a>'
        + "".join(
            f'<h2>{v["name"]}</h2><a href="{v["name"]}_registration.png">Photo registration overlay</a>'
            for v in context["views"]
        )
    )
    print(
        json.dumps(
            {
                k: {
                    m: d[m]
                    for m in ("candidate_eye_corner_mean_error_px", "candidate_eye_corner_max_error_px")
                }
                for k, d in report["views"].items()
                if k != "all_views_blend"
            }
        )
    )


if __name__ == "__main__":
    main()
