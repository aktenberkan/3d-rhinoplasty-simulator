"""Private real-photo A/B/C diagnostic, explicitly separated from approved acceptance.

Default holdout is one oblique: profiles often have no MediaPipe detections.
B/C therefore fit front + the OTHER oblique, not a falsely claimed three-view fit.
Full-view output uses all 3 required views only after heldout scoring has finished.
"""

from __future__ import annotations

import argparse
import io
import json
import platform
import resource
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from ai.flame2023.asset_loader import load_asset
from ai.flame2023.cameras import initialize_weak_camera, project
from ai.flame2023.config import FitConfig
from ai.flame2023.detection import load_rgb
from ai.flame2023.fitting import fit, score_holdout
from ai.flame2023.landmarks import SurfaceLandmarks
from ai.flame2023.mesh_export import export_checked
from ai.flame2023.model import FlameModel
from ai.flame2023.observation_cache import validate_cached_observation
from ai.flame2023.observations import manual_observation
from ai.flame2023.parameters import choose_device
from ai.flame2023.provenance import code_provenance, runtime_provenance
from ai.flame2023.texture_projection import bake, triangle_atlas
from ai.flame2023.validation import mesh_integrity
from ai.flame2023.visibility import normals, rasterize, render_mesh
from scripts.inspect_london_face_set import private_output, verify_manifest_archive


def visibility_and_camera(model, mapping, observation, shape, manual=None):
    device = model.v_template.device
    pose = torch.zeros(1, len(model.parents), 3, device=device)
    pose[0, 0, 1] = np.deg2rad(manual["yaw_deg"] if manual is not None else observation["yaw_deg"])
    expression = torch.zeros(1, model.expression_components, device=device)
    with torch.no_grad():
        vertices = model(torch.zeros(model.identity_components, device=device), expression, pose)
        points = mapping(vertices)
    if manual is None:
        xy = np.asarray(observation["landmarks"])[:, :2] / shape[1]
        selected = xy[mapping.detector_indices]
        alignment = np.ones(len(selected), dtype=bool)
    else:
        selected = manual["target"]
        alignment = manual["visible"] > 0
    # Fixed detector bbox/mapped-template alignment only, no holdout optimization.
    # Same nuisance initialization for all candidates; camera error is confounded with geometry.
    template = points[0, :, :2].cpu().numpy() * [1, -1]
    log_s, offset = initialize_weak_camera(
        torch.tensor(template), torch.tensor(selected), torch.tensor(alignment.astype(float))
    )
    scale = float(log_s.exp())
    translation = offset.numpy()
    logscale = torch.tensor([np.log(scale)], device=device, dtype=torch.float32)
    trans = torch.tensor(translation[None], device=device, dtype=torch.float32)
    with torch.no_grad():
        projected = project(vertices, logscale, trans)[0].cpu().numpy()
    z = vertices[0, :, 2].cpu().numpy()
    # Initial fixed self-occlusion on 512px orthographic camera. External occluders remain unmodeled.
    projected = np.column_stack((projected * 512, z))
    depth, _, _ = rasterize(projected, model.faces.cpu().numpy(), 512, 512)
    with torch.no_grad():
        lm_xyz = points[0].cpu().numpy()
    lm_xy = (lm_xyz[:, :2] * [1, -1] * scale + translation) * 512
    ij = np.rint(lm_xy).astype(int)
    inside = (ij >= 0).all(1) & (ij < 512).all(1)
    ij = np.clip(ij, 0, 511)
    observed_depth = depth[ij[:, 1], ij[:, 0]]
    visible = (
        inside & np.isfinite(observed_depth) & (np.abs(lm_xyz[:, 2] - observed_depth) < 0.005 * np.ptp(z))
    )
    # A narrow triangle may miss a raster sample. Back-facing surface normals also gate visibility.
    n = normals(vertices[0].cpu().numpy(), model.faces.cpu().numpy())
    triangles = mapping.triangles
    point_normals = (n[triangles] * mapping.barycentric[:, :, None]).sum(1)
    visible &= point_normals[:, 2] > 0.05
    if manual is None:
        iod = float(np.linalg.norm(xy[33] - xy[263]))
    else:
        # Human visibility is explicit; never re-enable a hidden landmark from model inference.
        visible = manual["visible"].astype(bool)
        iod = manual["normalizer"]
    return dict(
        source=manual["source"] if manual is not None else "mediapipe_2d",
        review_status=manual["review_status"] if manual is not None else "unreviewed_detector",
        target=selected,
        visible=visible.astype(float),
        normalizer=iod,
        pose=pose,
        expression=expression,
        log_scale=logscale,
        translation=trans,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("--observations", required=True)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--allow-unverified", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--subject", action="append", help="Explicit development identity; repeatable")
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--held-out", default="left_45", choices=("left_45", "right_45", "left_profile", "right_profile")
    )
    parser.add_argument("--texture", action="store_true")
    parser.add_argument(
        "--manual-annotations", help="Private directory of hash-bound subject.nose-2d.v2.json files"
    )
    parser.add_argument("--normalizer", choices=("per_view_iod", "front_iod"), default="per_view_iod")
    parser.add_argument(
        "--fit-profiles",
        action="store_true",
        help="Add a D profile candidate and use accepted profiles in separate full-view output",
    )
    args = parser.parse_args()
    if args.limit < 1 or args.steps < 4:
        raise ValueError("positive subject limit and at least four fitting steps required")
    torch.set_num_threads(1)
    out = private_output(Path(args.output) / "report.json").parent
    if (out / "report.json").exists():
        raise FileExistsError("benchmark_output_exists: choose a new private run directory")
    provenance = code_provenance()
    runtime = runtime_provenance()
    model_load_started = time.perf_counter()
    manifest = json.loads(Path(args.manifest).read_text())
    verify_manifest_archive(manifest)
    arrays, asset = load_asset()
    document = json.loads(Path(args.mapping).read_text())
    mapping = SurfaceLandmarks(
        document, arrays["f"], asset["weights_sha256"], allow_unverified=args.allow_unverified
    )
    device = choose_device(args.device)
    model = FlameModel(
        arrays,
        identity_components=asset["identity_components"],
        basis_layout_source=asset["basis_layout_source"],
    ).to(device)

    def tensor(x):
        return torch.tensor(np.asarray(x), device=device, dtype=torch.float32)

    model_load_seconds = time.perf_counter() - model_load_started
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    development = {r["subject_id"] for r in manifest["files"] if r["split"] == "development"}
    if args.subject and (not set(args.subject) <= development):
        raise ValueError("benchmark subjects must belong to the development split")
    subjects = list(dict.fromkeys(args.subject)) if args.subject else sorted(development)[: args.limit]
    if any(r["split"] != "development" for r in manifest["files"] if r["subject_id"] in subjects):
        raise ValueError("identity leakage: subject crosses splits")
    results = []
    start = time.perf_counter()
    failures = []

    def persist_report():
        (out / "report.json").write_text(
            json.dumps(
                dict(
                    reference_kind="london_2d_only",
                    ground_truth_3d=False,
                    mapping_review=document["review_status"],
                    production_allowed=False,
                    device=device,
                    code_provenance=provenance,
                    runtime=runtime,
                    model_load_seconds=model_load_seconds,
                    holdout_role=args.held_out,
                    normalizer_policy=args.normalizer,
                    automatic_observation_cache="photo_subject_view_archive_task_hash_bound_v2",
                    camera_initializer="centered_positive_isotropic_least_squares_v2",
                    peak_vram_mb=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
                    asset=asset,
                    heldout_policy=f"{args.held_out} excluded; nuisance fixed from detector/template before fitting; no holdout optimizer gradients",
                    caveat="template/detector bbox alignment and unreviewed landmarks confound scores; not acceptance evidence",
                    elapsed_seconds=time.perf_counter() - start,
                    peak_ram_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    / (2**20 if platform.system() == "Darwin" else 1024),
                    subjects=results,
                    failures=failures,
                ),
                indent=2,
            )
        )

    def checked_cache(observation, row, shape=None):
        try:
            return validate_cached_observation(observation, row, manifest["archive_sha256"], shape)
        except ValueError as error:
            failures.append(dict(subject_id=row["subject_id"], view=row["view"], reason=str(error)))
            persist_report()
            raise

    with zipfile.ZipFile(manifest["archive_path"]) as archive:
        for subject in subjects:
            subject_dir = out / subject
            subject_dir.mkdir(exist_ok=True, mode=0o700)
            rows = [r for r in manifest["files"] if r["subject_id"] == subject]
            manual_document = None
            if args.manual_annotations:
                manual_path = Path(args.manual_annotations) / (subject + ".nose-2d.v2.json")
                if manual_path.is_file():
                    manual_document = json.loads(manual_path.read_text())
            observations = {}
            photos = {}
            cameras = {}
            for row in rows:
                has_manual = manual_document is not None and row["view"] in manual_document.get("views", {})
                observation = (
                    {}
                    if has_manual
                    else json.loads((Path(args.observations) / f"{subject}_{row['view']}.json").read_text())
                )
                if not has_manual:
                    checked_cache(observation, row)
                if not has_manual and (not observation["valid"] or observation.get("problems")):
                    continue
                photo = load_rgb(io.BytesIO(archive.read(row["zip_member"])))
                if not has_manual:
                    checked_cache(observation, row, photo.shape)
                manual = (
                    manual_observation(
                        manual_document, row, mapping, photo.shape, allow_unverified=args.allow_unverified
                    )
                    if has_manual
                    else None
                )
                observations[row["view"]] = (
                    dict(observation, yaw_deg=manual["yaw_deg"]) if manual else observation
                )
                photos[row["view"]] = photo
                cameras[row["view"]] = visibility_and_camera(
                    model, mapping, observation, photo.shape, manual=manual
                )
            if args.normalizer == "front_iod" and "front" in cameras:
                front_iod = cameras["front"]["normalizer"]
                if front_iod is None or not np.isfinite(front_iod) or front_iod <= 0:
                    raise ValueError("visible front outer-eye normalizer required")
                for camera in cameras.values():
                    camera["normalizer"] = front_iod
            # With per-view IOD, an occluded manual eye pair has no denominator, not zero error.
            cameras = {
                role: camera
                for role, camera in cameras.items()
                if camera["normalizer"] is not None
                and np.isfinite(camera["normalizer"])
                and camera["normalizer"] > 0
            }
            required = {"front", "right_45", "left_45", args.held_out}
            if not required <= cameras.keys():
                failures.append(
                    dict(
                        subject_id=subject,
                        reason="missing_detector_view",
                        missing=sorted(required - cameras.keys()),
                    )
                )
                persist_report()
                continue
            fit_roles = [role for role in ("front", "right_45", "left_45") if role != args.held_out]
            fit_eligible = {
                role
                for role, camera in cameras.items()
                if np.count_nonzero(camera["visible"]) >= 4
                and np.count_nonzero(camera["visible"][~mapping.nose]) >= 3
            }
            needed_fit = set(["front"] + fit_roles)
            if args.texture:
                needed_fit.update(("front", "right_45", "left_45"))
            if not needed_fit <= fit_eligible:
                failures.append(
                    dict(
                        subject_id=subject,
                        reason="insufficient_visible_training_anchors",
                        missing=sorted(needed_fit - fit_eligible),
                    )
                )
                persist_report()
                continue
            skipped_profile_geometry = {
                role: "insufficient_visible_face_anchors"
                for role in ("right_profile", "left_profile")
                if role in cameras and role not in fit_eligible
            }
            hold = cameras[args.held_out]
            records = {}
            render_tiles = []
            candidates = [("A", ["front"], False), ("B", fit_roles, False), ("C", fit_roles, True)]
            profile_fit_roles = fit_roles + [
                role
                for role in ("right_profile", "left_profile")
                if role in fit_eligible and role != args.held_out
            ]
            if args.fit_profiles and profile_fit_roles != fit_roles:
                candidates.append(("D_profiles", profile_fit_roles, True))
            for name, roles, nose in candidates:
                alignment = args.steps // 4
                nose_steps = args.steps // 4 if nose else 0
                cfg = FitConfig(
                    alignment_steps=alignment,
                    shape_steps=args.steps - alignment - nose_steps,
                    nose_steps=nose_steps,
                )
                t = time.perf_counter()
                params, report = fit(
                    model,
                    mapping,
                    tensor([cameras[r]["target"] for r in roles]),
                    tensor([cameras[r]["visible"] for r in roles]),
                    tensor([cameras[r]["normalizer"] for r in roles]),
                    yaw_degrees=[observations[r]["yaw_deg"] for r in roles],
                    config=cfg,
                    nose_aware=nose,
                )
                if device == "cuda":
                    torch.cuda.synchronize()
                if device == "mps":
                    torch.mps.synchronize()
                elapsed = time.perf_counter() - t
                scores = score_holdout(
                    model,
                    mapping,
                    params.identity,
                    expression=hold["expression"],
                    pose=hold["pose"],
                    log_scale=hold["log_scale"],
                    translation=hold["translation"],
                    target=tensor([hold["target"]]),
                    visible=tensor([hold["visible"]]),
                    normalizer=tensor([hold["normalizer"]]),
                )
                with torch.no_grad():
                    neutral = (
                        model(
                            params.identity,
                            torch.zeros(1, model.expression_components, device=device),
                            torch.zeros(1, len(model.parents), 3, device=device),
                        )[0]
                        .cpu()
                        .numpy()
                    )
                qa_roles = tuple(dict.fromkeys(("front", "right_45", "left_45", args.held_out)))
                overlay_sheet = Image.new("RGB", (450 * len(qa_roles), 450))
                for view_index, view_role in enumerate(qa_roles):
                    if view_role in roles:
                        fit_index = roles.index(view_role)
                        expression = params.expression[fit_index : fit_index + 1]
                        pose = params.pose[fit_index : fit_index + 1]
                        log_scale = params.log_scale[fit_index : fit_index + 1]
                        translation = params.translation[fit_index : fit_index + 1]
                    else:
                        nuisance = cameras[view_role]
                        expression, pose = nuisance["expression"], nuisance["pose"]
                        log_scale, translation = nuisance["log_scale"], nuisance["translation"]
                    with torch.no_grad():
                        projected_lm = (
                            project(
                                mapping(model(params.identity, expression, pose)), log_scale, translation
                            )[0]
                            .cpu()
                            .numpy()
                        )
                    tile = Image.fromarray(photos[view_role]).resize((450, 450))
                    draw = ImageDraw.Draw(tile)
                    for point_index, (observed, predicted) in enumerate(
                        zip(cameras[view_role]["target"], projected_lm)
                    ):
                        if not cameras[view_role]["visible"][point_index]:
                            continue
                        x, y = observed * 450
                        px, py = predicted * 450
                        draw.line((x, y, px, py), fill=(255, 90, 80), width=1)
                        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(50, 255, 100))
                        draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=(255, 80, 80))
                    draw.rectangle((0, 0, 450, 30), fill="black")
                    label = (
                        "HELD OUT"
                        if view_role == args.held_out
                        else "fit"
                        if view_role in roles
                        else "not fit"
                    )
                    draw.text((8, 8), f"{name} {view_role} {label} | UNVERIFIED", fill="white")
                    overlay_sheet.paste(tile, (view_index * 450, 0))
                overlay_sheet.save(subject_dir / (name + "_reprojection.unverified.png"))
                records[name] = dict(
                    fit_views=roles,
                    observation_sources={role: cameras[role]["source"] for role in roles + [args.held_out]},
                    observation_review={
                        role: cameras[role]["review_status"] for role in roles + [args.held_out]
                    },
                    held_out=args.held_out,
                    fit_report=report,
                    holdout=scores,
                    seconds=elapsed,
                    mesh=mesh_integrity(neutral, arrays["f"], arrays["v_template"]),
                    identity_norm=float(params.identity.detach().norm()),
                    nasal_descriptor_model_units=neutral[
                        [r["vertex_index"] for r in document["points"][:6]]
                    ].tolist(),
                    config=asdict(cfg),
                    metrics_status="unverified_mapping_or_observations_diagnostic"
                    if mapping.experimental_unverified
                    or any(cameras[role]["review_status"] != "approved" for role in roles + [args.held_out])
                    else "reviewed_2d_only",
                )
                np.savez(
                    subject_dir / (name + "_private_parameters.npz"),
                    **{key: value.detach().cpu().numpy() for key, value in params.state_dict().items()},
                )
                for yaw in (0, 45, -45, 90, -90):
                    rgb, *_ = render_mesh(neutral, arrays["f"], 320, yaw)
                    tile = Image.fromarray(rgb)
                    ImageDraw.Draw(tile).text((6, 6), f"{name} {yaw} | unverified diagnostic", fill="white")
                    render_tiles.append(tile)
                print(subject, name, "seconds", round(elapsed, 2), "holdout", scores, flush=True)
            sheet = Image.new("RGB", (320 * 5, 320 * len(candidates)))
            for i, tile in enumerate(render_tiles):
                sheet.paste(tile, ((i % 5) * 320, (i // 5) * 320))
            sheet.save(subject_dir / "ABC_geometry.unverified.png")
            # Separately refit C using all required views for a private textured demonstration.
            if args.texture:
                roles = ["front", "right_45", "left_45"]
                if args.fit_profiles:
                    roles += [role for role in ("right_profile", "left_profile") if role in fit_eligible]
                cfg = FitConfig(
                    alignment_steps=args.steps // 4, shape_steps=args.steps // 2, nose_steps=args.steps // 4
                )
                params, report = fit(
                    model,
                    mapping,
                    tensor([cameras[r]["target"] for r in roles]),
                    tensor([cameras[r]["visible"] for r in roles]),
                    tensor([cameras[r]["normalizer"] for r in roles]),
                    yaw_degrees=[observations[r]["yaw_deg"] for r in roles],
                    config=cfg,
                )
                with torch.no_grad():
                    posed = model(params.identity, params.expression, params.pose)
                    projected = project(posed, params.log_scale, params.translation).cpu().numpy()
                    posed = posed.cpu().numpy()
                    neutral = (
                        model(
                            params.identity,
                            torch.zeros(1, model.expression_components, device=device),
                            torch.zeros(1, len(model.parents), 3, device=device),
                        )[0]
                        .cpu()
                        .numpy()
                    )
                np.savez(
                    subject_dir / "fullview_PRIVATE_parameters.npz",
                    **{key: value.detach().cpu().numpy() for key, value in params.state_dict().items()},
                )
                uv, ef, source, size = triangle_atlas(arrays["f"])
                views = [
                    dict(
                        name=role,
                        image=photos[role],
                        vertices=posed[i],
                        projected=np.column_stack((projected[i] * photos[role].shape[1], posed[i, :, 2])),
                    )
                    for i, role in enumerate(roles)
                ]
                t = time.perf_counter()
                texture, coverage = bake(arrays["f"], uv, ef, size, views)
                mesh_meta = export_checked(
                    subject_dir / "fullview_UNVERIFIED.glb",
                    neutral[source],
                    ef,
                    uv,
                    texture,
                    normals(neutral, arrays["f"])[source],
                )
                Image.fromarray(texture).save(subject_dir / "photo_atlas.png")
                records["fullview_demonstration"] = dict(
                    fit_views=roles,
                    not_heldout_score=True,
                    texture=coverage,
                    mesh=mesh_meta,
                    texture_export_seconds=time.perf_counter() - t,
                    fit=report,
                    review_status="unverified",
                    production_allowed=False,
                )
            results.append(
                dict(
                    subject_id=subject,
                    split="development",
                    candidates=records,
                    skipped_profile_geometry=skipped_profile_geometry,
                    normalizer_values={role: float(camera["normalizer"]) for role, camera in cameras.items()},
                    normalizer_units="original_pixels_divided_by_image_width",
                    yaw_priors_deg={role: observations[role]["yaw_deg"] for role in cameras},
                )
            )
            persist_report()
    persist_report()
    print("report", out / "report.json", flush=True)
    if not results:
        raise SystemExit("no_subjects_fit: inspect private failure report")


if __name__ == "__main__":
    main()
