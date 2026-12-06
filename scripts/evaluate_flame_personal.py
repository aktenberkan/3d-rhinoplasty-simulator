"""Same-input private FLAME ablations and frozen-identity cross-view evaluation.

Run with --sources private-role-paths.json --output /tmp/flame2023-private/... .
No source paths, observations or images are written to the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from ai.flame2023.cameras import project
from ai.flame2023.fitting import fit
from ai.flame2023.landmarks import SurfaceLandmarks
from ai.flame2023.preview_adapter import (
    DEFAULT_DENSE_PREVIEW_MAPPING,
    DEFAULT_PREVIEW_MAPPING,
    Flame2023LocalPreviewAdapter,
    estimate_preview_visibility,
    prepare_image,
    preview_fit_config,
    preview_landmark_weights,
)
from ai.flame2023.preview_evaluation import align_holdout, regional_scores, view_local_normalizer
from ai.flame2023.texture_projection import bilinear
from ai.flame2023.visibility import normals, rasterize, render_mesh
from scripts.inspect_london_face_set import private_output


def tensor(value):
    return torch.as_tensor(np.asarray(value), dtype=torch.float32)


def panel(images, names):
    result = Image.new("RGB", (320 * len(images), 350), "#191d24")
    for i, (image, name) in enumerate(zip(images, names)):
        result.paste(image.resize((320, 320)), (i * 320, 30))
        ImageDraw.Draw(result).text((i * 320 + 5, 8), name, fill="white")
    return result


def save_holdout_artifacts(dest, role, train_roles, held, model, dense, target, visible, image):
    """Persist the frozen-identity fold and actual held-out camera, never an orbit."""
    np.savez_compressed(
        dest / f"holdout_{role}_parameters.npz",
        identity=held.identity.detach().numpy(),
        expression=held.expression.detach().numpy(),
        pose=held.pose.detach().numpy(),
        log_scale=held.log_scale.detach().numpy(),
        translation=held.translation.detach().numpy(),
        training_roles=np.asarray(train_roles),
        heldout_role=np.asarray(role),
        target=target.detach().numpy(),
        visible=visible.detach().numpy(),
    )
    with torch.no_grad():
        vertices = model(held.identity, held.expression, held.pose)
        xy = project(vertices, held.log_scale, held.translation)[0].numpy()
        points = project(dense(vertices), held.log_scale, held.translation)[0].numpy()
    extent = max(image.shape[:2])
    overlay = Image.fromarray(image.copy())
    draw = ImageDraw.Draw(overlay)
    for li, label in enumerate(dense.names):
        a, b = target[0, li].numpy() * extent, points[li] * extent
        color = "yellow" if visible[0, li] else "#888888"
        draw.line((*a, *b), fill=color, width=2)
        draw.ellipse((b[0] - 3, b[1] - 3, b[0] + 3, b[1] + 3), outline="red")
        draw.text(tuple(b + 4), label, fill=color)
    overlay.thumbnail((600, 800))
    overlay.save(dest / f"holdout_{role}_overlay.png")
    # Render at the estimated held-out source camera, preserving its aspect ratio.
    width, height = [max(1, round(v * 640 / extent)) for v in (image.shape[1], image.shape[0])]
    xyz = np.column_stack((xy * 640, vertices[0, :, 2].numpy()))
    _, ids, bary = rasterize(xyz, model.faces.numpy(), height, width)
    clay = np.full((height, width, 3), [25, 29, 36], np.uint8)
    keep = ids >= 0
    vertex_normals = normals(vertices[0].numpy(), model.faces.numpy())
    normal = (vertex_normals[model.faces.numpy()[ids[keep]]] * bary[keep, :, None]).sum(1)
    light = np.array([-0.4, 0.4, 1.0])
    light /= np.linalg.norm(light)
    intensity = 0.3 + 0.7 * np.maximum(normal @ light, 0)
    clay[keep] = np.clip(intensity[:, None] * [205, 193, 180], 0, 255).astype(np.uint8)
    Image.fromarray(clay).save(dest / f"holdout_{role}_source_camera_clay.png")


def evaluate(sources, output, *, variants=None):
    root = private_output(output)
    # Refuse to overwrite a baseline or partially completed run. New runs need
    # a fresh destination; old reports remain authoritative for their own policy.
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    os.environ["FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW"] = "1"
    os.environ["FLAME_PREVIEW_DIAGNOSTIC_CAPTURE"] = "1"
    os.environ["NOSE_PREVIEW_DIAGNOSTIC_ROOT"] = str(root / "captures")
    photos = {r: prepare_image(p) for r, p in sources.items()}
    manifests = {r: {k: v for k, v in p.items() if k != "image"} for r, p in photos.items()}
    (root / "source_manifest.json").write_text(json.dumps(manifests, indent=2))
    for r, p in photos.items():
        im = Image.fromarray(p["image"])
        im.thumbnail((360, 480))
        im.save(root / f"source_{r}.png")
    variants = variants or [
        ("B_13pt", DEFAULT_PREVIEW_MAPPING, "phase2_experiment_e_robust_51pt", "face_only"),
        ("C_51pt_uniform", DEFAULT_DENSE_PREVIEW_MAPPING, "uniform", "face_only"),
        ("D_51pt_robust", DEFAULT_DENSE_PREVIEW_MAPPING, "phase2_experiment_e_robust_51pt", "face_only"),
        (
            "G_51pt_robust_hybrid",
            DEFAULT_DENSE_PREVIEW_MAPPING,
            "phase2_experiment_e_robust_51pt",
            "hybrid_fullhead",
        ),
    ]
    results = {}
    for name, mapping_path, weighting_policy, texture_mode in variants:
        adapter = Flame2023LocalPreviewAdapter(
            allow_unverified=True,
            mapping_path=mapping_path,
            device="cpu",
            texture_mode=texture_mode,
            camera_model="weak_perspective",
            staged_nasal_refine=False,
            landmark_weighting_policy=weighting_policy,
        )
        try:
            dest = root / name
            adapter.reconstruct_subject(
                sources["front"],
                sources["right_45"],
                sources["left_45"],
                right_profile_path=sources.get("right_profile"),
                left_profile_path=sources.get("left_profile"),
                output_dir=dest,
            )
            meta = json.loads((dest / "reconstruction_metadata.json").read_text())
            cap = root / "captures" / name
            obs = json.loads((cap / "detected_observations.json").read_text())
            params = np.load(cap / "fitted_parameters.npz")
            roles = params["views"].tolist()
            model = adapter.model
            dense = SurfaceLandmarks(
                json.loads(Path(DEFAULT_DENSE_PREVIEW_MAPPING).read_text()),
                adapter.arrays["f"],
                adapter.metadata["weights_sha256"],
                allow_unverified=True,
            )
            xy = [np.asarray(obs[r]["landmarks"])[:, :2] / max(photos[r]["image"].shape[:2]) for r in roles]
            visibility = tensor(
                [
                    estimate_preview_visibility(model, dense, pts, obs[r]["yaw_deg"])
                    for pts, r in zip(xy, roles)
                ]
            )
            target = tensor([pts[dense.detector_indices] for pts in xy])
            norm = tensor(params["normalizer"])
            scale_rows = [
                view_local_normalizer(
                    pts, obs[r]["yaw_deg"], obs[r]["crop_size"][0] / max(photos[r]["image"].shape[:2])
                )
                for pts, r in zip(xy, roles)
            ]
            score_norm = tensor([value for value, _ in scale_rows])
            # Local fitting scale cannot import a front-view normalizer when
            # front is held out. This is identical to legacy IOD on this set.
            align_norm = tensor(
                [
                    view_local_normalizer(
                        pts,
                        obs[r]["yaw_deg"],
                        obs[r]["crop_size"][0] / max(photos[r]["image"].shape[:2]),
                        profile_crop_width=False,
                    )[0]
                    for pts, r in zip(xy, roles)
                ]
            )
            identity = tensor(params["identity"])
            with torch.no_grad():
                posed = model(identity, tensor(params["expression"]), tensor(params["pose"]))
                predicted = project(dense(posed), tensor(params["log_scale"]), tensor(params["translation"]))
                canonical = model(
                    identity,
                    torch.zeros_like(tensor(params["expression"][:1])),
                    torch.zeros_like(tensor(params["pose"][:1])),
                )[0].numpy()
            scores = regional_scores(predicted, target, visibility, score_norm, dense)
            legacy_scores = regional_scores(predicted, target, visibility, norm, dense)
            for vi, role in enumerate(roles):
                im = Image.fromarray(photos[role]["image"].copy())
                draw = ImageDraw.Draw(im)
                extent = max(im.size)
                for li, label in enumerate(dense.names):
                    a, b = target[vi, li].numpy() * extent, predicted[vi, li].numpy() * extent
                    color = "yellow" if visibility[vi, li] else "#888888"
                    draw.line((*a, *b), fill=color, width=2)
                    draw.ellipse((b[0] - 3, b[1] - 3, b[0] + 3, b[1] + 3), outline="red")
                    draw.text(tuple(b + 4), label, fill=color)
                im.thumbnail((600, 800))
                im.save(dest / f"overlay_{role}.png")
            clay, textured = [], []
            uv, faces, source, size = adapter.atlas
            tex = np.asarray(Image.open(dest / "albedo_UNVERIFIED.png"))
            labels = [
                "front (orbit)",
                "right45 (orbit)",
                "left45 (orbit)",
                "right90 inferred",
                "left90 inferred",
                "underside inferred",
            ]
            for yaw, pitch in [(0, 0), (45, 0), (-45, 0), (90, 0), (-90, 0), (0, -55)]:
                rgb, _, _, _ = render_mesh(canonical, adapter.arrays["f"], 320, yaw, pitch)
                clay.append(Image.fromarray(rgb))
                rgb, ids, bary, _ = render_mesh(canonical[source], faces, 320, yaw, pitch)
                keep = ids >= 0
                coords = (uv[faces[ids[keep]]] * bary[keep, :, None]).sum(1)
                rgb[keep] = np.clip(bilinear(tex, coords * size - 0.5), 0, 255).astype(np.uint8)
                textured.append(Image.fromarray(rgb))
            panel(clay, labels).save(dest / "clay_6views.png")
            panel(textured, labels).save(dest / "texture_6views.png")
            holdouts = {}
            holdouts_legacy_iod = {}
            if len(roles) >= 4 and name != "G_51pt_robust_hybrid":
                # All held-out identity fits use only the remaining training observations.
                mapping = adapter.mapping
                selected = tensor([pts[mapping.detector_indices] for pts in xy])
                vis = tensor(
                    [
                        estimate_preview_visibility(model, mapping, pts, obs[r]["yaw_deg"])
                        for pts, r in zip(xy, roles)
                    ]
                )
                weighted = preview_landmark_weights(vis, mapping.names, weighting_policy)
                for i, role in enumerate(roles):
                    train = [j for j in range(len(roles)) if j != i]
                    fitted, _ = fit(
                        model,
                        mapping,
                        selected[train],
                        weighted[train],
                        align_norm[train],
                        yaw_degrees=[obs[roles[j]]["yaw_deg"] for j in train],
                        config=preview_fit_config(),
                        nose_aware=False,
                    )
                    held = align_holdout(
                        model,
                        dense,
                        fitted.identity,
                        target[i : i + 1],
                        visibility[i : i + 1],
                        align_norm[i : i + 1],
                        obs[role]["yaw_deg"],
                    )
                    with torch.no_grad():
                        pred = project(
                            dense(model(held.identity, held.expression, held.pose)),
                            held.log_scale,
                            held.translation,
                        )
                    save_holdout_artifacts(
                        dest,
                        role,
                        [roles[j] for j in train],
                        held,
                        model,
                        dense,
                        target[i : i + 1],
                        visibility[i : i + 1],
                        photos[role]["image"],
                    )
                    holdouts[role] = regional_scores(
                        pred, target[i : i + 1], visibility[i : i + 1], score_norm[i : i + 1], dense
                    )
                    holdouts_legacy_iod[role] = regional_scores(
                        pred, target[i : i + 1], visibility[i : i + 1], norm[i : i + 1], dense
                    )
            results[name] = dict(
                roles=roles,
                scores=scores,
                legacy_iod_scores=legacy_scores,
                score_normalizers={
                    role: dict(value=value, source=source_name)
                    for role, (value, source_name) in zip(roles, scale_rows)
                },
                holdouts=holdouts,
                holdouts_legacy_iod=holdouts_legacy_iod,
                training_mapping_sha256=meta["mapping_sha256"],
                training_weighting_policy=meta["landmark_weighting_policy"],
                fit_config=meta["fit"]["config"],
                evaluation_mapping_sha256=hashlib.sha256(
                    Path(DEFAULT_DENSE_PREVIEW_MAPPING).read_bytes()
                ).hexdigest(),
                holdout_policy="v3 neutral-capture policy: identity/expression/articulated jaw-neck-gaze fixed; common dense mapping and binary visibility for 100-step rigid root-pose and weak-camera alignment in every variant; local IOD alignment scale, crop-width profile scores; legacy IOD scores retained",
                quality_tier=meta["quality_tier"],
                view_states=meta["view_states"],
                shape_norm=meta["shape_norm"],
                texture=meta["texture"],
                timings=meta["timings"],
                integrity=meta["mesh_integrity"],
            )
            (root / "report.json").write_text(json.dumps(results, indent=2))
        finally:
            adapter.close()
    body = "<h1>Private same-input FLAME evaluation</h1><p>Experimental, unverified. No 3D ground truth. Camera orbits are inferred.</p>"
    for name, result in results.items():
        body += f"<h2>{html.escape(name)}</h2><details><summary>Metrics and metadata</summary><pre>{html.escape(json.dumps(result, indent=2))}</pre></details>"
        for image in ["clay_6views.png", "texture_6views.png"]:
            body += f'<img style="width:100%" src="{name}/{image}">'
        for role in result["roles"]:
            body += f'<img width="300" src="{name}/overlay_{role}.png">'
        for role in result["holdouts"]:
            body += f"<h3>Held-out {html.escape(role)}: frozen identity, estimated source camera</h3>"
            body += f'<img width="300" src="{name}/holdout_{role}_overlay.png">'
            body += f'<img width="300" src="{name}/holdout_{role}_source_camera_clay.png">'
    (root / "index.html").write_text('<!doctype html><meta charset="utf-8">' + body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(json.loads(args.sources.read_text()), args.output)
