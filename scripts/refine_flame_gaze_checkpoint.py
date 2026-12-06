"""Private pose-only gaze experiment on an existing London fit; never API activation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ai.flame2023.asset_loader import sha256_file
from ai.flame2023.cameras import project
from ai.flame2023.gaze import gaze_rows, refine_gaze
from ai.flame2023.landmarks import SurfaceLandmarks
from ai.flame2023.mesh_export import export_checked
from ai.flame2023.observation_cache import validate_cached_observation
from ai.flame2023.provenance import code_provenance, runtime_provenance
from ai.flame2023.texture_projection import bake
from ai.flame2023.validation import mesh_integrity
from ai.flame2023.visibility import normals, rasterize
from geometry.export import load_editable_glb
from scripts.inspect_london_face_set import private_output
from scripts.rebake_flame_checkpoint import replay_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--benchmark-report", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--observations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--allow-unverified", action="store_true")
    args = parser.parse_args()
    out = private_output(Path(args.output) / "report.json").parent
    if (out / "report.json").exists():
        raise FileExistsError("choose a new private gaze run directory")
    context = replay_checkpoint(args.manifest, args.benchmark_report, args.subject)
    model, params, faces = context["model"], context["parameters"], context["arrays"]["f"]
    doc = json.loads(Path(args.mapping).read_text())
    mapping = SurfaceLandmarks(
        doc, faces, context["asset"]["weights_sha256"], allow_unverified=args.allow_unverified
    )
    rows, joints = gaze_rows(model, mapping, allow_unverified=args.allow_unverified)
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, labels = connected_components(
        coo_matrix(
            (np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
            shape=(len(model.v_template), len(model.v_template)),
        ),
        directed=False,
    )
    components = [int(labels[mapping.triangles[i, 0]]) for i in rows]
    targets = []
    visible = []
    pixel_counts = []
    bindings = []
    normalizer = None
    for view in context["views"]:
        role = view["name"]
        row = context["rows"][role]
        path = Path(args.observations) / f"{args.subject}_{role}.json"
        observation = json.loads(path.read_text())
        validate_cached_observation(
            observation, row, context["manifest"]["archive_sha256"], view["image"].shape
        )
        detected = np.asarray(observation["landmarks"])
        if role == "front":
            normalizer = float(np.linalg.norm(detected[33, :2] - detected[263, :2]) / view["image"].shape[1])
        xy = detected[mapping.detector_indices[rows], :2] / view["image"].shape[1]
        projected = view["projected"].copy()
        projected[:, :2] *= 512 / view["image"].shape[1]
        _, ids, _ = rasterize(projected, faces, 512, 512)
        counts = np.bincount(labels[faces[ids[ids >= 0], 0]], minlength=labels.max() + 1)
        count = counts[components]
        # Candidate visibility of a rigid component, NOT reviewed iris visibility.
        valid = (count >= 4) & np.isfinite(xy).all(1) & (xy >= 0).all(1) & (xy <= 1).all(1)
        targets.append(xy)
        visible.append(valid.astype(float))
        pixel_counts.append(count.tolist())
        bindings.append(sha256_file(path))
    before = {k: v.detach().clone() for k, v in params.state_dict().items()}
    pose, registration = refine_gaze(
        model,
        mapping,
        params,
        torch.tensor(np.asarray(targets), dtype=torch.float32),
        torch.tensor(np.asarray(visible), dtype=torch.float32),
        torch.full((len(targets),), normalizer),
        allow_unverified=args.allow_unverified,
    )
    for k, v in params.state_dict().items():
        torch.testing.assert_close(v, before[k], rtol=0, atol=0)
    other = [i for i in range(len(model.parents)) if i not in joints]
    torch.testing.assert_close(pose[:, other], params.pose[:, other], rtol=0, atol=0)
    with torch.no_grad():
        posed = model(params.identity, params.expression, pose)
        projected = project(posed, params.log_scale, params.translation).numpy()
        posed = posed.numpy()
    views = [
        dict(
            name=v["name"],
            image=v["image"],
            vertices=posed[i],
            projected=np.column_stack((projected[i] * v["image"].shape[1], posed[i, :, 2])),
        )
        for i, v in enumerate(context["views"])
    ]
    integrity = [mesh_integrity(posed[i], faces, context["views"][i]["vertices"]) for i in range(len(views))]
    if any(x["collapsed_faces"] or x["inverted_relative_to_reference"] for x in integrity):
        raise ValueError("gaze experiment failed posed geometry guard")
    texture, coverage = bake(faces, context["uv"], context["ef"], context["size"], views)
    path = out / "gaze_UNVERIFIED.glb"
    mesh = export_checked(
        path,
        context["neutral"][context["source"]],
        context["ef"],
        context["uv"],
        texture,
        normals(context["neutral"], faces)[context["source"]],
    )
    _, reloaded = load_editable_glb(path)
    _, original = load_editable_glb(context["source_glb"])
    np.testing.assert_array_equal(reloaded.vertices, original.vertices)
    np.testing.assert_array_equal(reloaded.faces, original.faces)
    Image.fromarray(texture).save(out / "photo_atlas.png")
    state = {k: v.detach().numpy() for k, v in params.state_dict().items()}
    state["pose"] = pose.numpy()
    np.savez(out / "gaze_PRIVATE_parameters.npz", **state)
    report = dict(
        reference_kind="london_2d_only_gaze_training_registration_experiment",
        review_status="unverified",
        production_allowed=False,
        mm_to_world=None,
        fit_views=context["roles"],
        canonical_geometry_exactly_unchanged=True,
        non_gaze_parameters_exactly_unchanged=True,
        source_checkpoint_sha256=sha256_file(context["checkpoint"]),
        source_mapping_sha256=sha256_file(args.mapping),
        model_sha256=context["asset"]["weights_sha256"],
        observation_sha256=bindings,
        code=code_provenance(),
        runtime=runtime_provenance(),
        visibility_policy="UNREVIEWED_model_component_visible_pixels_ge4_and_detector_image_bounds",
        visible_component_pixels=pixel_counts,
        registration=registration,
        posed_mesh_integrity=integrity,
        texture=coverage,
        mesh=mesh,
        iris_error_before_px=(np.asarray(registration["iris_error_before_normalized_image"]) * 1350).tolist(),
        iris_error_after_px=(np.asarray(registration["iris_error_after_normalized_image"]) * 1350).tolist(),
        caveat="No likeness, anatomical gaze mapping, physical scale or heldout accuracy acceptance; not integrated into production adapter",
    )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "fit_views",
                    "visible_component_pixels",
                    "iris_error_before_px",
                    "iris_error_after_px",
                    "canonical_geometry_exactly_unchanged",
                ]
            }
        )
    )


if __name__ == "__main__":
    main()
