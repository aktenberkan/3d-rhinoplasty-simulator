"""Rebake an existing private London checkpoint, proving geometry is unchanged."""

import argparse
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ai.flame2023.asset_loader import load_asset, sha256_file
from ai.flame2023.cameras import project
from ai.flame2023.mesh_export import export_checked
from ai.flame2023.model import FlameModel
from ai.flame2023.parameters import SubjectParameters
from ai.flame2023.provenance import code_provenance, runtime_provenance
from ai.flame2023.texture_projection import bake, triangle_atlas
from ai.flame2023.visibility import normals
from geometry.export import load_editable_glb
from scripts.inspect_london_face_set import private_output, verify_manifest_archive


def replay_checkpoint(manifest_path, benchmark_report, subject):
    """Read-only replay; reject any geometry drift from the original private GLB."""
    manifest = json.loads(Path(manifest_path).read_text())
    verify_manifest_archive(manifest)
    previous = json.loads(Path(benchmark_report).read_text())
    if previous.get("asset", {}).get("weights_sha256") is None:
        raise ValueError("source benchmark asset provenance required")
    record = next(r for r in previous["subjects"] if r["subject_id"] == subject)
    if record["split"] != "development":
        raise ValueError("rebake limited to development identities")
    original = record["candidates"]["fullview_demonstration"]
    roles = original["fit_views"]
    if len(set(roles)) != len(roles) or not {"front", "right_45", "left_45"} <= set(roles):
        raise ValueError("source checkpoint needs unique required view slots")
    rows = {r["view"]: r for r in manifest["files"] if r["subject_id"] == subject}
    if any(rows[r]["split"] != "development" for r in roles):
        raise ValueError("identity split mismatch")
    source_dir = Path(benchmark_report).parent / subject
    checkpoint = source_dir / "fullview_PRIVATE_parameters.npz"
    source_glb = source_dir / "fullview_UNVERIFIED.glb"
    arrays, asset = load_asset()
    if asset["weights_sha256"] != previous["asset"]["weights_sha256"]:
        raise ValueError("checkpoint model hash mismatch")
    torch.set_num_threads(1)
    model = FlameModel(
        arrays,
        identity_components=asset["identity_components"],
        basis_layout_source=asset["basis_layout_source"],
    )
    params = SubjectParameters(model, len(roles))
    with np.load(checkpoint, allow_pickle=False) as archive:
        if set(archive.files) != set(params.state_dict()):
            raise ValueError("checkpoint parameter keys mismatch")
        state = {k: torch.tensor(archive[k]) for k in archive.files}
    if any(not torch.isfinite(value).all() for value in state.values()):
        raise ValueError("nonfinite checkpoint")
    params.load_state_dict(state, strict=True)
    with torch.no_grad():
        posed = model(params.identity, params.expression, params.pose)
        projected = project(posed, params.log_scale, params.translation).numpy()
        posed = posed.numpy()
        neutral = model(
            params.identity,
            torch.zeros(1, model.expression_components),
            torch.zeros(1, len(model.parents), 3),
        )[0].numpy()
    uv, ef, source, size = triangle_atlas(arrays["f"])
    _, baseline = load_editable_glb(source_glb)
    if not np.array_equal(baseline.vertices, neutral[source].astype(np.float32)) or not np.array_equal(
        baseline.faces, ef
    ):
        raise ValueError("checkpoint does not exactly reproduce source GLB geometry")
    views = []
    with zipfile.ZipFile(manifest["archive_path"]) as archive:
        for i, role in enumerate(roles):
            payload = archive.read(rows[role]["zip_member"])
            if sha256_bytes(payload) != rows[role]["image_sha256"]:
                raise ValueError("source photograph hash mismatch")
            image = np.asarray(Image.open(io.BytesIO(payload)).convert("RGB"))
            views.append(
                dict(
                    name=role,
                    image=image,
                    vertices=posed[i],
                    projected=np.column_stack((projected[i] * image.shape[1], posed[i, :, 2])),
                )
            )
    return dict(
        model=model,
        parameters=params,
        manifest=manifest,
        rows=rows,
        original=original,
        roles=roles,
        arrays=arrays,
        neutral=neutral,
        views=views,
        uv=uv,
        ef=ef,
        source=source,
        size=size,
        asset=asset,
        checkpoint=checkpoint,
        source_glb=source_glb,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--benchmark-report", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--normal-power", type=float, default=2.0)
    args = parser.parse_args()
    out = private_output(Path(args.output) / "report.json").parent
    if (out / "report.json").exists():
        raise FileExistsError("choose a new private rebake output directory")
    context = replay_checkpoint(args.manifest, args.benchmark_report, args.subject)
    original = context["original"]
    roles = context["roles"]
    arrays = context["arrays"]
    neutral = context["neutral"]
    views = context["views"]
    uv = context["uv"]
    ef = context["ef"]
    source = context["source"]
    size = context["size"]
    asset = context["asset"]
    checkpoint = context["checkpoint"]
    source_glb = context["source_glb"]
    started = time.perf_counter()
    texture, coverage = bake(arrays["f"], uv, ef, size, views, normal_power=args.normal_power)
    mesh = export_checked(
        out / "rebaked_UNVERIFIED.glb",
        neutral[source],
        ef,
        uv,
        texture,
        normals(neutral, arrays["f"])[source],
    )
    Image.fromarray(texture).save(out / "photo_atlas.png")
    report = dict(
        reference_kind="london_2d_only_texture_rebake",
        ground_truth_3d=False,
        review_status="unverified",
        production_allowed=False,
        mm_to_world=None,
        subject_id=args.subject,
        fit_views=roles,
        fitting_rerun=False,
        geometry_exactly_unchanged=True,
        source_checkpoint_sha256=sha256_file(checkpoint),
        source_glb_sha256=sha256_file(source_glb),
        source_benchmark_report_sha256=sha256_file(args.benchmark_report),
        model_sha256=asset["weights_sha256"],
        code=code_provenance(),
        runtime=runtime_provenance(),
        coverage=coverage,
        previous_coverage=original["texture"],
        mesh=mesh,
        texture_export_seconds=time.perf_counter() - started,
        caveat="Sampling repair only; mapping, likeness and eye registration remain unverified",
    )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("fit_views", "geometry_exactly_unchanged", "coverage", "texture_export_seconds")
            }
        )
    )


def sha256_bytes(payload):
    import hashlib

    return hashlib.sha256(payload).hexdigest()


if __name__ == "__main__":
    main()
