"""Private texture-only comparison on frozen London geometry/cameras.

Both masks use identical source photos, blend settings and geometry. Coverage and
conflicts are appearance evidence only, never independent geometry/3D truth.
"""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ai.flame2023.asset_loader import load_asset
from ai.flame2023.cameras import project
from ai.flame2023.detection import load_rgb
from ai.flame2023.london_protocol import LondonDataset
from ai.flame2023.mesh_export import export_checked
from ai.flame2023.model import FlameModel
from ai.flame2023.preview_adapter import PREVIEW_FULLHEAD_VIEW_WEIGHTS
from ai.flame2023.preview_segmentation import (
    VerifiedSelfieMulticlassSegmenter,
    compose_hybrid_region_masks,
    flame_surface_regions,
)
from ai.flame2023.preview_texture_diagnostics import save_texture_diagnostics
from ai.flame2023.texture_projection import bake, face_skin_mask, triangle_atlas
from ai.flame2023.visibility import normals
from scripts.inspect_london_face_set import private_output, verify_manifest_archive


def run(manifest, cache, geometry, output, *, geometry_candidate="robust_51", locked_permit=None):
    root = private_output(Path(output))
    root.mkdir(mode=0o700, exist_ok=False)
    torch.set_num_threads(1)
    geometry = Path(geometry)
    g = json.loads((geometry / "report.json").read_text())
    split = g["split"]
    if split == "locked_test":
        from ai.flame2023.london_selection import validate_locked_permit

        validate_locked_permit(locked_permit, manifest)
        if geometry_candidate != locked_permit.selected_candidate:
            raise ValueError("locked_texture_geometry_must_equal_sealed_selection")
    if geometry_candidate not in g["candidates"]:
        raise ValueError("geometry_candidate_missing")
    data = LondonDataset(
        manifest, cache, root / "access_ledger.jsonl", split=split, locked_permit=locked_permit
    )
    verify_manifest_archive(data.manifest)
    arrays, asset = load_asset()
    model = FlameModel(
        arrays,
        identity_components=asset["identity_components"],
        basis_layout_source=asset["basis_layout_source"],
    )
    uv, faces, source, size = triangle_atlas(arrays["f"])
    regions = flame_surface_regions(arrays["v_template"], arrays["f"])
    segmenter = VerifiedSelfieMulticlassSegmenter()
    results = []
    started = time.perf_counter()
    qa_subjects = {s["subject_id"] for s in g["subjects"][:6]}
    try:
        for index, subject in enumerate(g["subjects"]):
            sid = subject["subject_id"]
            roles = subject["roles"]
            dest = root / sid
            dest.mkdir(mode=0o700)
            p = np.load(geometry / sid / f"{geometry_candidate}_full.npz")
            t = time.perf_counter()
            with torch.no_grad():
                identity = torch.from_numpy(p["identity"])
                expression = torch.from_numpy(p["expression"])
                pose = torch.from_numpy(p["pose"])
                posed = model(identity, expression, pose)
                xy = project(
                    posed, torch.from_numpy(p["log_scale"]), torch.from_numpy(p["translation"])
                ).numpy()
                canonical = model(identity, torch.zeros_like(expression[:1]), torch.zeros_like(pose[:1]))[
                    0
                ].numpy()
                posed = posed.numpy()
            texture_views = {name: [] for name in ["face_mask", "hybrid_mask"]}
            for i, role in enumerate(roles):
                rgb = load_rgb(io.BytesIO(data.payload(sid, role)))
                obs = data.observation(sid, role)
                points = np.array(obs["landmarks"])
                shared = dict(
                    name=role,
                    image=rgb,
                    source_image=rgb,
                    vertices=posed[i],
                    projected=np.column_stack((xy[i] * 1350, posed[i, :, 2])),
                    weight=PREVIEW_FULLHEAD_VIEW_WEIGHTS[role],
                )
                texture_views["face_mask"].append(
                    dict(
                        shared,
                        mask=face_skin_mask(
                            rgb.shape[:2], points, erode_fraction=0.012, feather_fraction=0.03
                        ),
                    )
                )
                probs = segmenter.probabilities(rgb)
                texture_views["hybrid_mask"].append(
                    dict(shared, region_masks=compose_hybrid_region_masks(rgb.shape[:2], points, probs))
                )
            stage = dict(observation_semantics_seconds=time.perf_counter() - t)
            row = dict(
                subject_id=sid,
                split=split,
                source_views=roles,
                geometry_candidate=geometry_candidate,
                geometry_shared_between_masks=True,
                modes={},
            )
            for name, views in texture_views.items():
                t = time.perf_counter()
                texture, coverage, diagnostics = bake(
                    arrays["f"],
                    uv,
                    faces,
                    size,
                    views,
                    normal_power=4.0,
                    min_normal_z=0.16,
                    dominant_ratio=0.35,
                    face_regions=regions,
                    photometric_max_rgb_diff=45.0,
                    return_diagnostics=True,
                )
                row["modes"][name] = dict(coverage=coverage, bake_seconds=time.perf_counter() - t)
                if sid in qa_subjects:
                    mode_dir = dest / name
                    mode_dir.mkdir(mode=0o700)
                    Image.fromarray(texture).save(mode_dir / "albedo.png")
                    save_texture_diagnostics(mode_dir, size, diagnostics)
                if name == "hybrid_mask":
                    mesh = export_checked(
                        dest / "london_UNVERIFIED.glb",
                        canonical[source],
                        faces,
                        uv,
                        texture,
                        normals(canonical, arrays["f"])[source],
                    )
                    row["mesh"] = mesh
            row["timings"] = stage
            results.append(row)
            (root / "report.json").write_text(
                json.dumps(
                    dict(
                        split=split,
                        geometry_report_sha256=__import__("hashlib")
                        .sha256((geometry / "report.json").read_bytes())
                        .hexdigest(),
                        geometry_candidate=geometry_candidate,
                        blend_policy="same fullhead normal/view/photometric policy in both modes; only source masks differ",
                        reference_kind="appearance_only_no_3d_truth",
                        production_allowed=False,
                        asset=asset,
                        subjects=results,
                        elapsed_seconds=time.perf_counter() - started,
                    ),
                    indent=2,
                )
            )
            print(split, "texture", index + 1, "/", len(g["subjects"]), flush=True)
    finally:
        segmenter.close()
    return root


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--geometry", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--geometry-candidate", default="robust_51")
    a = p.parse_args()
    run(a.manifest, a.cache, a.geometry, a.output, geometry_candidate=a.geometry_candidate)
