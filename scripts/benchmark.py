"""Synthetic geometry benchmark only; not an AI/hidden-test timing."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from geometry.deform import LIMITS, apply_nose_modifications  # noqa: E402
from geometry.nose_regions import RegionMasks, mesh_identity, smooth_falloff  # noqa: E402


def run(iterations=50):
    x, y = np.meshgrid(np.linspace(-3, 3, 256), np.linspace(-3, 3, 128))
    z = 1 + np.exp(-x * x - y * y)
    v = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    ids = np.arange(len(v)).reshape(x.shape)
    a, b, c, d = [q.ravel() for q in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:])]
    f = np.concatenate((np.column_stack((a, b, c)), np.column_stack((b, d, c))))
    weights = {name: np.zeros(len(v)) for name in ("dorsal_hump", "tip", "alar_left", "alar_right", "bridge")}
    radius = np.linalg.norm(v[:, :2], axis=1)
    weights["tip"] = smooth_falloff(radius, 0.1, 0.8)
    weights["bridge"] = smooth_falloff(np.linalg.norm(v[:, :2] - [0, 1.6], axis=1), 0.1, 0.6)
    weights["dorsal_hump"] = weights["bridge"].copy()
    for name, center in (("alar_left", [1.5, -0.5]), ("alar_right", [-1.5, -0.5])):
        weights[name] = smooth_falloff(np.linalg.norm(v[:, :2] - center, axis=1), 0.1, 0.5)
    vh, th = mesh_identity(v, f)
    masks = RegionMasks(
        v,
        f,
        weights,
        pivot=[0, -0.5, 1],
        centerline_x=0,
        vertex_order_hash=vh,
        topology_id=th,
        width_pairs=np.column_stack((ids[:, 128:].ravel(), ids[:, :128][:, ::-1].ravel())),
    )
    measurements = {}
    for name in [*LIMITS, "combined"]:
        p = {key: 1.0 if name in (key, "combined") else 0.0 for key in LIMITS}
        apply_nose_modifications(v, f, masks, p, 0.01)  # warmup
        times = []
        for _ in range(iterations):
            start = perf_counter()
            apply_nose_modifications(v, f, masks, p, 0.01)
            times.append((perf_counter() - start) * 1000)
        measurements[name] = {
            "median_ms": round(float(np.median(times)), 3),
            "p95_ms": round(float(np.percentile(times, 95)), 3),
            "max_ms": round(max(times), 3),
        }
    return {
        "case": "synthetic_sliders",
        "vertices": len(v),
        "faces": len(f),
        "iterations": iterations,
        "measurements": measurements,
        "includes": "array validation, correspondence hashing and pure deformation; excludes normals/rendering/AI",
    }


def run_export(iterations=30):
    import tempfile

    import trimesh
    from PIL import Image

    from geometry.export import export_modified_glb, load_editable_glb

    with tempfile.TemporaryDirectory(prefix="nose-synthetic-export-") as directory:
        path = Path(directory) / "synthetic.glb"
        source = trimesh.creation.icosphere(subdivisions=4)
        source.visual = trimesh.visual.texture.TextureVisuals(
            uv=(source.vertices[:, :2] + 1) / 2, image=Image.new("RGB", (32, 32), "gray")
        )
        source.export(path)
        _, mesh = load_editable_glb(path)
        vh, th = mesh_identity(mesh.vertices, mesh.faces)
        weights = {
            name: np.zeros(len(mesh.vertices))
            for name in ("dorsal_hump", "tip", "alar_left", "alar_right", "bridge")
        }
        weights["tip"] = np.maximum(mesh.vertices[:, 2], 0) ** 2
        masks = RegionMasks(
            mesh.vertices,
            mesh.faces,
            weights,
            pivot=[0, 0, 0],
            centerline_x=0,
            vertex_order_hash=vh,
            topology_id=th,
        )
        p = dict.fromkeys(LIMITS, 0.0)
        p["tip_projection_mm"] = 1
        times = []
        payload = b""
        for _ in range(iterations):
            start = perf_counter()
            payload = export_modified_glb(path, masks, p, 0.001)
            times.append((perf_counter() - start) * 1000)
        return {
            "case": "synthetic_glb_roundtrip",
            "vertices": len(mesh.vertices),
            "faces": len(mesh.faces),
            "iterations": iterations,
            "bytes": len(payload),
            "median_ms": round(float(np.median(times)), 3),
            "p95_ms": round(float(np.percentile(times, 95)), 3),
            "includes": "baseline load, validation, deformation, normals, textured GLB export and reimport",
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["sliders", "glb"], default="sliders")
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("iterations must be positive")
    print(json.dumps((run if args.case == "sliders" else run_export)(args.iterations), indent=2))
