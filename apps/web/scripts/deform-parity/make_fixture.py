"""Deterministic Python safety reference. Default fixtures are SYNTHETIC, never calibration.

--real writes private real-coordinate fixtures ONLY under ignored outputs/. No mm scale is invented.
"""

import argparse
import base64
import hashlib
import io
import itertools
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from geometry.deform import LIMITS, apply_nose_modifications_with_report  # noqa: E402
from geometry.export import export_modified_glb, load_editable_glb  # noqa: E402
from geometry.nose_regions import MASK_NAMES, RegionMasks, mesh_identity  # noqa: E402
from tests.test_width_safety import _make_mesh  # noqa: E402

ZERO = dict.fromkeys(LIMITS, 0.0)
WIDTHS = ("tip_width_mm", "alar_width_mm", "bridge_width_mm")


def encode(obj):
    if isinstance(obj, float) and not np.isfinite(obj):
        return {"$float": "nan" if np.isnan(obj) else ("inf" if obj > 0 else "-inf")}
    if isinstance(obj, dict):
        return {k: encode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [encode(v) for v in obj]
    return obj


def geometry(name, vertices, faces, masks, dtype):
    v = vertices.astype(dtype)
    vh, th = mesh_identity(v, faces)
    stream = io.BytesIO()
    np.savez(stream, **dict(masks))
    return {
        "name": name + "_" + dtype,
        "dtype": dtype,
        "vertices": v.ravel().tolist(),
        "faces": faces.ravel().tolist(),
        "weights": {k: a.tolist() for k, a in masks.items()},
        "pivot": masks.pivot.tolist(),
        "centerline_x": masks.centerline_x,
        "width_fixed_vertices": masks.width_fixed_vertices.tolist(),
        "width_pairs": masks.width_pairs.tolist() if masks.width_pairs is not None else None,
        "vertex_order_hash": vh,
        "topology_id": th,
        "nose_regions_npz_b64": base64.b64encode(stream.getvalue()).decode(),
        "cases": [],
    }


def evaluate(g, name, params=None, scale=0.1, mode=None):
    v = np.array(g["vertices"], dtype=g["dtype"]).reshape(-1, 3)
    f = np.array(g["faces"], dtype=np.int64).reshape(-1, 3)
    weights = {k: np.array(a, dtype=float) for k, a in g["weights"].items()}
    pairs = g["width_pairs"]
    pivot = g["pivot"]
    p = dict(ZERO) if params is None else dict(params)
    case = {"name": name, "params": p, "mm_to_world": scale, "mode": mode}
    before, faces_before = v.copy(), f.copy()
    try:
        if mode == "vertex_nan":
            v[0, 1] = np.nan
        if mode == "vertex_inf":
            v[0, 1] = np.inf
        if mode == "bad_face":
            f[0, 0] = len(v)
        if mode == "duplicate_face_index":
            f[0, 1] = f[0, 0]
        if mode == "float_faces":
            f = f.astype(float)
        if mode == "mask_short":
            weights["tip"] = weights["tip"][:-1]
        if mode == "mask_nan":
            weights["tip"][0] = np.nan
        if mode == "mask_inf":
            weights["tip"][0] = np.inf
        if mode == "mask_range":
            weights["tip"][0] = 2
        if mode == "bad_pivot":
            pivot = [0, 1]
        if mode == "pairs_reversed":
            pairs = [list(reversed(pair)) for pair in pairs]
        if mode == "pairs_duplicate":
            pairs = [*pairs, pairs[0]]
        if mode == "pairs_short":
            pairs = pairs[1:]
        if mode == "pairs_fractional":
            pairs = np.array(pairs, dtype=float)
        if mode == "unequal_weights":
            weights["tip"][np.flatnonzero(weights["tip"] > 0)[0]] *= 0.5
        if mode == "no_pairs":
            pairs = None
        # Binding after malformed inputs mirrors the actual Python validation order.
        masks = RegionMasks(
            v,
            f,
            weights,
            pivot=pivot,
            centerline_x=g["centerline_x"],
            vertex_order_hash=g["vertex_order_hash"],
            topology_id=g["topology_id"],
            width_pairs=pairs,
            width_fixed_vertices=g.get("width_fixed_vertices", []),
        )
        if mode == "changed_baseline":
            v[0, 2] += 0.01
        if mode == "changed_topology":
            f[[0, 1]] = f[[1, 0]]
        if mode == "forged_masks":
            masks = dict(masks)
        result, report = apply_nose_modifications_with_report(v, f, masks, p, scale)
        case["expected"] = {"positions": result.ravel().tolist(), "report": report}
        case["immutable"] = bool(np.array_equal(v, before) and np.array_equal(f, faces_before))
    except Exception as exc:
        case["error"] = {"class": type(exc).__name__, "code": getattr(exc, "code", "invalid")}
    g["cases"].append(case)


def add_cases(g, real=False):
    evaluate(g, "exact_zero", scale=None)
    for degrees in (-15, 15):
        evaluate(g, "rotation_" + str(degrees), {**ZERO, "tip_rotation_deg": degrees}, None)
    if not real:
        for key, bounds in LIMITS.items():
            for value in bounds:
                evaluate(
                    g,
                    key + "_" + str(value),
                    {**ZERO, key: value},
                    0.001 if key in ("dorsal_hump_mm", "tip_projection_mm") else 0.1,
                )
        for values in itertools.product((-3, 0, 1), (-4, 0, 2), (-2, 0, 2)):
            evaluate(g, "width_" + "_".join(map(str, values)), {**ZERO, **dict(zip(WIDTHS, values))}, 0.1)
        evaluate(g, "unsafe_nonwidth", {**ZERO, "tip_projection_mm": 4, "tip_width_mm": -3}, 1000.0)
        evaluate(
            g,
            "combined_six",
            {
                "dorsal_hump_mm": -0.2,
                "tip_projection_mm": 0.1,
                "tip_rotation_deg": 1.0,
                "tip_width_mm": -0.8,
                "alar_width_mm": 1.2,
                "bridge_width_mm": -0.4,
            },
            0.001,
        )
        for mode in (
            "vertex_nan",
            "vertex_inf",
            "bad_face",
            "duplicate_face_index",
            "float_faces",
            "mask_short",
            "mask_nan",
            "mask_inf",
            "mask_range",
            "bad_pivot",
            "pairs_reversed",
            "pairs_duplicate",
            "pairs_short",
            "pairs_fractional",
            "unequal_weights",
            "changed_baseline",
            "changed_topology",
            "forged_masks",
        ):
            evaluate(g, mode, mode=mode)
        evaluate(g, "missing_pairs", {**ZERO, "tip_width_mm": 1}, 0.1, "no_pairs")
        for label, patch in [
            ("boolean", {"tip_width_mm": True}),
            ("nan", {"tip_width_mm": float("nan")}),
            ("inf", {"tip_width_mm": float("inf")}),
            ("range", {"tip_width_mm": -4}),
            ("extra", {"unknown": 0}),
        ]:
            evaluate(g, "invalid_parameter_" + label, {**ZERO, **patch})
        missing = dict(ZERO)
        del missing["tip_width_mm"]
        evaluate(g, "missing_parameter", missing)
        for scale in (0, -1, float("nan"), float("inf"), True):
            evaluate(g, "invalid_scale_" + str(scale), scale=scale)
    for key in LIMITS:
        if key.endswith("_mm"):
            for value in LIMITS[key]:
                evaluate(g, "null_scale_" + key + "_" + str(value), {**ZERO, key: value}, None)
    if real:
        for values in itertools.product((-3, 0, 1), (-4, 0, 2), (-2, 0, 2)):
            if any(values):
                evaluate(
                    g, "null_width_combination_" + str(values), {**ZERO, **dict(zip(WIDTHS, values))}, None
                )


def real_roundtrip(source, mesh, masks):
    """Private local Python export regression; no coefficient, inference or public fixture."""
    output = ROOT / "outputs/frontend-parity-real-qa"
    output.mkdir(parents=True, exist_ok=True)
    landmarks = json.loads((source / "landmarks.json").read_text())
    assert landmarks["coordinate_system"] == "RH_Y_UP_Z_FORWARD"
    indices = []
    for landmark in landmarks["landmarks"].values():
        index = landmark["vertex_index"]
        assert isinstance(index, int) and 0 <= index < len(mesh.vertices)
        np.testing.assert_allclose(mesh.vertices[index], landmark["xyz"], rtol=0, atol=1e-6)
        indices.append(index)
    texture = np.asarray(mesh.visual.material.baseColorTexture)
    entries = []
    for degrees in (0, -15, 15):
        params = {**ZERO, "tip_rotation_deg": degrees}
        positions, diagnostics = apply_nose_modifications_with_report(
            mesh.vertices, mesh.faces, masks, params, None
        )
        if degrees == 0:
            np.testing.assert_array_equal(positions, mesh.vertices)
        payload = export_modified_glb(source / "original.glb", masks, params, None)
        _, reopened = load_editable_glb(io.BytesIO(payload))
        np.testing.assert_array_equal(reopened.faces, mesh.faces)
        np.testing.assert_allclose(reopened.vertices, positions, rtol=0, atol=4e-6)
        np.testing.assert_allclose(reopened.visual.uv, mesh.visual.uv, rtol=0, atol=1e-7)
        np.testing.assert_array_equal(np.asarray(reopened.visual.material.baseColorTexture), texture)
        for key in ("baseColorFactor", "roughnessFactor", "metallicFactor"):
            np.testing.assert_array_equal(
                getattr(reopened.visual.material, key), getattr(mesh.visual.material, key)
            )
        assert np.isfinite(reopened.vertex_normals).all()
        before, after = mesh.vertices[mesh.faces], reopened.vertices[reopened.faces]
        old_normal = np.cross(before[:, 1] - before[:, 0], before[:, 2] - before[:, 0])
        new_normal = np.cross(after[:, 1] - after[:, 0], after[:, 2] - after[:, 0])
        assert np.all(np.einsum("ij,ij->i", old_normal, new_normal) > 0)
        assert np.all(np.linalg.norm(new_normal, axis=1) > 0)
        landmark_error = float(np.max(np.abs(reopened.vertices[indices] - positions[indices])))
        assert landmark_error <= 4e-6
        (output / f"python-rotation-{degrees}.glb").write_bytes(payload)
        entries.append(
            {
                "rotation_deg": degrees,
                "landmark_max_error": landmark_error,
                "flipped_or_collapsed": 0,
                "report": diagnostics,
            }
        )
    (output / "python-roundtrip-report.json").write_text(
        json.dumps({"mm_to_world": None, "landmark_count": len(indices), "cases": entries}, indent=2)
    )
    print("Private Python real GLB roundtrip: baseline and rotation -15/+15 passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    fixtures = []
    if args.real:
        source = ROOT / "outputs/manual-qa"
        _, mesh = load_editable_glb(source / "original.glb")
        regions = json.loads((source / "nose_regions.json").read_text())
        scale = json.loads((source / "reconstruction_metadata.json").read_text())["scale"]
        assert scale["mm_to_world"] is None and scale["source"] == "pending_calibration"
        with np.load(source / "nose_regions.npz", allow_pickle=False) as data:
            masks = RegionMasks(
                mesh.vertices,
                mesh.faces,
                {k: data[k] for k in MASK_NAMES},
                pivot=regions["pivot"],
                centerline_x=regions["centerline_x"],
                vertex_order_hash=regions["vertex_order_hash"],
                topology_id=regions["topology_id"],
                width_pairs=regions["width_pairs"],
            )
        real_roundtrip(source, mesh, masks)
        for dtype in ("float32", "float64"):
            g = geometry("PRIVATE_REAL_FACEVERSE", mesh.vertices, mesh.faces, masks, dtype)
            add_cases(g, real=True)
            fixtures.append(g)
        path = ROOT / "outputs/frontend-parity-real-qa/fixture.json"
    else:
        with tempfile.TemporaryDirectory(prefix="synthetic-parity-") as temp:
            for adversarial in (False, True):
                directory = Path(temp) / str(adversarial)
                directory.mkdir()
                _, v, f, masks = _make_mesh(directory, adversarial=adversarial)
                for dtype in ("float32", "float64"):
                    g = geometry(
                        "SYNTHETIC_" + ("same_side_adversarial" if adversarial else "near_centerline"),
                        v,
                        f,
                        masks,
                        dtype,
                    )
                    add_cases(g)
                    fixtures.append(g)
            # Asymmetric curved midline: width tools preserve X, projection can move Z.
            _, cv, cf, cm = _make_mesh(Path(temp))
            cv = cv.copy()
            cv[27, 0] = 0.001
            cw = {k: a.copy() for k, a in cm.items()}
            cw["tip"][27] = 0.3
            vh, th = mesh_identity(cv, cf)
            cm = RegionMasks(
                cv,
                cf,
                cw,
                pivot=cm.pivot,
                centerline_x=0,
                vertex_order_hash=vh,
                topology_id=th,
                width_pairs=cm.width_pairs,
                width_fixed_vertices=[27],
            )
            for dtype in ("float32", "float64"):
                g = geometry("SYNTHETIC_curved_midline", cv, cf, cm, dtype)
                evaluate(g, "fixed_identity", scale=None)
                evaluate(g, "fixed_width", {**ZERO, "tip_width_mm": 0.5}, 0.1)
                evaluate(g, "fixed_projection", {**ZERO, "tip_projection_mm": 0.5}, 0.1)
                fixtures.append(g)
            # Explicit short-pivot synthetic fixture: both rotation endpoints must be accepted.
            _, rv, rf, rm = _make_mesh(Path(temp))
            for dtype in ("float32", "float64"):
                g = geometry("SYNTHETIC_rotation_anchor", rv, rf, rm, dtype)
                g["pivot"] = [0.0, -0.4, 0.02]
                evaluate(g, "rotation_identity", scale=None)
                for degrees in (-15, 15):
                    evaluate(
                        g, "accepted_rotation_" + str(degrees), {**ZERO, "tip_rotation_deg": degrees}, None
                    )
                evaluate(
                    g,
                    "accepted_combined_six",
                    {
                        "dorsal_hump_mm": -0.2,
                        "tip_projection_mm": 0.1,
                        "tip_rotation_deg": 2.0,
                        "tip_width_mm": -0.5,
                        "alar_width_mm": 0.2,
                        "bridge_width_mm": -0.4,
                    },
                    0.001,
                )
                fixtures.append(g)
            # Very small world units exercise float64 safety arithmetic with float32 storage.
            _, v, f, masks = _make_mesh(Path(temp))
            g = geometry("SYNTHETIC_small_world_units", v * 1e-10, f, masks, "float32")
            g["pivot"] = (np.array(g["pivot"]) * 1e-10).tolist()
            evaluate(g, "tiny_zero", scale=None)
            evaluate(g, "tiny_width", {**ZERO, "tip_width_mm": -3}, 0.1e-10)
            fixtures.append(g)
        path = HERE / "fixture.json"
    document = {
        "version": 2,
        "note": "PRIVATE REAL coordinates, metric scale stays null"
        if args.real
        else "SYNTHETIC TEST ONLY: explicit test coordinate scale, never a production calibration",
        "python_reference_sha256": hashlib.sha256((ROOT / "geometry/deform.py").read_bytes()).hexdigest(),
        "geometries": fixtures,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(encode(document), separators=(",", ":"), allow_nan=False))
    print(f"{path}: {len(fixtures)} geometries, {sum(len(g['cases']) for g in fixtures)} cases")


if __name__ == "__main__":
    main()
