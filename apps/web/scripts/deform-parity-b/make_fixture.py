"""Writes fixture.json: Python reference output of geometry/deform.py for the TypeScript port.

SYNTHETIC geometry only; no face, photo or AI data. TEST_SCALE is a test-only coordinate
conversion (like tests/test_width_safety.py), never a FaceVerse or production calibration.

The reference deform.py is read from a git ref (default worktree, the integrated
width-safety algorithm) without touching the working tree; set DEFORM_REF=worktree to use the
checked-out geometry/ instead (e.g. after that branch is merged). The resolved commit SHA is
stored in the fixture and printed by check.ts.

Run: python3 apps/web/scripts/deform-parity/make_fixture.py   (or `npm run parity`)
"""

import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REF = os.environ.get("DEFORM_REF", "worktree")


def load_reference():
    if REF == "worktree":
        sys.path.insert(0, str(ROOT))
        sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        return f"worktree@{sha}"
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", REF], capture_output=True, text=True)
    if sha.returncode:
        sys.exit(f"Cannot resolve {REF}; run `git fetch origin` or set DEFORM_REF=worktree.")
    pkg = Path(tempfile.mkdtemp(prefix="deform-ref-")) / "geometry"
    pkg.mkdir()
    for name in ("__init__.py", "nose_regions.py", "deform.py"):
        text = subprocess.run(["git", "-C", str(ROOT), "show", f"{REF}:geometry/{name}"], capture_output=True, text=True, check=True).stdout
        (pkg / name).write_text(text)
    sys.path.insert(0, str(pkg.parent))
    return f"{REF}@{sha.stdout.strip()}"


REFERENCE = load_reference()

import numpy as np  # noqa: E402

import geometry.deform as reference_module  # noqa: E402
from geometry.deform import LIMITS, apply_nose_modifications_with_report  # noqa: E402
from geometry.nose_regions import MASK_NAMES, RegionMasks, mesh_identity, smooth_falloff  # noqa: E402

TEST_SCALE = 0.1  # synthetic world units per nominal test mm (test only, as in test_width_safety.py)
GRID_SCALE = 0.05  # the original grid fixture's test-only conversion
WIDTHS = ("tip_width_mm", "alar_width_mm", "bridge_width_mm")
ZERO = {k: 0.0 for k in LIMITS}


def grid_mesh():
    """Bumped 40x24 grid, float32 like GLB positions; mirror pairs, no centre column."""
    cols, rows = 40, 24
    x, y = np.meshgrid(np.linspace(-3, 3, cols), np.linspace(-3, 3, rows))
    z = 1 + np.exp(-x * x - y * y)
    v = np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype(np.float32)
    ids = np.arange(len(v)).reshape(x.shape)
    a, b, c, d = [q.ravel() for q in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:])]
    f = np.concatenate((np.column_stack((a, b, c)), np.column_stack((b, d, c)))).astype(np.int64)
    vv = v.astype(float)
    w = {name: np.zeros(len(v)) for name in MASK_NAMES}
    w["tip"] = smooth_falloff(np.linalg.norm(vv[:, :2], axis=1), 0.1, 1.0)
    w["bridge"] = smooth_falloff(np.linalg.norm(vv[:, :2] - [0, 1.8], axis=1), 0.1, 0.7)
    w["dorsal_hump"] = smooth_falloff(np.abs(vv[:, 0]), 0.2, 0.9) * smooth_falloff(np.abs(vv[:, 1] - 1.0), 0.3, 1.2)
    for name, sign in (("alar_left", 1), ("alar_right", -1)):
        w[name] = smooth_falloff(np.hypot(np.abs(vv[:, 0]) - 1.8, vv[:, 1] + 0.6), 0.1, 0.6) * (sign * vv[:, 0] > 0)
    half = cols // 2
    pairs = np.column_stack((ids[:, half:].ravel(), ids[:, :half][:, ::-1].ravel()))
    return v, f, w, pairs, [0.0, -1.3, 1.0]


def width_mesh(adversarial=False):
    """Same construction as tests/test_width_safety.py::_make_mesh (asymmetric, centre column), float32."""
    xs = np.array([-0.4, -0.2, -0.1, -0.05, -0.02, 0, 0.02, 0.05, 0.1, 0.2, 0.4])
    if adversarial:
        xs = np.array([-1.0, -0.2, -0.1, 0, 0.1, 0.2, 1.0])
    vertices, faces, pairs = [], [], []
    w = {name: [] for name in MASK_NAMES}
    for region, offset in [("tip", 0), ("bridge", 3), ("alar", -3)]:
        start = len(vertices)
        ys = np.linspace(-0.5, 0.5, 5)
        for row, y in enumerate(ys):
            for column, x in enumerate(xs):
                actual_x = x * (1.15 if x < 0 else 1.0)  # deliberate asymmetry
                vertices.append([actual_x, y + offset, 0.1 * y + 0.03 * actual_x**2])
                if x > 0:
                    pairs.append([start + row * len(xs) + column, start + row * len(xs) + len(xs) - 1 - column])
                weight = smooth_falloff(abs(x), 0, 0.4) * smooth_falloff(abs(y), 0, 0.5)
                if adversarial:
                    weight = float(abs(x) == 0.2) * smooth_falloff(abs(y), 0, 0.5)
                for name in MASK_NAMES:
                    value = 0.0
                    if (region, name) in [("tip", "tip"), ("bridge", "bridge"), ("bridge", "dorsal_hump")]:
                        value = weight
                    if region == "alar" and ((name == "alar_left" and x > 0) or (name == "alar_right" and x < 0)):
                        value = weight
                    w[name].append(float(value))
        for row in range(len(ys) - 1):
            for column in range(len(xs) - 1):
                a = start + row * len(xs) + column
                b, c = a + 1, a + len(xs)
                faces.extend([[a, b, c], [b, c + 1, c]])
    v = np.array(vertices, dtype=np.float32)
    return v, np.array(faces, dtype=np.int64), {k: np.array(x) for k, x in w.items()}, np.array(pairs), [0.0, -6.0, 0.0]


def degenerate_mesh():
    """Valid indices, but one zero-area (collinear) triangle: the safety stage must reject it."""
    v = np.array([[1, 0, 0], [2, 0, 0], [3, 0, 0], [1, 1, 0], [2, 1, 0]], dtype=np.float32)
    f = np.array([[0, 1, 3], [1, 4, 3], [0, 1, 2]], dtype=np.int64)
    w = {name: np.zeros(len(v)) for name in MASK_NAMES}
    return v, f, w, None, [0.0, -5.0, 0.0]


def run(v, f, masks, params, scale):
    out, report = apply_nose_modifications_with_report(v, f, masks, params, scale)
    return {
        "params": params,
        "mm_to_world": scale,
        "expected": out.ravel().astype(float).tolist(),
        "report": report,
    }


def error_code(v, f, masks, params, scale):
    try:
        apply_nose_modifications_with_report(v, f, masks, params, scale)
    except Exception as exc:  # noqa: BLE001
        return getattr(exc, "code", "invalid")
    return "no error"


def pack(name, v, f, w, pairs, pivot, cases, errors):
    npz = io.BytesIO()
    np.savez(npz, **{k: w[k] for k in MASK_NAMES})
    vh, th = mesh_identity(v, f)
    return {
        "name": name,
        "vertices": v.ravel().astype(float).tolist(),
        "faces": f.ravel().tolist(),
        "vertex_order_hash": vh,
        "topology_id": th,
        "nose_regions_npz_b64": base64.b64encode(npz.getvalue()).decode(),
        "pivot": pivot,
        "centerline_x": 0.0,
        "width_pairs": None if pairs is None else pairs.tolist(),
        "cases": cases,
        "errors": errors,
    }


def bind(v, f, w, pairs, pivot, with_pairs=True):
    vh, th = mesh_identity(v, f)
    return RegionMasks(v, f, w, pivot=pivot, centerline_x=0, vertex_order_hash=vh, topology_id=th,
                       width_pairs=pairs if with_pairs else None)


meshes = []

# 1) Grid: every tool at both limits, rotation without scale, a mixed case.
v, f, w, pairs, pivot = grid_mesh()
m = bind(v, f, w, pairs, pivot)
cases = [{"name": "zero", **run(v, f, m, ZERO, GRID_SCALE)}]
for k, (lo, hi) in LIMITS.items():
    for label, value in (("max", hi), ("min", lo)):
        cases.append({"name": f"{k}_{label}", **run(v, f, m, {**ZERO, k: float(value)}, GRID_SCALE)})
for deg in (-15.0, 15.0):
    cases.append({"name": f"rotation_{deg:+.0f}_without_scale", **run(v, f, m, {**ZERO, "tip_rotation_deg": deg}, None)})
cases.append({"name": "mixed", **run(v, f, m, {"dorsal_hump_mm": -2.5, "tip_projection_mm": 1.5, "tip_rotation_deg": 7.0,
                                               "tip_width_mm": -0.8, "alar_width_mm": 1.2, "bridge_width_mm": -0.4}, GRID_SCALE)})
errors = [
    {"name": "scale_unavailable", "params": {**ZERO, "tip_projection_mm": 1.0}, "mm_to_world": None,
     "code": error_code(v, f, m, {**ZERO, "tip_projection_mm": 1.0}, None)},
    {"name": "symmetry_unavailable", "params": {**ZERO, "alar_width_mm": 1.0}, "mm_to_world": GRID_SCALE, "no_pairs": True,
     "code": error_code(v, f, bind(v, f, w, pairs, pivot, with_pairs=False), {**ZERO, "alar_width_mm": 1.0}, GRID_SCALE)},
]
meshes.append(pack("grid", v, f, w, pairs, pivot, cases, errors))

# 2) Width mesh from the Python safety tests: all 27 width boundary combinations at TEST_SCALE.
v, f, w, pairs, pivot = width_mesh()
m = bind(v, f, w, pairs, pivot)
cases = [{"name": "zero", **run(v, f, m, ZERO, TEST_SCALE)}]
for tip in (-3.0, 0.0, 1.0):
    for alar in (-4.0, 0.0, 2.0):
        for bridge in (-2.0, 0.0, 2.0):
            p = {**ZERO, "tip_width_mm": tip, "alar_width_mm": alar, "bridge_width_mm": bridge}
            cases.append({"name": f"widths_{tip:+g}_{alar:+g}_{bridge:+g}", **run(v, f, m, p, TEST_SCALE)})
cases.append({"name": "widths_with_hump", **run(v, f, m, {**ZERO, "tip_width_mm": -2.0, "alar_width_mm": -3.0,
                                                            "bridge_width_mm": -1.5, "dorsal_hump_mm": -3.0}, TEST_SCALE)})
# Rotating the tip strip around the far pivot breaks triangle quality before any width change:
# Python rejects it (width attenuation cannot repair a non-width failure).
unsafe_rot = {**ZERO, "tip_width_mm": -2.0, "tip_rotation_deg": 12.0}
errors = [{"name": "unsafe_non_width", "params": unsafe_rot, "mm_to_world": TEST_SCALE,
           "code": error_code(v, f, m, unsafe_rot, TEST_SCALE)}]
meshes.append(pack("width", v, f, w, pairs, pivot, cases, errors))

# 3) Adversarial mesh: pair protection alone would invert a same-side triangle -> triangle attenuation.
v, f, w, pairs, pivot = width_mesh(adversarial=True)
m = bind(v, f, w, pairs, pivot)
cases = [{"name": "tip_width_-3_triangle_attenuation", **run(v, f, m, {**ZERO, "tip_width_mm": -3.0}, TEST_SCALE)},
         {"name": "alar_width_-4", **run(v, f, m, {**ZERO, "alar_width_mm": -4.0}, TEST_SCALE)}]
meshes.append(pack("adversarial", v, f, w, pairs, pivot, cases, []))

# 4) Degenerate baseline: rejected even for the identity request.
v, f, w, pairs, pivot = degenerate_mesh()
m = bind(v, f, w, pairs, pivot, with_pairs=False)
errors = [{"name": "degenerate_baseline", "params": ZERO, "mm_to_world": TEST_SCALE, "code": error_code(v, f, m, ZERO, TEST_SCALE)}]
meshes.append(pack("degenerate", v, f, w, pairs, pivot, [], errors))

fixture = {
    "note": "SYNTHETIC parity fixture generated from geometry/deform.py; not a face, not AI output. "
    "TEST_SCALE values are test-only coordinate conversions, never production calibration.",
    "reference": REFERENCE,
    "python_reference_sha256": hashlib.sha256(Path(reference_module.__file__).read_bytes()).hexdigest(),
    "numpy": np.__version__,
    "meshes": meshes,
}
(HERE / "fixture.json").write_text(json.dumps(fixture, separators=(",", ":")))
n_cases = sum(len(x["cases"]) for x in meshes)
n_err = sum(len(x["errors"]) for x in meshes)
print(f"fixture.json: {len(meshes)} meshes, {n_cases} cases, {n_err} error cases, reference {REFERENCE}")
