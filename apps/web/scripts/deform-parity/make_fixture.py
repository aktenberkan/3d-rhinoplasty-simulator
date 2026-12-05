"""Writes fixture.json: Python reference output of geometry/deform.py for the TypeScript port.

SYNTHETIC geometry only (a bumped grid like scripts/benchmark.py); no face or photo data.
Run from anywhere: python3 apps/web/scripts/deform-parity/make_fixture.py
"""

import base64
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))  # repo root, for geometry/

import numpy as np  # noqa: E402

from geometry.deform import LIMITS, apply_nose_modifications  # noqa: E402
from geometry.nose_regions import MASK_NAMES, RegionMasks, mesh_identity, smooth_falloff  # noqa: E402

COLS, ROWS = 40, 24  # COLS even: mirror pairs need no centre column (centerline vertices stay fixed)
x, y = np.meshgrid(np.linspace(-3, 3, COLS), np.linspace(-3, 3, ROWS))
z = 1 + np.exp(-x * x - y * y)
v = np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype(np.float32)  # GLB positions are float32
ids = np.arange(len(v)).reshape(x.shape)
a, b, c, d = [q.ravel() for q in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:])]
f = np.concatenate((np.column_stack((a, b, c)), np.column_stack((b, d, c)))).astype(np.int64)

vv = v.astype(float)
weights = {name: np.zeros(len(v)) for name in MASK_NAMES}
weights["tip"] = smooth_falloff(np.linalg.norm(vv[:, :2], axis=1), 0.1, 1.0)
weights["bridge"] = smooth_falloff(np.linalg.norm(vv[:, :2] - [0, 1.8], axis=1), 0.1, 0.7)
weights["dorsal_hump"] = smooth_falloff(np.abs(vv[:, 0]), 0.2, 0.9) * smooth_falloff(np.abs(vv[:, 1] - 1.0), 0.3, 1.2)
for name, sign in (("alar_left", 1), ("alar_right", -1)):
    # Mirror-symmetric support (|x|), restricted to its own side.
    weights[name] = smooth_falloff(np.hypot(np.abs(vv[:, 0]) - 1.8, vv[:, 1] + 0.6), 0.1, 0.6) * (sign * vv[:, 0] > 0)
half = COLS // 2
pairs = np.column_stack((ids[:, half:].ravel(), ids[:, :half][:, ::-1].ravel()))
vh, th = mesh_identity(v, f)
pivot = [0.0, -1.3, 1.0]
masks = RegionMasks(v, f, weights, pivot=pivot, centerline_x=0, vertex_order_hash=vh, topology_id=th, width_pairs=pairs)

zero = {k: 0.0 for k in LIMITS}
cases = [("zero", zero)]
for k, (lo, hi) in LIMITS.items():
    cases.append((k + "_max", {**zero, k: float(hi)}))
    cases.append((k + "_min", {**zero, k: float(lo)}))
cases.append(("combined", {"dorsal_hump_mm": -2.5, "tip_projection_mm": 1.5, "tip_rotation_deg": 7.0,
                           "tip_width_mm": -0.8, "alar_width_mm": 1.2, "bridge_width_mm": -0.4}))
MM = 0.05
out_cases = []
for name, params in cases:
    out = apply_nose_modifications(v, f, masks, params, MM)
    out_cases.append({"name": name, "params": params, "expected": out.ravel().astype(float).tolist()})

errors = []
for name, params, scale in (
    ("scale_unavailable", {**zero, "tip_projection_mm": 1.0}, None),
):
    try:
        apply_nose_modifications(v, f, masks, params, scale)
    except Exception as exc:  # noqa: BLE001
        errors.append({"name": name, "params": params, "mm_to_world": scale, "code": getattr(exc, "code", "invalid")})
unpaired = RegionMasks(v, f, weights, pivot=pivot, centerline_x=0, vertex_order_hash=vh, topology_id=th)
try:
    apply_nose_modifications(v, f, unpaired, {**zero, "alar_width_mm": 1.0}, MM)
except Exception as exc:  # noqa: BLE001
    errors.append({"name": "symmetry_unavailable", "params": {**zero, "alar_width_mm": 1.0}, "mm_to_world": MM,
                   "code": exc.code, "no_pairs": True})
# Rotation is degree-only and must work without metric scale.
rot_only = apply_nose_modifications(v, f, masks, {**zero, "tip_rotation_deg": 10.0}, None)
out_cases.append({"name": "rotation_without_scale", "params": {**zero, "tip_rotation_deg": 10.0},
                  "mm_to_world": None, "expected": rot_only.ravel().astype(float).tolist()})

npz = io.BytesIO()
np.savez(npz, **{k: weights[k] for k in MASK_NAMES})
fixture = {
    "note": "SYNTHETIC parity fixture generated from geometry/deform.py; not a face, not AI output",
    "vertices": v.ravel().astype(float).tolist(),
    "faces": f.ravel().tolist(),
    "vertex_order_hash": vh,
    "topology_id": th,
    "nose_regions_npz_b64": base64.b64encode(npz.getvalue()).decode(),
    "pivot": pivot,
    "centerline_x": 0.0,
    "width_pairs": pairs.tolist(),
    "mm_to_world": MM,
    "cases": out_cases,
    "errors": errors,
}
(HERE / "fixture.json").write_text(json.dumps(fixture, separators=(",", ":")))
print(f"fixture.json: {len(v)} vertices, {len(out_cases)} cases, {len(errors)} error cases")
