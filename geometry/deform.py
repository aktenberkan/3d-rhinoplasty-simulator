"""Pure baseline-relative nose deformation in RH_Y_UP_Z_FORWARD."""

import math
from numbers import Real

import numpy as np

from geometry.nose_regions import RegionMasks, mesh_arrays, mesh_identity

LIMITS = {
    "dorsal_hump_mm": (-4, 2),
    "tip_projection_mm": (-4, 4),
    "tip_rotation_deg": (-15, 15),
    "tip_width_mm": (-3, 1),
    "alar_width_mm": (-4, 2),
    "bridge_width_mm": (-2, 2),
}


class ScaleUnavailable(ValueError):
    code = "scale_unavailable"


class SymmetryUnavailable(ValueError):
    code = "symmetry_unavailable"


def apply_nose_modifications(base_vertices, faces, region_masks, parameters, mm_to_world):
    """All six parameters required. Width values are total width changes (half/side).

    Positive rotation raises an anterior tip around explicit subnasale pivot.
    Nonzero mm parameters require a positive finite, externally justified scale.
    Degree-only rotation does not require metric scale. UV/faces are untouched.
    """
    v, f = mesh_arrays(base_vertices, faces)
    if not isinstance(region_masks, RegionMasks):
        raise ValueError("RegionMasks with verified correspondence required")
    if mesh_identity(v, f) != (region_masks.vertex_order_hash, region_masks.topology_id):
        raise ValueError("baseline topology or vertex order changed")
    if set(parameters) != set(LIMITS):
        raise ValueError("all six known parameters required")
    for name, value in parameters.items():
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError("parameters must be finite numbers")
        low, high = LIMITS[name]
        if not low <= value <= high:
            raise ValueError("parameter outside permitted range: " + name)
    if mm_to_world is not None and (
        isinstance(mm_to_world, bool)
        or not isinstance(mm_to_world, Real)
        or not math.isfinite(mm_to_world)
        or mm_to_world <= 0
    ):
        raise ValueError("scale must be null or finite positive number")
    if any(value for name, value in parameters.items() if name.endswith("_mm")) and mm_to_world is None:
        raise ScaleUnavailable("scale_unavailable: calibrate before millimetre deformation")
    if not any(parameters.values()):
        return v.copy()
    w = region_masks
    p = parameters
    if any(p[name] for name in ("tip_width_mm", "alar_width_mm", "bridge_width_mm")):
        if not w.width_symmetry_verified:
            raise SymmetryUnavailable("symmetry_unavailable: explicit matching width pairs required")
    scale = mm_to_world or 0.0
    delta = np.zeros(v.shape, dtype=np.float64)
    delta[:, 2] = scale * (p["dorsal_hump_mm"] * w["dorsal_hump"] + p["tip_projection_mm"] * w["tip"])
    side = np.sign(v[:, 0] - w.centerline_x)
    delta[:, 0] = (
        0.5
        * scale
        * side
        * (
            p["tip_width_mm"] * w["tip"]
            + p["bridge_width_mm"] * w["bridge"]
            + p["alar_width_mm"] * (w["alar_left"] + w["alar_right"])
        )
    )
    angle = -math.radians(p["tip_rotation_deg"])
    c, s = math.cos(angle), math.sin(angle)
    local = v.astype(float) - w.pivot
    rotated = local.copy()
    rotated[:, 1] = c * local[:, 1] - s * local[:, 2]
    rotated[:, 2] = s * local[:, 1] + c * local[:, 2]
    delta += (rotated - local) * w["tip"][:, None]
    with np.errstate(over="ignore", invalid="ignore"):
        result = (v + delta).astype(v.dtype)
    if not np.isfinite(result).all():
        raise ValueError("deformation produced nonfinite vertices")
    return result


def vertex_normals(vertices, faces):
    """Recompute area-weighted normals without changing indexing."""
    v, f = mesh_arrays(vertices, faces)
    triangles = v[f].astype(float)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    if np.any(np.linalg.norm(normals, axis=1) <= 1e-15):
        raise ValueError("degenerate triangles")
    out = np.zeros(v.shape, dtype=float)
    for column in range(3):
        np.add.at(out, f[:, column], normals)
    length = np.linalg.norm(out, axis=1)
    if np.any(length == 0) or not np.isfinite(length).all():
        raise ValueError("invalid vertex normals")
    return out / length[:, None]
