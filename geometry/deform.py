"""Pure baseline-relative nose deformation in RH_Y_UP_Z_FORWARD."""

import math
from numbers import Real

import numpy as np

from geometry.nose_regions import RegionMasks, mesh_arrays, mesh_identity

LIMITS = {
    "dorsal_hump_mm": (-6, 4),
    "tip_projection_mm": (-5, 6),
    "tip_rotation_deg": (-25, 15),
    "tip_width_mm": (-6, 2),
    "alar_width_mm": (-8, 4),
    "bridge_width_mm": (-4, 4),
}


class ScaleUnavailable(ValueError):
    code = "scale_unavailable"


class SymmetryUnavailable(ValueError):
    code = "symmetry_unavailable"


# Engineering quality floors, relative to the supplied baseline, not anatomical limits.
CENTERLINE_RESERVE = 0.20
MIN_PROJECTED_AREA_RATIO = 0.20
MIN_EDGE_RATIO = 0.25
MAX_EDGE_RATIO = 4.0
MIN_SHAPE_RATIO = 0.20


class UnsafeDeformation(ValueError):
    code = "unsafe_deformation"


class WidthAttenuationWarning(UserWarning):
    """The nominal requested width was reduced; inspect the diagnostic companion API."""


def _paired_width_field(vertices, masks, parameters, scale):
    """Combine widths first, then smoothly limit inward motion of each explicit pair."""
    field = np.zeros(len(vertices), dtype=np.float64)
    positive, negative = masks.width_pairs.T
    with np.errstate(over="ignore", invalid="ignore"):
        requested = np.zeros(len(positive), dtype=np.float64)
        for parameter, influence in (
            ("tip_width_mm", masks["tip"]),
            ("bridge_width_mm", masks["bridge"]),
            ("alar_width_mm", masks["alar_left"] + masks["alar_right"]),
        ):
            # The binder permits a 1e-12 weight tolerance. Use shared support and exact symmetry.
            common = np.minimum(influence[positive], influence[negative])
            requested += 0.5 * scale * parameters[parameter] * common
    if not np.isfinite(requested).all():
        raise UnsafeDeformation("nonfinite requested width field")
    applied = requested.copy()
    inward = requested < 0
    radius = np.minimum(
        vertices[positive, 0] - masks.centerline_x, masks.centerline_x - vertices[negative, 0]
    )
    budget = (1 - CENTERLINE_RESERVE) * radius[inward]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        applied[inward] = -budget * np.tanh(-requested[inward] / budget)
    if not np.isfinite(applied).all():
        raise UnsafeDeformation("width pair has no representable contraction budget")
    field[positive], field[negative] = applied, -applied
    active = requested != 0
    fraction = float(np.min(np.abs(applied[active] / requested[active]))) if active.any() else 1.0
    return field, fraction


def _edges(vertices, faces):
    triangles = vertices[faces]
    return triangles[:, [1, 2, 0]] - triangles


class _WidthPath:
    """Monotone sufficient safety bounds for every t in [0, factor].

    Only X changes along this path, so face normals are affine in t and squared
    edge lengths are quadratic. Segment minima/maxima give a connected safe
    interval without assuming that final triangle quality alone is monotone.
    """

    def __init__(self, baseline, anchor, faces, lateral):
        reference = _edges(np.asarray(baseline, dtype=np.float64), faces)
        base_normal = np.cross(reference[:, 0], -reference[:, 2])
        normal_sq = np.einsum("ij,ij->i", base_normal, base_normal)
        self.reference_sq = np.einsum("ijk,ijk->ij", reference, reference)
        if (
            not np.isfinite(normal_sq).all()
            or np.any(normal_sq <= 0)
            or not np.isfinite(self.reference_sq).all()
            or np.any(self.reference_sq <= 0)
        ):
            raise UnsafeDeformation("degenerate or unrepresentable baseline triangles")
        initial = _edges(anchor, faces)
        dx = lateral[faces[:, [1, 2, 0]]] - lateral[faces]
        step = np.zeros(initial.shape, dtype=np.float64)
        step[:, :, 0] = dx
        initial_normal = np.cross(initial[:, 0], -initial[:, 2])
        normal_step = np.cross(step[:, 0], -initial[:, 2]) + np.cross(initial[:, 0], -step[:, 2])
        self.projection = np.einsum("ij,ij->i", base_normal, initial_normal) / normal_sq
        self.projection_step = np.einsum("ij,ij->i", base_normal, normal_step) / normal_sq
        self.a = dx * dx
        self.b = 2 * initial[:, :, 0] * dx
        self.c = np.einsum("ijk,ijk->ij", initial, initial)
        self.reference_sum = self.reference_sq.sum(axis=1)
        if not all(
            np.isfinite(a).all()
            for a in (
                self.projection,
                self.projection_step,
                self.a,
                self.b,
                self.c,
                self.reference_sum,
                self.c.sum(axis=1),
            )
        ):
            raise UnsafeDeformation("nonfinite deformation safety calculation")

    def safe(self, factor):
        end_sq = self.c + factor * (self.b + factor * self.a)
        turning = np.zeros(self.a.shape)
        np.divide(-self.b, 2 * self.a, out=turning, where=self.a > 0)
        turning = np.clip(turning, 0, factor)
        min_sq = self.c + turning * (self.b + turning * self.a)
        projected_min = np.minimum(self.projection, self.projection + factor * self.projection_step)
        largest_edge_sum = np.maximum(self.c.sum(axis=1), end_sq.sum(axis=1))
        return bool(
            np.all(projected_min >= MIN_PROJECTED_AREA_RATIO)
            and np.all(min_sq >= MIN_EDGE_RATIO**2 * self.reference_sq)
            and np.all(np.maximum(self.c, end_sq) <= MAX_EDGE_RATIO**2 * self.reference_sq)
            and np.all(projected_min * self.reference_sum >= MIN_SHAPE_RATIO * largest_edge_sum)
        )


def _safe_width_result(baseline, anchor, faces, lateral):
    """One scalar for the entire field preserves pairs, anchors and smooth falloff."""
    path = _WidthPath(baseline, anchor, faces, lateral)
    if not path.safe(0):
        raise UnsafeDeformation("non-width deformation is unsafe; width attenuation cannot repair it")
    factor = 1.0
    if not path.safe(1):
        low, high = 0.0, 1.0
        for _ in range(32):
            mid = (low + high) * 0.5
            if path.safe(mid):
                low = mid
            else:
                high = mid
        factor = low  # approach the safety boundary continuously from below
    for _ in range(9):
        candidate = anchor.copy()
        candidate[:, 0] += factor * lateral
        with np.errstate(over="ignore", invalid="ignore"):
            candidate = candidate.astype(baseline.dtype)
        if not np.isfinite(candidate).all():
            raise UnsafeDeformation("deformation produced nonfinite vertices")
        # Verify the actual returned dtype, not only an ideal float64 calculation.
        actual = candidate.astype(np.float64) - anchor
        if _WidthPath(baseline, anchor, faces, actual[:, 0]).safe(1):
            return candidate, factor
        factor *= 1 - 1e-6  # tiny dtype-rounding backoff, not a discontinuous half-step
    raise UnsafeDeformation("no representable safe width result")


def apply_nose_modifications(base_vertices, faces, region_masks, parameters, mm_to_world):
    """Return safe baseline-relative vertices; warn when nominal width is attenuated.

    All six parameters and the calibrated/estimated scale policy are unchanged.
    Use apply_nose_modifications_with_report for explicit per-update diagnostics.
    """
    result, report = apply_nose_modifications_with_report(
        base_vertices, faces, region_masks, parameters, mm_to_world
    )
    if report["attenuated"]:
        import warnings

        warnings.warn(
            "Requested width attenuated for mesh safety; use "
            "apply_nose_modifications_with_report for applied fractions.",
            WidthAttenuationWarning,
            stacklevel=2,
        )
    return result


def apply_nose_modifications_with_report(base_vertices, faces, region_masks, parameters, mm_to_world):
    """Return (vertices, width diagnostics). Nominal widths target total change, half/side.

    Narrowing uses pair-aware tanh saturation; a common adaptive factor then bounds
    projected face area, edge stretch and triangle shape over the entire width path.
    Report pair_min_fraction and triangle_fraction instead of claiming exact mm.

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
    report = {
        "requested_width_mm": {
            name: float(parameters[name]) for name in ("tip_width_mm", "alar_width_mm", "bridge_width_mm")
        },
        "pair_min_fraction": 1.0,
        "triangle_fraction": 1.0,
        "attenuated": False,
    }
    if not any(parameters.values()):
        _WidthPath(v, v.astype(float), f, np.zeros(len(v)))
        return v.copy(), report
    w = region_masks
    p = parameters
    if any(p[name] for name in ("tip_width_mm", "alar_width_mm", "bridge_width_mm")):
        if not w.width_symmetry_verified:
            raise SymmetryUnavailable("symmetry_unavailable: explicit matching width pairs required")
    scale = mm_to_world or 0.0
    delta = np.zeros(v.shape, dtype=np.float64)
    delta[:, 2] = scale * (p["dorsal_hump_mm"] * w["dorsal_hump"] + p["tip_projection_mm"] * w["tip"])
    angle = -math.radians(p["tip_rotation_deg"])
    c, s = math.cos(angle), math.sin(angle)
    local = v.astype(float) - w.pivot
    rotated = local.copy()
    rotated[:, 1] = c * local[:, 1] - s * local[:, 2]
    rotated[:, 2] = s * local[:, 1] + c * local[:, 2]
    delta += (rotated - local) * w["tip"][:, None]
    with np.errstate(over="ignore", invalid="ignore"):
        anchor = (v + delta).astype(v.dtype)
    if not np.isfinite(anchor).all():
        raise UnsafeDeformation("non-width deformation produced nonfinite vertices")
    lateral = np.zeros(len(v), dtype=np.float64)
    if any(p[name] for name in report["requested_width_mm"]):
        lateral, report["pair_min_fraction"] = _paired_width_field(v, w, p, scale)
    result, report["triangle_fraction"] = _safe_width_result(v, anchor.astype(float), f, lateral)
    report["attenuated"] = report["pair_min_fraction"] < 1 - 1e-10 or report["triangle_fraction"] < 1
    return result, report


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
