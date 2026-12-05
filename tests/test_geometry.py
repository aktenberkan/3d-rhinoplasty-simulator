import numpy as np
import pytest

from geometry.deform import LIMITS, ScaleUnavailable
from geometry.deform import apply_nose_modifications as apply
from geometry.nose_regions import RegionMasks, mesh_identity, smooth_falloff


def test_identity_immutable_deterministic(geometry_case):
    v, f, w, p = geometry_case
    before, faces = v.copy(), f.copy()
    v.flags.writeable = f.flags.writeable = False
    result = apply(v, f, w, p, None)
    assert np.array_equal(result, v) and result is not v
    p.update(tip_projection_mm=1, tip_rotation_deg=5, alar_width_mm=-1)
    a, b = apply(v, f, w, p, 0.1), apply(v, f, w, p, 0.1)
    assert np.array_equal(a, b)
    assert np.array_equal(a[8:], v[8:])
    assert np.array_equal(v, before) and np.array_equal(f, faces)
    assert np.array_equal(apply(v, f, w, dict.fromkeys(p, 0), None), before)
    assert a.shape == v.shape and np.isfinite(a).all()


@pytest.mark.parametrize("name", LIMITS)
def test_effect_symmetry_and_intended_support(geometry_case, name):
    v, f, w, p = geometry_case
    p[name] = 1
    out = apply(v, f, w, p, 0.1)
    displacement = out - v
    mask = {
        "dorsal_hump_mm": w["dorsal_hump"],
        "tip_projection_mm": w["tip"],
        "tip_rotation_deg": w["tip"],
        "tip_width_mm": w["tip"],
        "alar_width_mm": w["alar_left"] + w["alar_right"],
        "bridge_width_mm": w["bridge"],
    }[name]
    assert np.any(displacement[mask > 0])
    assert not np.any(displacement[mask == 0])
    for left, right in ((0, 1), (2, 3), (4, 5), (6, 7)):
        np.testing.assert_allclose(displacement[left], displacement[right] * [-1, 1, 1], atol=1e-12)
    if name == "tip_rotation_deg":
        assert displacement[0, 1] > 0  # positive means tip up
    if name.endswith("width_mm"):
        assert out[10, 0] == v[10, 0]  # stable centerline


@pytest.mark.parametrize("name", LIMITS)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), "1", True, 100, -100])
def test_invalid_parameters(geometry_case, name, value):
    v, f, w, p = geometry_case
    p[name] = value
    with pytest.raises(ValueError):
        apply(v, f, w, p, 0.1)


def test_null_scale_and_validation(geometry_case):
    v, f, w, p = geometry_case
    p["tip_rotation_deg"] = 1
    assert not np.array_equal(apply(v, f, w, p, None), v)
    p["tip_projection_mm"] = 1
    with pytest.raises(ScaleUnavailable, match="scale_unavailable"):
        apply(v, f, w, p, None)
    for scale in (0, -1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            apply(v, f, w, p, scale)
    with pytest.raises(ValueError):
        apply(v, f, w, {}, 0.1)
    with pytest.raises(ValueError):
        apply(v, f, dict(w), p, 0.1)


def test_correspondence_and_invalid_arrays(geometry_case):
    v, f, w, p = geometry_case
    for bad in (v[::-1], np.full(v.shape, np.nan), np.full(v.shape, np.inf), v[:, :2]):
        with pytest.raises(ValueError):
            apply(bad, f, w, p, None)
    for bad in (f[::-1], f.astype(float), np.full_like(f, -1), np.full_like(f, len(v)), f[:, :2]):
        with pytest.raises(ValueError):
            apply(v, bad, w, p, None)
    vh, th = mesh_identity(v, f)
    for bad in (np.zeros(len(v) - 1), np.full(len(v), np.nan), np.full(len(v), np.inf), np.full(len(v), 1.1)):
        weights = {**dict(w), "tip": bad}
        with pytest.raises(ValueError):
            RegionMasks(v, f, weights, pivot=[0, 0, 0], centerline_x=0, vertex_order_hash=vh, topology_id=th)
    with pytest.raises(ValueError):
        RegionMasks(v, f, dict(w), pivot=[0, 0, 0], centerline_x=0, vertex_order_hash="wrong", topology_id=th)


def test_smooth_falloff():
    np.testing.assert_allclose(smooth_falloff([0, 1, 1.5, 2, 3], 1, 2), [1, 1, 0.5, 0, 0])
    with pytest.raises(ValueError):
        smooth_falloff([1], 2, 1)


def test_anchors_pair_side_and_overlap_validation(geometry_case):
    v, f, w, _ = geometry_case
    vh, th = mesh_identity(v, f)
    for weights, pivot in [
        ({**dict(w), "tip": np.ones(len(v))}, [0, 0, 0]),
        (dict(w), v[0]),
        ({**dict(w), "alar_left": w["alar_right"]}, [0, 0, 0]),
    ]:
        with pytest.raises(ValueError):
            RegionMasks(v, f, weights, pivot=pivot, centerline_x=0, vertex_order_hash=vh, topology_id=th)


def test_missing_width_correspondence_blocks_only_width_controls(geometry_case):
    from geometry.deform import SymmetryUnavailable

    v, f, w, p = geometry_case
    vh, th = mesh_identity(v, f)
    unpaired = RegionMasks(v, f, dict(w), pivot=w.pivot, centerline_x=0, vertex_order_hash=vh, topology_id=th)
    np.testing.assert_array_equal(apply(v, f, unpaired, p, None), v)
    p["tip_projection_mm"] = 1
    assert np.any(apply(v, f, unpaired, p, 0.1) != v)
    p["tip_width_mm"] = 1
    with pytest.raises(SymmetryUnavailable, match="symmetry_unavailable"):
        apply(v, f, unpaired, p, 0.1)


@pytest.mark.parametrize(
    "pairs",
    [
        [[1, 0], [3, 2]],  # incomplete coverage
        [[1, 0], [3, 2], [5, 4], [7, 6], [1, 8]],  # duplicate
        [[0, 1], [3, 2], [5, 4], [7, 6]],  # reversed side
        [[1, 0], [3, 2], [5, 4], [7, 99]],  # out of bounds
        [[1.0, 0.0], [3.0, 2.0], [5.0, 4.0], [7.0, 6.0]],  # noninteger indices
        [1, 0, 3, 2],  # malformed shape
    ],
)
def test_reject_invalid_width_pairs(geometry_case, pairs):
    v, f, w, _ = geometry_case
    vh, th = mesh_identity(v, f)
    with pytest.raises(ValueError):
        RegionMasks(
            v,
            f,
            dict(w),
            pivot=w.pivot,
            centerline_x=0,
            vertex_order_hash=vh,
            topology_id=th,
            width_pairs=pairs,
        )


def test_reject_asymmetric_width_weights_and_preserve_asymmetric_baseline(geometry_case):
    v, f, w, p = geometry_case
    vh, th = mesh_identity(v, f)
    weights = {name: values.copy() for name, values in w.items()}
    weights["tip"][0] = 0.9
    with pytest.raises(ValueError, match="paired width weights"):
        RegionMasks(
            v,
            f,
            weights,
            pivot=w.pivot,
            centerline_x=0,
            vertex_order_hash=vh,
            topology_id=th,
            width_pairs=w.width_pairs,
        )
    # Corresponding real vertices need not be mirror positions. Preserve pre-existing asymmetry.
    baseline = v.copy()
    baseline[0, 0] -= 0.3
    vh, th = mesh_identity(baseline, f)
    bound = RegionMasks(
        baseline,
        f,
        dict(w),
        pivot=w.pivot,
        centerline_x=0,
        vertex_order_hash=vh,
        topology_id=th,
        width_pairs=w.width_pairs,
    )
    p["tip_width_mm"] = 1
    out = apply(baseline, f, bound, p, 0.1)
    delta = out - baseline
    np.testing.assert_allclose(delta[0], -delta[1])
    np.testing.assert_allclose(out[0, 0] + out[1, 0], baseline[0, 0] + baseline[1, 0])
