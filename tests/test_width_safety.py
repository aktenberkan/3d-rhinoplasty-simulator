"""Synthetic geometry only. TEST_SCALE is not a FaceVerse calibration."""

import io
import itertools
import warnings

import numpy as np
import pytest
import trimesh
from PIL import Image

from geometry.deform import (
    LIMITS,
    UnsafeDeformation,
    WidthAttenuationWarning,
    apply_nose_modifications,
    apply_nose_modifications_with_report,
)
from geometry.export import export_modified_glb, load_editable_glb
from geometry.nose_regions import MASK_NAMES, RegionMasks, mesh_identity, smooth_falloff

TEST_SCALE = 0.1  # synthetic world units / nominal test mm; no production metric claim
WIDTH_NAMES = ("tip_width_mm", "alar_width_mm", "bridge_width_mm")
BOUNDARIES = list(itertools.product((-3, 0, 1), (-4, 0, 2), (-2, 0, 2)))


def _make_mesh(directory, *, adversarial=False):
    xs = np.array([-0.4, -0.2, -0.1, -0.05, -0.02, 0, 0.02, 0.05, 0.1, 0.2, 0.4])
    if adversarial:
        xs = np.array([-1.0, -0.2, -0.1, 0, 0.1, 0.2, 1.0])
    vertices, faces, pairs = [], [], []
    weights = {name: [] for name in MASK_NAMES}
    for region, offset in [("tip", 0), ("bridge", 3), ("alar", -3)]:
        start = len(vertices)
        ys = np.linspace(-0.5, 0.5, 5)
        for row, y in enumerate(ys):
            for column, x in enumerate(xs):
                # Deliberate existing facial asymmetry; never reflect or "fix" baseline vertices.
                actual_x = x * (1.15 if x < 0 else 1.0)
                vertices.append([actual_x, y + offset, 0.1 * y + 0.03 * actual_x**2])
                if x > 0:
                    pairs.append(
                        [start + row * len(xs) + column, start + row * len(xs) + len(xs) - 1 - column]
                    )
                weight = smooth_falloff(abs(x), 0, 0.4) * smooth_falloff(abs(y), 0, 0.5)
                if adversarial:
                    weight = float(abs(x) == 0.2) * smooth_falloff(abs(y), 0, 0.5)
                for name in MASK_NAMES:
                    value = 0.0
                    if (region, name) in [("tip", "tip"), ("bridge", "bridge"), ("bridge", "dorsal_hump")]:
                        value = weight
                    if region == "alar" and (
                        (name == "alar_left" and x > 0) or (name == "alar_right" and x < 0)
                    ):
                        value = weight
                    weights[name].append(value)
        for row in range(len(ys) - 1):
            for column in range(len(xs) - 1):
                a = start + row * len(xs) + column
                b, c = a + 1, a + len(xs)
                faces.extend([[a, b, c], [b, c + 1, c]])
    v, f = np.array(vertices), np.array(faces)
    uv = np.column_stack(
        ((v[:, 0] - v[:, 0].min()) / np.ptp(v[:, 0]), (v[:, 1] - v[:, 1].min()) / np.ptp(v[:, 1]))
    )
    mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv, image=Image.new("RGB", (8, 8), "green"))
    path = directory / "synthetic.glb"
    mesh.export(path)
    _, baseline = load_editable_glb(path)
    np.testing.assert_array_equal(baseline.faces, f)
    v, f = baseline.vertices.copy(), baseline.faces.copy()
    vh, th = mesh_identity(v, f)
    masks = RegionMasks(
        v,
        f,
        weights,
        pivot=[0, -6, 0],
        centerline_x=0,
        vertex_order_hash=vh,
        topology_id=th,
        width_pairs=pairs,
    )
    return path, v, f, masks


@pytest.fixture(scope="module")
def width_mesh(tmp_path_factory):
    return _make_mesh(tmp_path_factory.mktemp("synthetic-widths"))


def _assert_quality(baseline, result, faces):
    original, changed = baseline[faces], result[faces]
    before = np.cross(original[:, 1] - original[:, 0], original[:, 2] - original[:, 0])
    after = np.cross(changed[:, 1] - changed[:, 0], changed[:, 2] - changed[:, 0])
    assert np.isfinite(result).all()
    assert np.all(np.linalg.norm(after, axis=1) > 0)
    dot = np.einsum("ij,ij->i", before, after)
    assert np.all(dot > 0), "winding changed"
    assert np.all(dot / np.einsum("ij,ij->i", before, before) >= 0.2 - 1e-6)
    old_edges = original[:, [1, 2, 0]] - original
    new_edges = changed[:, [1, 2, 0]] - changed
    old_sq = np.sum(old_edges**2, axis=2)
    new_sq = np.sum(new_edges**2, axis=2)
    ratios = np.sqrt(new_sq / old_sq)
    assert ratios.min() >= 0.25 - 1e-6
    assert ratios.max() <= 4 + 1e-6
    old_quality = np.linalg.norm(before, axis=1) / old_sq.sum(axis=1)
    new_quality = np.linalg.norm(after, axis=1) / new_sq.sum(axis=1)
    assert np.min(new_quality / old_quality) >= 0.2 - 1e-6


def _assert_width_invariants(v, result, masks, parameters):
    active = np.zeros(len(v), dtype=bool)
    for parameter, names in [
        ("tip_width_mm", ["tip"]),
        ("bridge_width_mm", ["bridge"]),
        ("alar_width_mm", ["alar_left", "alar_right"]),
    ]:
        if parameters[parameter]:
            for name in names:
                active |= masks[name] > 0
    np.testing.assert_array_equal(result[~active], v[~active])
    np.testing.assert_array_equal(result[:, 1:], v[:, 1:])
    np.testing.assert_array_equal(result[v[:, 0] == 0], v[v[:, 0] == 0])
    pos, neg = masks.width_pairs.T
    delta = result - v
    np.testing.assert_allclose(delta[pos, 0], -delta[neg, 0], atol=1e-14)
    np.testing.assert_allclose(result[pos, 0] + result[neg, 0], v[pos, 0] + v[neg, 0], atol=1e-14)
    assert np.all(result[pos, 0] > 0) and np.all(result[neg, 0] < 0)
    assert np.all(result[pos, 0] >= 0.2 * v[pos, 0] - 1e-14)
    assert np.all(result[neg, 0] <= 0.2 * v[neg, 0] + 1e-14)


@pytest.mark.parametrize("widths", BOUNDARIES, ids=lambda values: str(values))
def test_all_width_boundaries_and_combinations_export_safely(width_mesh, widths):
    path, v, f, masks = width_mesh
    parameters = dict.fromkeys(LIMITS, 0.0)
    parameters.update(zip(WIDTH_NAMES, widths))
    before, before_faces = v.copy(), f.copy()
    weights_before = {name: values.copy() for name, values in masks.items()}
    pair_before = masks.width_pairs.copy()
    baseline_bytes = path.read_bytes()
    result, report = apply_nose_modifications_with_report(v, f, masks, parameters, TEST_SCALE)
    _assert_quality(v, result, f)
    _assert_width_invariants(v, result, masks, parameters)
    repeated, repeated_report = apply_nose_modifications_with_report(v, f, masks, parameters, TEST_SCALE)
    np.testing.assert_array_equal(repeated, result)
    assert repeated_report == report
    assert report["requested_width_mm"] == dict(zip(WIDTH_NAMES, widths))
    assert report["triangle_fraction"] > 0
    if not any(widths):
        np.testing.assert_array_equal(result, v)
        assert result is not v and not report["attenuated"]
    else:
        for value, names in zip(widths, [("tip",), ("alar_left", "alar_right"), ("bridge",)]):
            if value:
                intended = np.logical_or.reduce([masks[name] > 0 for name in names]) & (v[:, 0] != 0)
                assert np.any(result[intended, 0] != v[intended, 0])
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", WidthAttenuationWarning)
        payload = export_modified_glb(path, masks, parameters, TEST_SCALE)
    assert bool(captured) == report["attenuated"]
    _, exported = load_editable_glb(io.BytesIO(payload))
    _assert_quality(v, exported.vertices, f)
    np.testing.assert_allclose(exported.vertices, result, atol=1e-7)
    np.testing.assert_array_equal(exported.faces, f)
    _, baseline = load_editable_glb(path)
    np.testing.assert_array_equal(exported.visual.uv, baseline.visual.uv)
    np.testing.assert_array_equal(
        np.asarray(exported.visual.material.baseColorTexture),
        np.asarray(baseline.visual.material.baseColorTexture),
    )
    np.testing.assert_array_equal(v, before)
    np.testing.assert_array_equal(f, before_faces)
    np.testing.assert_array_equal(masks.width_pairs, pair_before)
    for name in masks:
        np.testing.assert_array_equal(masks[name], weights_before[name])
    assert path.read_bytes() == baseline_bytes


def test_regression_constant_displacement_crosses_centerline(width_mesh):
    _, v, _, masks = width_mesh
    inner = np.flatnonzero((v[:, 0] > 0) & (v[:, 0] < 0.03) & (masks["tip"] > 0.9))
    assert len(inner)
    legacy_x = v[inner, 0] - 0.5 * TEST_SCALE * 3 * masks["tip"][inner]
    assert np.any(legacy_x < 0), "fixture must exercise the reported failure mechanism"


def test_pair_protection_alone_cannot_prevent_same_side_triangle_inversion(tmp_path):
    path, v, f, masks = _make_mesh(tmp_path, adversarial=True)
    parameters = dict.fromkeys(LIMITS, 0.0)
    parameters["tip_width_mm"] = -3
    # Both vertices stay positive, but the movable .2 vertex can pass its fixed .1 neighbour.
    pair_only_x = 0.2 - 0.8 * 0.2 * np.tanh(0.15 / (0.8 * 0.2))
    assert 0 < pair_only_x < 0.1
    result, report = apply_nose_modifications_with_report(v, f, masks, parameters, TEST_SCALE)
    assert 0 < report["triangle_fraction"] < 1
    _assert_quality(v, result, f)
    _assert_width_invariants(v, result, masks, parameters)
    with pytest.warns(WidthAttenuationWarning):
        payload = export_modified_glb(path, masks, parameters, TEST_SCALE)
    _, exported = load_editable_glb(io.BytesIO(payload))
    _assert_quality(v, exported.vertices, f)
    np.testing.assert_array_equal(exported.faces, f)


@pytest.mark.parametrize("widths", [(-3, -4, -2), (1, 2, 2), (-3, 2, -2)])
def test_float32_returned_geometry_is_checked(width_mesh, widths):
    _, original, faces, masks = width_mesh
    v = original.astype(np.float32)
    vh, th = mesh_identity(v, faces)
    bound = RegionMasks(
        v,
        faces,
        dict(masks),
        pivot=masks.pivot,
        centerline_x=0,
        vertex_order_hash=vh,
        topology_id=th,
        width_pairs=masks.width_pairs,
    )
    parameters = dict.fromkeys(LIMITS, 0.0)
    parameters.update(zip(WIDTH_NAMES, widths))
    result, _ = apply_nose_modifications_with_report(v, faces, bound, parameters, TEST_SCALE)
    assert result.dtype == np.float32
    _assert_quality(v.astype(float), result.astype(float), faces)
    np.testing.assert_array_equal(result[:, 1:], v[:, 1:])


def test_warning_and_explicit_diagnostics_preserve_array_api(width_mesh):
    _, v, f, masks = width_mesh
    parameters = dict.fromkeys(LIMITS, 0.0)
    parameters["bridge_width_mm"] = -2
    result, report = apply_nose_modifications_with_report(v, f, masks, parameters, TEST_SCALE)
    assert report["attenuated"] and report["pair_min_fraction"] < 1
    with pytest.warns(WidthAttenuationWarning):
        array_only = apply_nose_modifications(v, f, masks, parameters, TEST_SCALE)
    assert isinstance(array_only, np.ndarray)
    np.testing.assert_array_equal(array_only, result)


def test_smooth_sweep_preserves_quality_and_avoids_displacement_jumps(width_mesh):
    _, v, f, masks = width_mesh
    previous, previous_width = v.copy(), 0.0
    for width in np.linspace(0, -3, 61):
        parameters = dict.fromkeys(LIMITS, 0.0)
        parameters["tip_width_mm"] = float(width)
        result, _ = apply_nose_modifications_with_report(v, f, masks, parameters, TEST_SCALE)
        _assert_quality(v, result, f)
        # Smooth contraction starts with unit slope and saturates; never jumps to a hard cap.
        assert np.max(np.abs(result - previous)) <= 0.5 * TEST_SCALE * abs(width - previous_width) + 1e-10
        previous, previous_width = result, width


def test_unsafe_non_width_request_is_explicitly_rejected(width_mesh):
    _, v, f, masks = width_mesh
    parameters = dict.fromkeys(LIMITS, 0.0)
    parameters.update(tip_projection_mm=4, tip_width_mm=-3)
    with pytest.raises(UnsafeDeformation, match="non-width deformation is unsafe"):
        apply_nose_modifications_with_report(v, f, masks, parameters, 1000.0)


def test_adaptive_factor_transition_does_not_jump(tmp_path):
    _, v, f, masks = _make_mesh(tmp_path, adversarial=True)
    previous = v.copy()
    attenuation_seen = False
    previous_fraction = 1.0
    for width in np.linspace(0, -3, 301):
        parameters = dict.fromkeys(LIMITS, 0.0)
        parameters["tip_width_mm"] = float(width)
        result, report = apply_nose_modifications_with_report(v, f, masks, parameters, TEST_SCALE)
        _assert_quality(v, result, f)
        assert np.max(np.abs(result - previous)) <= 0.5 * TEST_SCALE * 0.01 + 1e-9
        assert abs(report["triangle_fraction"] - previous_fraction) < 0.05
        attenuation_seen |= report["triangle_fraction"] < 1
        previous, previous_fraction = result, report["triangle_fraction"]
    assert attenuation_seen


def test_zero_area_baseline_is_rejected_even_for_identity():
    v = np.array([[-1.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]])
    f = np.array([[0, 1, 2]])
    vh, th = mesh_identity(v, f)
    masks = RegionMasks(
        v,
        f,
        {name: np.zeros(3) for name in MASK_NAMES},
        pivot=[0, -1, 0],
        centerline_x=0,
        vertex_order_hash=vh,
        topology_id=th,
    )
    with pytest.raises(UnsafeDeformation, match="degenerate"):
        apply_nose_modifications(v, f, masks, dict.fromkeys(LIMITS, 0), None)


@pytest.mark.parametrize("name,value", [(name, value) for name in WIDTH_NAMES for value in LIMITS[name]])
def test_width_safety_does_not_bypass_null_scale_policy(width_mesh, name, value):
    from geometry.deform import ScaleUnavailable

    _, v, f, masks = width_mesh
    parameters = dict.fromkeys(LIMITS, 0.0)
    parameters[name] = value
    with pytest.raises(ScaleUnavailable):
        apply_nose_modifications_with_report(v, f, masks, parameters, None)


def test_degree_only_rotation_remains_available_without_metric_scale(width_mesh):
    _, v, f, masks = width_mesh
    parameters = dict.fromkeys(LIMITS, 0.0)
    parameters["tip_rotation_deg"] = 1
    result, report = apply_nose_modifications_with_report(v, f, masks, parameters, None)
    _assert_quality(v, result, f)
    assert np.any(result != v) and not report["attenuated"]


def test_existing_export_orientation_guard_still_rejects_invalid_engine_output(width_mesh, monkeypatch):
    path, v, f, masks = width_mesh
    invalid = v.copy()
    invalid[f[0, :2]] = invalid[f[0, :2][::-1]]
    monkeypatch.setattr("geometry.export.apply_nose_modifications", lambda *args: invalid)
    with pytest.raises(ValueError, match="export would flip or collapse a face"):
        export_modified_glb(path, masks, dict.fromkeys(LIMITS, 0.0), TEST_SCALE)


def test_explicit_nonzero_centerline_and_baseline_asymmetry_are_preserved(width_mesh):
    _, v, f, masks = width_mesh
    parameters = dict.fromkeys(LIMITS, 0.0)
    parameters.update(tip_width_mm=-3, alar_width_mm=2, bridge_width_mm=-2)
    expected, _ = apply_nose_modifications_with_report(v, f, masks, parameters, TEST_SCALE)
    offset = np.array([2.37, 0.0, 0.0])
    shifted = v + offset
    vh, th = mesh_identity(shifted, f)
    bound = RegionMasks(
        shifted,
        f,
        dict(masks),
        pivot=masks.pivot + offset,
        centerline_x=2.37,
        vertex_order_hash=vh,
        topology_id=th,
        width_pairs=masks.width_pairs,
    )
    result, _ = apply_nose_modifications_with_report(shifted, f, bound, parameters, TEST_SCALE)
    np.testing.assert_allclose(result, expected + offset, atol=1e-9, rtol=0)
    center = v[:, 0] == 0
    np.testing.assert_array_equal(result[center], shifted[center])


@pytest.mark.parametrize("adversarial", [False, True])
def test_entire_accepted_width_path_has_safe_orientation_and_shape(tmp_path, adversarial):
    _, v, f, masks = _make_mesh(tmp_path, adversarial=adversarial)
    parameters = dict.fromkeys(LIMITS, 0.0)
    parameters.update(tip_width_mm=-3, alar_width_mm=2, bridge_width_mm=-2)
    result, _ = apply_nose_modifications_with_report(v, f, masks, parameters, TEST_SCALE)
    for fraction in np.linspace(0, 1, 31):
        _assert_quality(v, v + fraction * (result - v), f)


def test_float32_small_world_units_do_not_underflow_safety_normals(width_mesh):
    _, original, faces, masks = width_mesh
    unit_scale = 1e-10  # synthetic change of world units, not an anatomical calibration
    v = (original * unit_scale).astype(np.float32)
    vh, th = mesh_identity(v, faces)
    bound = RegionMasks(
        v,
        faces,
        dict(masks),
        pivot=masks.pivot * unit_scale,
        centerline_x=0,
        vertex_order_hash=vh,
        topology_id=th,
        width_pairs=masks.width_pairs,
    )
    parameters = dict.fromkeys(LIMITS, 0.0)
    identity = apply_nose_modifications(v, faces, bound, parameters, None)
    np.testing.assert_array_equal(identity, v)
    parameters["tip_width_mm"] = -3
    result, _ = apply_nose_modifications_with_report(v, faces, bound, parameters, TEST_SCALE * unit_scale)
    _assert_quality(v.astype(float), result.astype(float), faces)
    assert result.dtype == np.float32 and np.any(result != v)
