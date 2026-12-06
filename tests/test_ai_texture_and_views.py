"""Deterministic unit tests for the AI photo-space face mask and view checks (no weights/GPU)."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
tp = pytest.importorskip("ai.texture_projection")
from ai.view_validation import (  # noqa: E402
    DEFAULT_YAW_RANGES_DEG,
    ViewPolicy,
    ViewValidationError,
    check_view,
    coeff_layout,
    face_sharpness,
    yaw_deg,
)


def _ring(cx, cy, r, n=40):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def test_face_mask_zero_outside_one_inside_and_deterministic():
    lms = _ring(200, 200, 100)
    m = tp.face_photo_mask(lms, (400, 400), feather_frac=0.03)
    assert m.dtype == np.float32 and m.shape == (400, 400)
    assert m[200, 200] == 1.0
    assert m[200, 380] == 0.0 and m[10, 10] == 0.0  # outside the hull: earrings, hair, background
    size = np.sqrt(cv2.contourArea(cv2.convexHull(np.round(lms).astype(np.int32))))
    inner = int(200 + 100 - 0.03 * size - 2)
    assert m[200, inner] == 1.0  # erosion limited to the feather band
    assert np.array_equal(m, tp.face_photo_mask(lms, (400, 400), feather_frac=0.03))


def test_face_mask_keeps_nose_outside_face_oval_contour():
    # turned head: nose landmark sticks out past the cheek contour; the hull must keep it
    lms = np.vstack([_ring(200, 200, 80), [[320, 200]]])
    m = tp.face_photo_mask(lms, (400, 400))
    assert m[200, 300] > 0


class _Fit:
    def __init__(self):
        self.image_rgb = np.full((100, 100, 3), 128, np.uint8)
        # two triangles covering the image, facing the camera (normal z = -1), flat depth
        self.vs_proj = np.array([[10, 10, 5], [90, 10, 5], [10, 90, 5], [90, 90, 5]], np.float32)
        self.normals_cam = np.tile([0, 0, -1.0], (4, 1))


def test_view_samples_rejects_outside_mask(monkeypatch):
    fit = _Fit()
    tri = np.array([[0, 1, 2], [1, 3, 2]])
    monkeypatch.setattr(tp, "zbuffer_depth", lambda f, t: np.full((100, 100), 5.0, np.float32))
    t = np.array([0, 0, 1])
    w = np.array([[1, 0, 0], [0.4, 0.3, 0.3], [0, 1, 0]], np.float32)  # (10,10), ~(30,30), (90,90)
    mask = np.zeros((100, 100), np.float32)
    mask[20:60, 20:60] = 1.0
    _, wt_no, rej_no = tp.view_samples(fit, tri, t, w)
    _, wt, rej = tp.view_samples(fit, tri, t, w, photo_mask=mask)
    assert (wt_no > 0).all() and not rej_no.any()
    assert wt[1] > 0 and wt[0] == 0 and wt[2] == 0
    assert rej.tolist() == [True, False, True]


def test_coeff_layout_matches_upstream_split():
    fvd = {"idBase": np.zeros((3, 156)), "exBase": np.zeros((3, 177)), "texBase": np.zeros((3, 251))}
    L = coeff_layout(fvd)
    assert L["total"] == 621
    assert (L["angles"].start, L["trans"].start, L["eyes"].start) == (611, 614, 617)
    c = np.zeros(621)
    c[612] = np.deg2rad(-45)
    assert yaw_deg(c, L) == pytest.approx(-45)


def test_check_view_yaw_ranges_and_swap_hint():
    pol = ViewPolicy(yaw_ranges_deg=dict(DEFAULT_YAW_RANGES_DEG))
    assert check_view("front", -2.1, 280, 1600, pol) == []
    assert check_view("right_45", -45.9, 275, 1800, pol) == []
    assert check_view("left_45", 48.4, 263, 1800, pol) == []
    p = check_view("right_45", 48.4, 263, 1800, pol)
    assert len(p) == 1 and "looks like left_45" in p[0]
    assert any("blurry" in x for x in check_view("front", 0, 3.0, 1600, pol))
    assert any("too small" in x for x in check_view("front", 0, 300, 50, pol))


def test_yaw_ranges_configurable_by_env(monkeypatch):
    monkeypatch.setenv("RHINO_VIEW_YAW_RANGES", '{"front": [-5, 5]}')
    pol = ViewPolicy()
    assert pol.yaw_ranges_deg["front"] == (-5.0, 5.0)
    assert pol.yaw_ranges_deg["left_45"] == DEFAULT_YAW_RANGES_DEG["left_45"]
    assert check_view("front", 8, 300, 1600, pol)


def test_sharpness_drops_with_blur():
    rng = np.random.default_rng(0)
    img = (rng.random((600, 600, 3)) * 255).astype(np.uint8)
    lms = _ring(300, 300, 200)
    sharp = face_sharpness(img, lms)
    blurred = face_sharpness(cv2.GaussianBlur(img, (0, 0), 6), lms)
    assert sharp > 15 > blurred


def test_view_validation_error_message():
    e = ViewValidationError({"right_45": ["head yaw +48.4 deg outside expected [-70, -20]"]})
    assert isinstance(e, ValueError) and "right_45" in str(e)


def test_geometry_fit_flag_default_off_and_validated(monkeypatch):
    mf = pytest.importorskip("ai.multiview_fit")
    monkeypatch.delenv("RHINO_GEOMETRY_FIT", raising=False)
    assert mf.geometry_fit_mode() == "off"
    monkeypatch.setenv("RHINO_GEOMETRY_FIT", "bogus")
    with pytest.raises(ValueError):
        mf.geometry_fit_mode()


def test_geometry_fit_landmark_weights():
    mf = pytest.importorskip("ai.multiview_fit")
    w = mf._mp_weights()
    assert w.shape == (478,) and (w[468:] == 0).all() and (w[:468] > 0).all()
    assert all(0 <= i < 468 for i in mf.MP_NOSE_SET)
