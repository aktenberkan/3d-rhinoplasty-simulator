"""EXPERIMENTAL geometry fit: profile-silhouette alignment and loss on synthetic data.

Uses the FaceVerse mean shape when the model file exists (CPU only, no photos, no GPU).
"""

import numpy as np
import pytest

pf = pytest.importorskip("ai.profile_fit")
adapter_mod = pytest.importorskip("ai.faceverse_adapter")
if not adapter_mod.FACEVERSE_NPY.exists():
    pytest.skip("FaceVerse model file not present", allow_module_level=True)


@pytest.fixture(scope="module")
def model():
    d = np.load(adapter_mod.FACEVERSE_NPY, allow_pickle=True).item()
    return d["meanshape"] / 100.0, np.asarray(d["keypoints_mediapipe"]).reshape(-1), np.asarray(d["tri"])


def _render_edge(vs, kp, tri, pitch, yaw, s, tx, ty, nose_left, rows=900):
    """Synthetic photo edge: the model's own dense profile line placed with a known transform."""
    yc, fy, _, _ = pf.model_profile(vs, pf.rot(pitch, yaw), kp, nbins=400, pts=pf.dense_points(vs, tri, 6))
    g = np.full(rows, np.nan)
    ys = np.round(s * yc + ty).astype(int)
    vals = s * fy + tx
    for y, v in zip(ys, vals):
        g[y] = v if np.isnan(g[y]) else max(g[y], v)
    idx = np.where(np.isfinite(g))[0]
    g[idx.min(): idx.max() + 1] = np.interp(np.arange(idx.min(), idx.max() + 1), idx, g[idx])
    g[idx.max() + 1: idx.max() + 200] = g[idx.max()] - np.arange(1, 200) * 0.3  # neck below the chin
    return -g if nose_left else g


def test_align_recovers_known_placement(model):
    vs, kp, tri = model
    s_true = 200 / np.ptp(vs[kp[[pf.GLABELLA, pf.CHIN]], 1])
    g = _render_edge(vs, kp, tri, pitch=5, yaw=-8, s=s_true, tx=300.0, ty=350.0, nose_left=False)
    al = pf.align(vs, g, s0=s_true * 1.1, kp=kp, tri=tri)  # scale prior off by 10 %
    assert al is not None
    assert al["all"] < 0.3  # % of face height: the metric's own noise floor
    assert abs(al["s"] / s_true - 1) < 0.05
    assert abs(al["pitch"] - 5) <= 5 and abs(al["yaw_off"] + 8) <= 8


def test_image_profile_direction():
    probs = np.zeros((20, 30, 6), np.float32)
    probs[..., 0] = 1.0  # background everywhere
    probs[3:15, 5:20, 0] = 0.0  # person block (bigger than the 5x5 opening)
    right = pf.image_profile(probs, nose_left=False)
    left = pf.image_profile(probs, nose_left=True)
    assert right[8] == 19 and left[8] == -5 and np.isnan(right[0])


def test_profile_loss_pulls_nose_towards_photo(model):
    torch = pytest.importorskip("torch")
    vs, kp, tri = model
    s = 200 / np.ptp(vs[kp[[pf.GLABELLA, pf.CHIN]], 1])
    # photo of a face whose nose sticks out 2 units further than the model's
    target = vs.copy()
    tip = kp[1]
    near = np.linalg.norm(vs - vs[tip], axis=1) < 1.5
    target[near, 2] -= 2.0 * (1 - np.linalg.norm(vs[near] - vs[tip], axis=1) / 1.5)
    g = _render_edge(target, kp, tri, pitch=0, yaw=0, s=s, tx=300.0, ty=350.0, nose_left=False)
    al = pf.align(vs, g, s0=s, kp=kp, tri=tri)
    loss = pf.ProfileLoss(g, al, kp)
    x = torch.tensor(vs[None], dtype=torch.float32, requires_grad=True)
    val = loss(x, 0)
    val.backward()
    # moving the tip forward (towards -z) must reduce the loss
    assert x.grad[0, near, 2].sum() > 0
    assert float(val) > 0


# --- EXPERIMENTAL head/hair silhouette fit -------------------------------------------
hf = pytest.importorskip("ai.head_fit")


def test_head_fit_flag_default_off_and_validated(monkeypatch):
    monkeypatch.delenv("RHINO_HEAD_FIT", raising=False)
    assert hf.head_fit_mode() == "off"
    monkeypatch.setenv("RHINO_HEAD_FIT", "bogus")
    with pytest.raises(ValueError):
        hf.head_fit_mode()


def test_free_weight_keeps_face_and_ears_fixed():
    d = np.load(adapter_mod.FACEVERSE_NPY, allow_pickle=True).item()
    w = hf.free_weight(d)
    n = hf.N_HEAD
    face = d["face_mask_bigger"][:n] > 0
    ears = (d["parsing"]["left_ear"][:n] > 0) | (d["parsing"]["right_ear"][:n] > 0)
    nose = d["parsing"]["nose"][:n] > 0
    assert w.shape == (n,) and w.min() >= 0 and w.max() <= 1
    assert (w[face] == 0).all() and (w[ears] == 0).all() and (w[nose] == 0).all()
    free = ~face & ~ears
    assert (w[free] == 1).mean() > 0.4  # the scalp away from face and ears moves freely


def test_head_mask_keeps_largest_blob():
    probs = np.zeros((60, 60, 6), np.float32)
    probs[..., 0] = 1
    probs[10:40, 10:40, 0], probs[10:40, 10:40, 1] = 0, 1  # head (hair)
    probs[50:56, 50:56, 0], probs[50:56, 50:56, 3] = 0, 1  # small stray skin blob
    m = hf.head_mask(probs)
    assert m[25, 25] and not m[52, 52]


def test_raster_mask_is_a_union_not_even_odd():
    P = np.array([[10, 10], [50, 10], [10, 50], [50, 50]], float)
    tri = np.array([[0, 1, 2], [0, 1, 2], [1, 3, 2]])  # duplicated triangle must not cancel
    m = hf.raster_mask(P, tri, (64, 64))
    assert m[20, 20] and m[40, 40] and not m[5, 5]


def test_align_enforces_yaw_limit_in_refinement(model):
    vs, kp, tri = model
    s = 200 / np.ptp(vs[kp[[pf.GLABELLA, pf.CHIN]], 1])
    g = _render_edge(vs, kp, tri, 0, 24, s, 300, 350, False)
    al = pf.align(vs, g, s, kp, tri, yaw_limit=8)
    assert al is not None and abs(al['yaw_off']) <= 8
    fixed = pf.align(vs, g, s, kp, tri, yaw_limit=0)
    assert fixed is not None and fixed['yaw_off'] == 0
    with pytest.raises(ValueError, match='yaw_limit'):
        pf.align(vs, g, s, kp, tri, yaw_limit=-1)


def test_score_excludes_nose_from_translation_and_placement():
    y = np.arange(100, dtype=float)
    f = np.zeros(100)
    edge = np.zeros(200)
    edge[25:75] = 100  # large nose mismatch must not shift the head registration
    outside = (y < 25) | (y >= 75)
    mse, tx, residual = pf._score(y, f, edge, 1, np.array([0.0]), outside)
    assert mse[0] == 0 and tx[0] == 0
    assert np.all(residual[0, ~outside] == 100)
