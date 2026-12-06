"""FLAME pipeline: topology assets (CPU) and, opt-in, the full adapter against the backend validator.

Run with the AI venv:  ~/workspace/rhino-ai/.venv/bin/python -m pytest tests/test_ai_flame.py
The end-to-end test runs Pixel3DMM (~2 min, GPU) only with RHINO_RUN_FLAME_SMOKE=1. It uses one
example photo for all three views, so it checks the contract only, not likeness.
"""

import json
import os

import numpy as np
import pytest

assets = pytest.importorskip("ai.flame_assets")
if not (assets.TEMPLATE_OBJ.exists() and assets.MASKS_PKL.exists()):
    pytest.skip("FLAME/Pixel3DMM assets not present", allow_module_level=True)


@pytest.fixture(scope="module")
def topo():
    return assets.topology()


def test_mirror_is_exact_involution(topo):
    m = topo.mirror
    assert m.shape == (assets.N_VERTS,)
    assert np.array_equal(m[m], np.arange(len(m)))
    v = topo.template
    assert np.allclose(v[m] * [-1, 1, 1], v, atol=1e-9)
    assert 50 < (m == np.arange(len(m))).sum() < 300  # centerline vertices


def test_nose_landmarks_are_anatomically_ordered(topo):
    v, lm = topo.template, topo.landmarks
    assert {k: v[i][0] for k, i in lm.items() if k not in ("alare_left", "alare_right")} == pytest.approx(
        {k: 0.0 for k in ("nasion", "pronasale", "subnasale", "columella")})
    assert v[lm["nasion"], 1] > v[lm["pronasale"], 1] > v[lm["columella"], 1] > v[lm["subnasale"], 1]
    assert v[lm["pronasale"], 2] > v[lm["columella"], 2] > v[lm["subnasale"], 2]
    assert v[lm["pronasale"], 2] > v[lm["nasion"], 2]
    assert v[lm["alare_left"], 0] > 0 > v[lm["alare_right"], 0]
    assert lm["alare_right"] == topo.mirror[lm["alare_left"]]


def test_uv_layout_in_unit_square(topo):
    assert topo.tri_uv.shape == topo.faces.shape
    assert topo.uv.min() >= 0 and topo.uv.max() <= 1


def test_masks_on_template_pass_region_binder(topo):
    from ai.nose_masks import MASK_NAMES, build_masks, nose_gate, snap_centerline
    from geometry.nose_regions import RegionMasks, mesh_identity

    fvd = assets.fvd_like(topo)
    pos = topo.template * assets.FLAME_TO_EXPORT
    gate = nose_gate(fvd, pos)
    pos, cx, _, _ = snap_centerline(fvd, pos, gate)
    w, pairs, _ = build_masks(fvd, pos, len(pos), gate, cx)
    vh, th = mesh_identity(pos, topo.faces)
    m = RegionMasks(pos, topo.faces, w, pivot=pos[topo.landmarks["subnasale"]].tolist(), centerline_x=cx,
                    vertex_order_hash=vh, topology_id=th, width_pairs=pairs)
    assert m.width_symmetry_verified
    for k in MASK_NAMES:
        assert (w[k] > 0).any(), k


def test_nose_projection_calibration_moves_ratio_towards_target(topo):
    from ai.nose_masks import build_masks, nose_gate, snap_centerline
    from ai.nose_projection import calibrate, extremes, projection_ratio, ratio
    from geometry.nose_regions import RegionMasks, mesh_identity

    # synthetic profile: brow bump, nasion dip, tip, subnasale dip, lip bump -> known ratio
    y = np.linspace(-60, 60, 1201)
    f = 6 * np.exp(-((y + 45) / 6) ** 2) + 20 * np.exp(-((y - 10) / 6) ** 2) + 8 * np.exp(-((y - 35) / 5) ** 2)
    n, t, s = extremes(y, f, -25.0, 25.0)
    assert n[0] < t[0] < s[0] and t[1] == pytest.approx(f.max(), abs=1e-6)
    assert 0 < ratio(np.array([n, t, s])) < 1

    fvd = assets.fvd_like(topo)
    pos = topo.template * assets.FLAME_TO_EXPORT
    gate = nose_gate(fvd, pos)
    pos, cx, _, _ = snap_centerline(fvd, pos, gate)
    w, pairs, _ = build_masks(fvd, pos, len(pos), gate, cx)
    vh, th = mesh_identity(pos, topo.faces)
    rm = RegionMasks(pos, topo.faces, w, pivot=pos[topo.landmarks["subnasale"]].tolist(), centerline_x=cx,
                     vertex_order_hash=vh, topology_id=th, width_pairs=pairs)
    p0 = projection_ratio(pos, topo)
    for target in (p0 - 0.04, p0 + 0.03):
        V, info = calibrate(pos, topo, rm, alpha=0.5, target=target)
        assert info["ratio_before"] == pytest.approx(p0, abs=1e-4)
        assert abs(info["ratio_after"] - info["ratio_goal"]) < 0.005
        assert np.sign(info["tip_projection_mm"]) == np.sign(target - p0)
        assert np.allclose(V[:, 0], pos[:, 0], atol=0.5)  # only depth changes, the face stays in place
    V, info = calibrate(pos, topo, rm, alpha=0.0, target=p0 - 0.04)
    assert V is pos and info["tip_projection_mm"] == 0.0


def test_square_crop_maps_back_to_photo():
    from ai.flame_tracking import SQUARE, square_crop

    img = np.zeros((900, 700, 3), np.uint8)
    img[400, 300] = 255
    lms = np.array([[250.0, 350.0], [350.0, 470.0]])
    crop, ox, oy, sc = square_crop(img, lms)
    assert crop.shape == (SQUARE, SQUARE, 3)
    y, x = np.unravel_index(crop[..., 0].argmax(), crop.shape[:2])
    assert abs(ox + (x + 0.5) * sc - 300.5) < 2 * sc and abs(oy + (y + 0.5) * sc - 400.5) < 2 * sc


@pytest.mark.skipif(os.environ.get("RHINO_RUN_FLAME_SMOKE") != "1", reason="set RHINO_RUN_FLAME_SMOKE=1 (GPU, ~2 min)")
def test_flame_adapter_passes_backend_validator(tmp_path):
    from ai.faceverse_adapter import FACEVERSE_DIR
    from ai.flame_reconstruct import FlameAdapter
    from ai.view_validation import DEFAULT_YAW_RANGES_DEG, ViewPolicy
    from services.api.results import validate_result
    from services.api.storage import ArtifactStore

    img = str(FACEVERSE_DIR / "example/input/test.jpg")
    policy = ViewPolicy(yaw_ranges_deg={k: (-180.0, 180.0) for k in DEFAULT_YAW_RANGES_DEG})
    res = FlameAdapter(policy=policy).reconstruct_subject(img, img, img, output_dir=str(tmp_path / "j1"))
    validate_result(res, "j1", ArtifactStore(tmp_path))
    meta = json.loads((tmp_path / "j1/reconstruction_metadata.json").read_text())
    assert meta["geometry_source"] == "flame_multiview_fit"
    assert not (tmp_path / "j1/_pixel3dmm").exists()  # cropped photos are not kept


def test_hair_shell_region_avoids_face_and_neck(topo):
    from ai.hair_shell import shell_region

    r = shell_region(topo)
    v, lm = topo.template, topo.landmarks
    for k in ("nose", "lips", "left_eyeball", "right_eyeball"):
        assert not r[topo.masks[k]].any(), k
    assert r.sum() > 300
    front = v[:, 2] > np.median(v[:, 2])
    assert v[r & front, 1].min() >= v[lm["subnasale"], 1]  # no hair over the lower face
    assert np.array_equal(r, r[topo.mirror])  # symmetric patch


def test_profile_box_from_face_skin_class():
    from ai.landmarks import profile_box

    probs = np.zeros((400, 300, 6), np.float32)
    probs[..., 0] = 1
    probs[100:260, 120:220, 3], probs[100:260, 120:220, 0] = 1, 0  # face skin blob
    probs[10:14, 10:14, 3] = 1  # speck
    box = profile_box(probs)
    assert box.tolist() == [[120, 100], [220, 260]]
    assert profile_box(np.zeros((400, 300, 6), np.float32)) is None


def test_phone_photos_are_capped():
    from ai.flame_reconstruct import MAX_PHOTO_SIDE, _cap_size

    big = np.zeros((4032, 3024, 3), np.uint8)
    small = np.zeros((1350, 1350, 3), np.uint8)
    assert max(_cap_size(big).shape[:2]) == MAX_PHOTO_SIDE
    assert _cap_size(small) is small


def test_front_priority_lets_front_win_where_it_sees_well(monkeypatch):
    from types import SimpleNamespace

    import ai.texture_projection as tp

    # one triangle covering the whole UV square; front red, side blue, both see it well
    uv = np.array([[0, 0], [2, 0], [0, 2]], float)
    tri = np.array([[0, 1, 2]])
    tri_id, bary = tp.uv_texel_map(uv / 2, tri, 64)

    def fit(name, striped):
        img = np.full((64, 64, 3), 128, np.uint8)
        if striped:  # same median as the front, different detail
            img[:, ::2] = 64
            img[:, 1::2] = 192
        return SimpleNamespace(name=name, image_rgb=img, lms2d=None,
                               vs_proj=np.array([[2, 2, 1], [60, 2, 1], [2, 60, 1]], float),
                               normals_cam=np.tile([0, 0, -1.0], (3, 1)))

    fits = [fit("front", False), fit("side", True)]
    ones = [np.ones((64, 64), np.float32)] * 2
    monkeypatch.setattr(tp, "zbuffer_depth", lambda f, t: np.full(f.image_rgb.shape[:2], 1e8))  # no Sim3DR
    kw = dict(fallback_vertex_colors=np.full((3, 3), 0.5), region=np.ones(3, bool), extra_photo_masks=ones,
              feather_px=1.0)
    mixed, _, _ = tp.bake_texture(fits, tri, tri_id, bary, **kw)
    front, _, _ = tp.bake_texture(fits, tri, tri_id, bary, front_priority=1.0, **kw)
    occ = tri_id >= 0
    assert front[occ].std() < 3 < 10 < mixed[occ].std()  # the side photo's detail is pushed out


def test_extend_fill_removes_the_seam_and_keeps_small_islands():
    """Unseen texels next to the photo take the photo colour (no hard line) and fade to the flat
    fill far away; separate small islands (eyeballs) keep the flat fill."""
    from ai.texture_projection import _extend_fill

    occ = np.zeros((256, 256), bool)
    occ[:, :200] = True  # head island
    occ[10:20, 230:240] = True  # small island
    xs = np.nonzero(occ)[1]
    conf = (xs < 60).astype(float)  # photo on the left strip only
    color = np.tile([0.8, 0.4, 0.3], (occ.sum(), 1))
    fill = np.tile([0.5, 0.5, 0.5], (occ.sum(), 1))
    out = _extend_fill(color, conf, fill, occ, falloff_px=30.0)
    near, far, small = (xs >= 60) & (xs < 63), (xs > 190) & (xs < 200), xs >= 230
    assert np.abs(out[near] - [0.8, 0.4, 0.3]).max() < 0.05
    assert np.abs(out[far] - 0.5).max() < 0.05
    assert np.allclose(out[small], 0.5)


def test_texture_gpu_path_matches_numpy(monkeypatch):
    """The CUDA texture path reproduces the NumPy reference (float32 vs float64: +-1 level)."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from types import SimpleNamespace

    import ai.texture_projection as tp

    rng = np.random.default_rng(0)
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float)
    tri = np.array([[0, 1, 2], [1, 3, 2]])
    tri_id, bary = tp.uv_texel_map(uv, tri, 96)
    lms = np.array([[8, 8], [88, 8], [8, 88], [88, 88]], float)

    def fit(name, tilt):
        return SimpleNamespace(name=name, image_rgb=rng.integers(0, 256, (96, 96, 3), dtype=np.uint8), lms2d=lms,
                               vs_proj=np.array([[4, 4, 1], [92, 4, 1 + tilt], [4, 92, 1], [92, 92, 1 + tilt]], float),
                               normals_cam=np.tile([tilt, 0, -1.0], (4, 1)))

    fits = [fit("front", 0.0), fit("right_45", 0.4), fit("left_45", -0.4)]
    probs = [None] + [rng.dirichlet(np.ones(6), (96, 96)).astype(np.float32) for _ in range(2)]
    monkeypatch.setattr(tp, "zbuffer_depth", lambda f, t: np.full(f.image_rgb.shape[:2], 1e8))
    kw = dict(fallback_vertex_colors=rng.random((4, 3)), region=np.array([1, 1, 1, 0], bool), seg_probs=probs,
              feather_px=4.0, front_priority=0.85)
    monkeypatch.setenv("RHINO_TEXTURE_GPU", "0")
    ref = tp.bake_texture(fits, tri, tri_id, bary, **kw)
    monkeypatch.setenv("RHINO_TEXTURE_GPU", "1")
    gpu = tp.bake_texture(fits, tri, tri_id, bary, **kw)
    assert np.abs(ref[0].astype(int) - gpu[0].astype(int)).max() <= 1
    assert (ref[1] == gpu[1]).mean() > 0.999
    assert ref[2] == gpu[2]  # per-view counts, rejections, class counts
