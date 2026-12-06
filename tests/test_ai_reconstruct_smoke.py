"""AI adapter against the backend contract. Skips unless FaceVerse weights + CUDA exist.

Run with the AI venv:  ~/workspace/rhino-ai/.venv/bin/python -m pytest tests/test_ai_reconstruct_smoke.py
NOTE: uses the single upstream example photo for all three views, so it checks
structure/contract only, not multi-view behaviour or likeness. Yaw ranges are
widened for that reason (the default policy would correctly reject it as 45-degree views).
"""

import io
import json

import numpy as np
import pytest

adapter_mod = pytest.importorskip("ai.faceverse_adapter")
if not (adapter_mod.FACEVERSE_NPY.exists() and adapter_mod.FACEVERSE_PTH.exists()):
    pytest.skip("FaceVerse weights not present", allow_module_level=True)
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)


IMG = str(adapter_mod.FACEVERSE_DIR / "example/input/test.jpg")


def _wide_policy():
    from ai.view_validation import DEFAULT_YAW_RANGES_DEG, ViewPolicy

    return ViewPolicy(yaw_ranges_deg={k: (-180.0, 180.0) for k in DEFAULT_YAW_RANGES_DEG})


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    from ai.reconstruct import FaceVerseAdapter

    root = tmp_path_factory.mktemp("artifacts")
    res = FaceVerseAdapter(policy=_wide_policy()).reconstruct_subject(
        IMG, IMG, IMG, output_dir=str(root / "job1")
    )
    return root, res


def test_coeff_layout_matches_upstream_split_coeffs():
    from ai.reconstruct import get_runner
    from ai.view_validation import coeff_layout

    fvr = get_runner().fvr
    L = coeff_layout(fvr.fvd)
    c = torch.arange(L["total"], dtype=torch.float32)[None]
    parts = fvr.split_coeffs(c)
    for name, got in zip(("id", "exp", "tex", "gamma", "angles", "trans", "eyes"), parts):
        assert got[0].tolist() == c[0, L[name]].tolist(), name


def test_front_photo_in_45_slot_is_rejected(tmp_path):
    from ai.reconstruct import FaceVerseAdapter
    from ai.view_validation import ViewValidationError

    with pytest.raises(ViewValidationError) as e:
        FaceVerseAdapter().reconstruct_subject(IMG, IMG, IMG, output_dir=str(tmp_path / "bad"))
    assert set(e.value.problems) == {"right_45", "left_45"}
    assert "looks like front" in str(e.value)


def test_experimental_fusion_flag_passes_validator(tmp_path, monkeypatch):
    from ai.reconstruct import FaceVerseAdapter
    from services.api.results import validate_result
    from services.api.storage import ArtifactStore

    monkeypatch.setenv("RHINO_MULTIVIEW_FUSION", "id_weighted")
    res = FaceVerseAdapter(policy=_wide_policy()).reconstruct_subject(
        IMG, IMG, IMG, output_dir=str(tmp_path / "f1")
    )
    validate_result(res, "f1", ArtifactStore(tmp_path))
    meta = json.loads((tmp_path / "f1/reconstruction_metadata.json").read_text())
    assert meta["multiview_fusion"] == "experimental_id_weighted"
    assert meta["geometry_source"] != "front_view_fit"


def test_experimental_geometry_fit_flag_passes_validator(tmp_path, monkeypatch):
    from ai.reconstruct import FaceVerseAdapter
    from services.api.results import validate_result
    from services.api.storage import ArtifactStore

    monkeypatch.delenv("RHINO_MULTIVIEW_FUSION", raising=False)
    monkeypatch.setenv("RHINO_GEOMETRY_FIT", "multiview")
    res = FaceVerseAdapter(policy=_wide_policy()).reconstruct_subject(
        IMG, IMG, IMG, output_dir=str(tmp_path / "g1")
    )
    validate_result(res, "g1", ArtifactStore(tmp_path))
    meta = json.loads((tmp_path / "g1/reconstruction_metadata.json").read_text())
    assert meta["geometry_source"] == "front_view_fit"  # no profile photos: shape stays the front fit
    assert meta["geometry_fit"]["mode"] == "multiview"
    assert meta["geometry_views"] == ["front"]
    assert meta["multiview_fusion"] == "off"


def test_geometry_fit_and_fusion_flags_are_exclusive(tmp_path, monkeypatch):
    from ai.reconstruct import FaceVerseAdapter

    monkeypatch.setenv("RHINO_GEOMETRY_FIT", "multiview")
    monkeypatch.setenv("RHINO_MULTIVIEW_FUSION", "id_weighted")
    with pytest.raises(ValueError, match="cannot both be on"):
        FaceVerseAdapter(policy=_wide_policy()).reconstruct_subject(IMG, IMG, IMG, output_dir=str(tmp_path / "x"))


def test_backend_validate_result_accepts_output(result):
    from services.api.results import validate_result
    from services.api.storage import ArtifactStore

    root, res = result
    published = validate_result(res, "job1", ArtifactStore(root))
    assert len(published["capabilities"]["nose_tools"]) == 6
    assert json.loads((root / "job1/model.json").read_text())["texture"]["source"] == "projected_user_photos"
    meta = json.loads((root / "job1/reconstruction_metadata.json").read_text())
    assert meta["geometry_source"] == "front_view_fit" and meta["multiview_fusion"] == "off"
    assert meta["geometry_views"] == ["front"] and meta["texture_views"] == ["front", "right_45", "left_45"]
    st = meta["texture_stats"]
    assert 0 < st["photo_fraction_head"] < 1 and set(st["rejected_by_face_mask"]) == {
        "front",
        "right_45",
        "left_45",
    }


def test_vertex_order_and_anatomy(result):
    from ai.reconstruct import get_runner
    from geometry.export import load_editable_glb

    root, res = result
    out = root / "job1"
    _, mesh = load_editable_glb(out / "original.glb")
    fvd = get_runner().fvd
    n = int(fvd["ver_inds"][0])
    meta = json.loads((out / "reconstruction_metadata.json").read_text())
    assert (
        meta["vertex_segments"]["head"]["start"] == 0
        and meta["vertex_segments"]["head"]["faceverse_count"] == n
    )
    lm = json.loads((out / "landmarks.json").read_text())["landmarks"]
    tip, nasion = np.array(lm["pronasale"]["xyz"]), np.array(lm["nasion"]["xyz"])
    assert tip[2] > nasion[2] and tip[1] < nasion[1]  # Z forward, Y up
    assert lm["alare_left"]["xyz"][0] > lm["alare_right"]["xyz"][0]  # +X = subject's left
    masks = np.load(out / "nose_regions.npz")
    eyes = slice(meta["vertex_segments"]["left_eye"]["start"], len(mesh.vertices))
    for k in masks.files:
        assert masks[k][eyes].max() == 0.0  # eyeballs never deform


def test_each_tool_deforms_without_flips(result):
    """Exercise all six tools through the backend's own export path (scale 1.0 local only)."""
    from geometry.export import export_modified_glb, load_editable_glb
    from geometry.nose_regions import RegionMasks

    root, _ = result
    out = root / "job1"
    nr = json.loads((out / "nose_regions.json").read_text())
    _, base = load_editable_glb(out / "original.glb")
    z = np.load(out / "nose_regions.npz")
    rm = RegionMasks(
        base.vertices,
        base.faces,
        {k: z[k] for k in z.files},
        pivot=nr["pivot"],
        centerline_x=nr["centerline_x"],
        vertex_order_hash=nr["vertex_order_hash"],
        topology_id=nr["topology_id"],
        width_pairs=nr["width_pairs"],
    )
    zero = dict.fromkeys(
        [
            "dorsal_hump_mm",
            "tip_projection_mm",
            "tip_rotation_deg",
            "tip_width_mm",
            "alar_width_mm",
            "bridge_width_mm",
        ],
        0,
    )
    for name, value in [
        ("dorsal_hump_mm", -4),
        ("tip_projection_mm", 4),
        ("tip_rotation_deg", 15),
        ("tip_width_mm", -1),
        ("alar_width_mm", -4),
        ("bridge_width_mm", 2),
    ]:
        _, m = load_editable_glb(
            io.BytesIO(export_modified_glb(out / "original.glb", rm, {**zero, name: value}, 1.0))
        )
        assert np.linalg.norm(m.vertices - base.vertices, axis=1).max() > 0.1, name


def test_experimental_segmentation_flag_passes_validator_and_keeps_mesh(tmp_path, monkeypatch, result):
    from ai.reconstruct import FaceVerseAdapter
    from ai.segmentation import SEGMENTER_MODEL
    from services.api.results import validate_result
    from services.api.storage import ArtifactStore

    if not SEGMENTER_MODEL.is_file():
        pytest.skip("selfie multiclass model not present locally")
    monkeypatch.setenv("RHINO_TEXTURE_SEGMENTATION", "selfie_multiclass")
    res = FaceVerseAdapter(policy=_wide_policy()).reconstruct_subject(
        IMG, IMG, IMG, output_dir=str(tmp_path / "s1")
    )
    validate_result(res, "s1", ArtifactStore(tmp_path))
    meta = json.loads((tmp_path / "s1/reconstruction_metadata.json").read_text())
    assert meta["texture_stats"]["segmentation"]["mode"] == "selfie_multiclass"
    assert meta["geometry_source"] == "front_view_fit"
    base = json.loads((result[0] / "job1/nose_regions.json").read_text())
    seg = json.loads((tmp_path / "s1/nose_regions.json").read_text())
    assert seg["vertex_order_hash"] == base["vertex_order_hash"] and seg["width_pairs"] == base["width_pairs"]


def test_segmentation_flag_without_model_fails_loudly(tmp_path, monkeypatch):
    import ai.reconstruct as rec
    from services.api.adapter import AdapterUnavailable

    monkeypatch.setenv("RHINO_TEXTURE_SEGMENTATION", "selfie_multiclass")
    monkeypatch.setattr(rec, "_segmenter", None)
    monkeypatch.setattr("ai.segmentation.SEGMENTER_MODEL", tmp_path / "missing.tflite")
    with pytest.raises(AdapterUnavailable):
        rec.FaceVerseAdapter(policy=_wide_policy()).reconstruct_subject(
            IMG, IMG, IMG, output_dir=str(tmp_path / "x")
        )


def test_experimental_head_fit_keeps_face_and_contract(tmp_path, monkeypatch):
    from ai.head_fit import N_HEAD, free_weight
    from ai.reconstruct import FaceVerseAdapter, get_runner
    from geometry.export import load_editable_glb
    from services.api.results import validate_result
    from services.api.storage import ArtifactStore

    monkeypatch.delenv("RHINO_MULTIVIEW_FUSION", raising=False)
    monkeypatch.setenv("RHINO_GEOMETRY_FIT", "multiview")
    monkeypatch.delenv("RHINO_HEAD_FIT", raising=False)
    FaceVerseAdapter(policy=_wide_policy()).reconstruct_subject(IMG, IMG, IMG, output_dir=str(tmp_path / "a"))
    monkeypatch.setenv("RHINO_HEAD_FIT", "silhouette")
    res = FaceVerseAdapter(policy=_wide_policy()).reconstruct_subject(IMG, IMG, IMG, output_dir=str(tmp_path / "b"))
    validate_result(res, "b", ArtifactStore(tmp_path))
    meta = json.loads((tmp_path / "b/reconstruction_metadata.json").read_text())
    assert meta["head_fit"]["mode"] == "silhouette"
    _, a = load_editable_glb(tmp_path / "a/original.glb")
    _, b = load_editable_glb(tmp_path / "b/original.glb")
    va, vb = np.asarray(a.vertices), np.asarray(b.vertices)
    assert va.shape == vb.shape and np.array_equal(np.asarray(a.faces), np.asarray(b.faces))
    fixed = free_weight(get_runner().fvd) == 0
    assert np.abs(va[:N_HEAD][fixed] - vb[:N_HEAD][fixed]).max() < 1e-4  # face, nose, ears untouched
    npz_a, npz_b = np.load(tmp_path / "a/nose_regions.npz"), np.load(tmp_path / "b/nose_regions.npz")
    assert all(np.array_equal(npz_a[k], npz_b[k]) for k in npz_a.files)


def test_head_fit_requires_geometry_fit(tmp_path, monkeypatch):
    from ai.reconstruct import FaceVerseAdapter

    monkeypatch.delenv("RHINO_GEOMETRY_FIT", raising=False)
    monkeypatch.setenv("RHINO_HEAD_FIT", "silhouette")
    with pytest.raises(ValueError, match="needs RHINO_GEOMETRY_FIT"):
        FaceVerseAdapter(policy=_wide_policy()).reconstruct_subject(IMG, IMG, IMG, output_dir=str(tmp_path / "x"))
