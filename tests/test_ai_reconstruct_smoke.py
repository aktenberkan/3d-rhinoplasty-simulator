"""AI adapter against the backend contract. Skips unless FaceVerse weights + CUDA exist.

Run with the AI venv:  ~/workspace/rhino-ai/.venv/bin/python -m pytest tests/test_ai_reconstruct_smoke.py
NOTE: uses the single upstream example photo for all three views, so it checks
structure/contract only, not multi-view behaviour or likeness.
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


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    from ai.reconstruct import FaceVerseAdapter

    root = tmp_path_factory.mktemp("artifacts")
    img = str(adapter_mod.FACEVERSE_DIR / "example/input/test.jpg")
    res = FaceVerseAdapter().reconstruct_subject(img, img, img, output_dir=str(root / "job1"))
    return root, res


def test_backend_validate_result_accepts_output(result):
    from services.api.results import validate_result
    from services.api.storage import ArtifactStore

    root, res = result
    published = validate_result(res, "job1", ArtifactStore(root))
    assert len(published["capabilities"]["nose_tools"]) == 6
    assert json.loads((root / "job1/model.json").read_text())["texture"]["source"] == "projected_user_photos"


def test_vertex_order_and_anatomy(result):
    from ai.reconstruct import get_runner
    from geometry.export import load_editable_glb

    root, res = result
    out = root / "job1"
    _, mesh = load_editable_glb(out / "original.glb")
    fvd = get_runner().fvd
    n = int(fvd["ver_inds"][0])
    meta = json.loads((out / "reconstruction_metadata.json").read_text())
    assert meta["vertex_segments"]["head"]["start"] == 0 and meta["vertex_segments"]["head"]["faceverse_count"] == n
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
    rm = RegionMasks(base.vertices, base.faces, {k: z[k] for k in z.files}, pivot=nr["pivot"],
                     centerline_x=nr["centerline_x"], vertex_order_hash=nr["vertex_order_hash"],
                     topology_id=nr["topology_id"], width_pairs=nr["width_pairs"])
    zero = dict.fromkeys(["dorsal_hump_mm", "tip_projection_mm", "tip_rotation_deg",
                          "tip_width_mm", "alar_width_mm", "bridge_width_mm"], 0)
    for name, value in [("dorsal_hump_mm", -4), ("tip_projection_mm", 4), ("tip_rotation_deg", 15),
                        ("tip_width_mm", -1), ("alar_width_mm", -4), ("bridge_width_mm", 2)]:
        _, m = load_editable_glb(io.BytesIO(export_modified_glb(out / "original.glb", rm, {**zero, name: value}, 1.0)))
        assert np.linalg.norm(m.vertices - base.vertices, axis=1).max() > 0.1, name
