"""EXPERIMENTAL Selfie Multiclass texture mask: deterministic unit tests (no GPU/FaceVerse weights).

The real-model test runs only when the local .tflite exists (never downloaded at test time).
"""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
tp = pytest.importorskip("ai.texture_projection")
seg = pytest.importorskip("ai.segmentation")


def _probs(h, w, face_region):
    """H,W,6 probabilities: face-skin=0.9 inside ``face_region`` (bool H,W), hair=0.9 elsewhere."""
    p = np.full((h, w, 6), 0.02, np.float32)
    p[..., seg.LABELS.index("hair")] = np.where(face_region, 0.02, 0.9)
    p[..., seg.FACE_SKIN] = np.where(face_region, 0.9, 0.02)
    return p / p.sum(-1, keepdims=True)


def test_labels_match_model_card_order():
    assert seg.LABELS == ("background", "hair", "body-skin", "face-skin", "clothes", "others")
    assert seg.FACE_SKIN == 3


def test_skin_weight_soft_ramp_and_bounds():
    p = np.zeros((1, 5, 6), np.float32)
    p[0, :, seg.FACE_SKIN] = [0.0, 0.3, 0.5, 0.7, 1.0]
    w = seg.skin_weight(p)
    assert w.dtype == np.float32 and w.shape == (1, 5)
    assert w[0, 0] == 0 and w[0, 1] == 0 and w[0, 3] == 1 and w[0, 4] == 1
    assert w[0, 2] == pytest.approx(0.5)
    assert np.all(np.diff(w[0]) >= 0)


def test_skin_weight_rejects_wrong_shape():
    with pytest.raises(ValueError):
        seg.skin_weight(np.zeros((4, 4, 5), np.float32))


def test_missing_model_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        seg.SelfieMulticlassSegmenter(tmp_path / "nope.tflite")


def test_mode_flag_default_off_and_validated(monkeypatch):
    monkeypatch.delenv("RHINO_TEXTURE_SEGMENTATION", raising=False)
    assert seg.segmentation_mode() == "off"
    monkeypatch.setenv("RHINO_TEXTURE_SEGMENTATION", "bogus")
    with pytest.raises(ValueError):
        seg.segmentation_mode()


class _Fit:
    def __init__(self):
        self.image_rgb = np.full((100, 100, 3), 128, np.uint8)
        self.vs_proj = np.array([[10, 10, 5], [90, 10, 5], [10, 90, 5], [90, 90, 5]], np.float32)
        self.normals_cam = np.tile([0, 0, -1.0], (4, 1))


def test_segmentation_combines_with_hull_and_counts(monkeypatch):
    fit = _Fit()
    tri = np.array([[0, 1, 2], [1, 3, 2]])
    monkeypatch.setattr(tp, "zbuffer_depth", lambda f, t: np.full((100, 100), 5.0, np.float32))
    t = np.array([0, 0, 0])
    w = np.array([[1, 0, 0], [0.4, 0.3, 0.3], [0.2, 0.2, 0.6]], np.float32)  # px (10,10), (34,34), (26,58)
    hull = np.zeros((100, 100), np.float32)
    hull[20:70, 20:70] = 1.0
    face = np.zeros((100, 100), bool)
    face[25:45, 25:45] = True  # (34,34) face skin; (26,58) inside hull but hair (temple case)
    probs = _probs(100, 100, face)
    st = {}
    _, wt, rej = tp.view_samples(
        fit, tri, t, w, photo_mask=hull, seg_mask=seg.skin_weight(probs), seg_probs=probs, stats=st
    )
    assert rej.tolist() == [True, False, False]  # hull rejects the first
    assert st["rejected_seg"].tolist() == [False, False, True]  # segmentation rejects hair in the hull
    assert wt[1] > 0 and wt[0] == 0 and wt[2] == 0
    assert st["class_of_sample"].tolist() == [1, 3, 1]


def test_probability_map_indexing_is_row_col():
    # an asymmetric map: face skin only in the top-right corner (row small, col large)
    face = np.zeros((40, 60), bool)
    face[:10, 50:] = True
    w = seg.skin_weight(_probs(40, 60, face))
    assert w[5, 55] == 1.0 and w[35, 5] == 0.0 and w[5, 5] == 0.0


MODEL = seg.SEGMENTER_MODEL


@pytest.mark.skipif(not MODEL.is_file(), reason="selfie multiclass model not present locally")
def test_real_model_labels_and_full_resolution_output():
    s = seg.SelfieMulticlassSegmenter(MODEL)
    img = np.zeros((301, 207, 3), np.uint8)  # odd, portrait size: output must match it exactly
    p = s.probabilities(img)
    assert p.shape == (301, 207, 6) and p.dtype == np.float32
    assert np.allclose(p.sum(-1), 1.0, atol=1e-3)
    with pytest.raises(ValueError):
        s.probabilities(np.zeros((10, 10), np.uint8))
