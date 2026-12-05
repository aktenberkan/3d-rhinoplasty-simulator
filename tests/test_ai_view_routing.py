"""Exercise actual view selection with synthetic fits and no GPU or model files."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ai import reconstruct
from ai.faceverse_adapter import FaceCountError
from ai.view_validation import ViewValidationError
from services.api.adapter import InvalidViewError


@pytest.fixture
def fake_views(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    )
    monkeypatch.setattr(reconstruct, "load_rgb", lambda path: np.zeros((2, 2, 3), dtype=np.uint8))
    monkeypatch.setattr(reconstruct, "face_sharpness", lambda *args: 100)
    monkeypatch.setattr(reconstruct, "fusion_mode", lambda: "off")

    class FakeRunner:
        fvd = {
            "idBase": np.zeros((3, 1)),
            "exBase": np.zeros((3, 1)),
            "texBase": np.zeros((3, 1)),
            "tri_inds": [1],
            "uv": [],
            "tri_uv": [[0, 1, 2]],
            "tri": [[0, 1, 2]],
        }
        failures = {}
        yaw = {"front": 0, "right_45": -45, "left_45": 45, "right_profile": -90}

        def fit(self, image, name):
            if name in self.failures:
                raise self.failures[name]
            coeffs = np.zeros(40)
            coeffs[31] = np.deg2rad(self.yaw[name])
            return SimpleNamespace(
                name=name,
                coeffs=coeffs,
                lms2d=np.array([[0, 0], [200, 0]]),
                model_colors=None,
                vs_canonical=None,
                timings_ms={"landmarks_ms": 0, "inference_ms": 0},
            )

    runner = FakeRunner()
    monkeypatch.setattr(reconstruct, "get_runner", lambda: runner)
    return runner


def test_required_view_rejected_with_structured_internal_problems(fake_views, tmp_path):
    fake_views.yaw["right_45"] = 45
    with pytest.raises(ViewValidationError) as exc:
        reconstruct.FaceVerseAdapter().reconstruct_subject("front", "right", "left", output_dir=str(tmp_path))
    assert isinstance(exc.value, InvalidViewError)
    assert set(exc.value.problems) == {"right_45"}
    assert "looks like left_45" in str(exc.value)


def test_optional_profile_failure_skips_that_view_for_texturing(fake_views, monkeypatch, tmp_path):
    fake_views.failures["right_profile"] = FaceCountError("right_profile: expected exactly 1 face, found 0")
    monkeypatch.setattr(reconstruct, "uv_texel_map", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(reconstruct, "photo_region", lambda *args: None)
    monkeypatch.setattr(reconstruct, "segmentation_mode", lambda: "off")

    class ReachedTexture(Exception):
        pass

    def check_texture(fits, *args, **kwargs):
        assert [fit.name for fit in fits] == ["front", "right_45", "left_45"]
        raise ReachedTexture

    monkeypatch.setattr(reconstruct, "bake_texture", check_texture)
    with pytest.raises(ReachedTexture):
        reconstruct.FaceVerseAdapter().reconstruct_subject(
            "front", "right", "left", right_profile_path="profile", output_dir=str(tmp_path)
        )


def test_value_error_in_fit_is_not_misclassified_as_view_rejection(fake_views, tmp_path):
    failure = ValueError("inference shape mismatch")
    fake_views.failures["front"] = failure
    with pytest.raises(ValueError) as exc:
        reconstruct.FaceVerseAdapter().reconstruct_subject("front", "right", "left", output_dir=str(tmp_path))
    assert exc.value is failure
