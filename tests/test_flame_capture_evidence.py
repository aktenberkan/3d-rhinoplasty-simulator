import numpy as np
import pytest
from PIL import Image

from ai.flame2023.capture_evidence import ROLES, capture_evidence
from ai.flame2023.preview_adapter import Flame2023LocalPreviewAdapter, prepare_image
from services.api.adapter import InvalidViewError


def test_absent_profiles_are_not_skipped():
    result = capture_evidence(set(ROLES[:3]), {r: {"accepted": True} for r in ROLES[:3]}, {})
    assert result["not_provided_views"] == list(ROLES[3:])
    assert result["quality_tier"] == "quick_preview"
    assert result["view_states"]["right_profile"]["state"] == "not_provided"


@pytest.mark.parametrize(
    "yaw,supported", [(65, False), (70, True), (80, True), (81, False), (float("nan"), False)]
)
def test_profile_quality_requires_accepted_measured_angle(yaw, supported):
    validations = {r: {"accepted": True} for r in ROLES[:3]}
    validations["right_profile"] = {"accepted": True, "yaw_deg": yaw}
    result = capture_evidence(set(ROLES[:4]), validations, {})
    assert (result["quality_tier"] == "nose_profile_supported") == supported
    validations["right_profile"]["accepted"] = False
    result = capture_evidence(set(ROLES[:4]), validations, {"right_profile": {"issues": ["blurred_face"]}})
    assert result["quality_tier"] == "quick_preview"
    assert result["view_states"]["right_profile"]["state"] == "provided_but_skipped"
    assert result["view_states"]["right_profile"]["issues"] == ["blurred_face"]


def test_orientation_and_rounded_resize_roundtrip(tmp_path):
    path = tmp_path / "oriented.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (117, 61), "red").save(path, exif=exif)
    result = prepare_image(path, max_side=80)
    assert result["encoded_size"] == [117, 61]
    assert result["original_size"] == [61, 117]
    assert result["working_size"] == [42, 80]
    transform = result["coordinate_transform"]
    assert transform["exif_transpose_count"] == 1
    points = np.array([[0, 0, 1], [30.5, 58.5, 1], [61, 117, 1]])
    mapped = points @ np.array(transform["matrix"]).T
    np.testing.assert_allclose(mapped @ np.array(transform["inverse"]).T, points)


def test_video_rejected_before_loading_models():
    with pytest.raises(InvalidViewError, match="unsupported"):
        Flame2023LocalPreviewAdapter().reconstruct_subject(None, None, None, video_path="unused.mp4")


def test_preview_uniform_weighting_is_explicit_and_rejects_unknown_policy():
    adapter = Flame2023LocalPreviewAdapter(landmark_weighting_policy="uniform")
    assert adapter.landmark_weighting_policy == "uniform"
    with pytest.raises(ValueError, match="unsupported_preview_landmark_weighting_policy"):
        Flame2023LocalPreviewAdapter(landmark_weighting_policy="silent_unknown")


def test_view_local_profile_scale_never_borrows_another_view():
    from ai.flame2023.preview_evaluation import view_local_normalizer

    points = np.zeros((478, 2))
    points[33] = [0.2, 0.3]
    points[263] = [0.25, 0.3]
    # A foreshortened eye distance must not amplify profile scores, and no
    # other view's (potentially held-out) observations are available to this API.
    value, source = view_local_normalizer(points, -72.0, 0.4)
    assert value == 0.4
    assert source == "per_view_face_crop_width_profile"
    value, source = view_local_normalizer(points, 0.0, 0.4)
    assert value == pytest.approx(0.05)
    assert source == "per_view_iod"
    points[263] = points[33]
    assert view_local_normalizer(points, 0.0, 0.4) == (0.4, "per_view_face_crop_width_iod_fallback")
    with pytest.raises(ValueError, match="finite_view_local_observations"):
        view_local_normalizer(points, float("nan"), 0.4)


def test_evaluator_refuses_existing_baseline_directory(tmp_path):
    from scripts.evaluate_flame_personal import evaluate

    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "report.json").write_text("preserve me")
    with pytest.raises(FileExistsError):
        evaluate({}, baseline)
    assert (baseline / "report.json").read_text() == "preserve me"


def test_midpoint_weights_preserve_hidden_observations_and_core_anchors():
    import torch

    from ai.flame2023.preview_adapter import preview_landmark_weights

    visible = torch.tensor([[1.0, 0.0, 1.0, 0.5]])
    names = ["cheek_prom_left", "jaw_mid_right", "pronasale", "nasion"]
    robust = preview_landmark_weights(visible, names, "phase2_experiment_e_robust_51pt")
    midpoint = preview_landmark_weights(visible, names, "midpoint_robust_uniform")
    assert torch.all(midpoint >= robust)
    assert torch.all(midpoint <= visible)
    assert midpoint[0, 1] == 0
    assert torch.equal(midpoint[:, 2:], visible[:, 2:])


@pytest.mark.parametrize(
    "role,yaw,supported",
    [("left_profile", -75.0, True), ("left_profile", 75.0, False), ("right_profile", -75.0, False)],
)
def test_profile_quality_requires_correct_side(role, yaw, supported):
    validations = {r: {"accepted": True} for r in ROLES[:3]}
    validations[role] = {"accepted": True, "yaw_deg": yaw}
    result = capture_evidence(set(ROLES[:3]) | {role}, validations, {})
    assert (result["quality_tier"] == "nose_profile_supported") == supported
