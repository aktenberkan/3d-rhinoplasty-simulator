"""Synthetic cached observations never imply anatomical review."""

import hashlib
from unittest.mock import patch

import pytest

from ai.flame2023.detection import TASK_SHA256
from ai.flame2023.observation_cache import bind_cached_observation, validate_cached_observation


def fixture_cache():
    payload = b"synthetic image bytes, not a photo"
    row = dict(subject_id="synthetic", view="front", image_sha256=hashlib.sha256(payload).hexdigest())
    with patch("importlib.metadata.version", return_value="synthetic-test-version"):
        observation = bind_cached_observation(
            dict(valid=False, face_count=0, problems=["no_face"]),
            row,
            "archive-fixture",
            payload,
            (100, 200, 3),
        )
    return observation, row, payload


def test_binding_preserves_detection_and_records_exact_source():
    observation, row, _ = fixture_cache()
    result = validate_cached_observation(observation, row, "archive-fixture", (100, 200, 3))
    assert not result["valid"] and result["cache_binding"]["review_status"] == "unreviewed_detector"
    assert result["cache_binding"]["task_sha256"] == TASK_SHA256


@pytest.mark.parametrize(
    "field,value",
    [
        ("subject_id", "other"),
        ("view", "left_45"),
        ("image_sha256", "other"),
        ("archive_sha256", "other"),
        ("task_sha256", "other"),
        ("schema", "old"),
        ("coordinate_space", "normalized"),
        ("detector_version", ""),
        ("review_status", "approved"),
    ],
)
def test_wrong_source_or_detector_cache_is_rejected(field, value):
    observation, row, _ = fixture_cache()
    observation["cache_binding"][field] = value
    with pytest.raises(ValueError, match="binding_mismatch"):
        validate_cached_observation(observation, row, "archive-fixture")


def test_missing_legacy_binding_and_wrong_image_dimensions_rejected():
    observation, row, _ = fixture_cache()
    with pytest.raises(ValueError, match="binding_mismatch"):
        validate_cached_observation(dict(valid=True), row, "archive-fixture")
    with pytest.raises(ValueError, match="dimensions_mismatch"):
        validate_cached_observation(observation, row, "archive-fixture", (200, 100, 3))
    observation["cache_binding"]["width"] = True
    with pytest.raises(ValueError, match="dimensions_invalid"):
        validate_cached_observation(observation, row, "archive-fixture")


def test_binding_rejects_payload_substitution_without_mutating_source():
    observation, row, payload = fixture_cache()
    with pytest.raises(ValueError, match="source_image_hash_mismatch"):
        bind_cached_observation(observation, row, "archive-fixture", b"other image", (100, 200, 3))
    assert observation["cache_binding"]["view"] == "front"
    with patch("importlib.metadata.version", return_value="synthetic-test-version"):
        bound = bind_cached_observation(observation, row, "archive-fixture", payload, (100, 200, 3))
    bound["problems"].append("changed_output")
    bound["cache_binding"]["view"] = "other"
    assert observation["problems"] == ["no_face"]
    assert observation["cache_binding"]["view"] == "front"
