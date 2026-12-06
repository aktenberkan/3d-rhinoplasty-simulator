"""Synthetic manual 2D observations: image binding, review and hidden-point handling."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from ai.flame2023.observations import manual_observation


@pytest.fixture
def manual_case():
    mapping = SimpleNamespace(
        names=["eye_outer_right", "eye_outer_left", "chin", "pronasale", "alare_left", "alare_right"]
    )
    points = {
        name: dict(xy=xy, visible=xy is not None, review_status="unverified")
        for name, xy in zip(mapping.names, [[30, 20], [130, 20], [80, 80], [80, 50], None, None])
    }
    view = dict(
        image_sha256="a" * 64,
        width=200,
        height=100,
        review_status="unverified",
        face_count=None,
        points=points,
    )
    doc = dict(
        subject_id="synthetic_01",
        protocol_version="london-nose-face-2d-v2",
        review_status="unverified",
        reviewer=None,
        views={"right_profile": view},
    )
    row = dict(subject_id="synthetic_01", view="right_profile", image_sha256="a" * 64)
    return doc, row, mapping


def test_hidden_points_are_not_fabricated(manual_case):
    doc, row, mapping = manual_case
    result = manual_observation(doc, row, mapping, (100, 200, 3), allow_unverified=True)
    np.testing.assert_array_equal(result["visible"], [1, 1, 1, 1, 0, 0])
    np.testing.assert_array_equal(result["target"][4:], np.zeros((2, 2)))
    assert result["normalizer"] == pytest.approx(0.5)
    assert result["yaw_deg"] == 90 and "not_calibration" in result["yaw_source"]
    assert result["review_status"] == "unverified"
    doc["views"]["right_profile"]["points"]["eye_outer_left"]["visible"] = False
    result = manual_observation(doc, row, mapping, (100, 200, 3), allow_unverified=True)
    assert result["normalizer"] is None


def test_manual_review_does_not_promote_itself(manual_case):
    doc, row, mapping = manual_case
    with pytest.raises(ValueError, match="manual_review_required"):
        manual_observation(doc, row, mapping, (100, 200, 3))
    doc["review_status"] = "approved"
    doc["reviewer"] = "synthetic_test_reviewer"
    view = doc["views"]["right_profile"]
    view["review_status"] = "approved"
    view["face_count"] = 1
    with pytest.raises(ValueError, match="manual_point_review_required"):
        manual_observation(doc, row, mapping, (100, 200, 3))
    for point in view["points"].values():
        point["review_status"] = "approved"
    assert manual_observation(doc, row, mapping, (100, 200, 3))["review_status"] == "approved"


@pytest.mark.parametrize(
    "field,value,error",
    [("subject_id", "other", "subject_mismatch"), ("protocol_version", "old", "protocol_v2_required")],
)
def test_manual_subject_and_protocol_binding(manual_case, field, value, error):
    doc, row, mapping = manual_case
    doc[field] = value
    with pytest.raises(ValueError, match=error):
        manual_observation(doc, row, mapping, (100, 200, 3), allow_unverified=True)


def test_manual_photo_hash_and_dimensions(manual_case):
    doc, row, mapping = manual_case
    bad = copy.deepcopy(doc)
    bad["views"]["right_profile"]["image_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="image_hash_mismatch"):
        manual_observation(bad, row, mapping, (100, 200, 3), allow_unverified=True)
    with pytest.raises(ValueError, match="dimensions_mismatch"):
        manual_observation(doc, row, mapping, (101, 200, 3), allow_unverified=True)


@pytest.mark.parametrize("xy", [[float("nan"), 20], [-1, 20], [200, 20], [30, 100], [20]])
def test_invalid_manual_pixels_are_rejected(manual_case, xy):
    doc, row, mapping = manual_case
    doc["views"]["right_profile"]["points"]["pronasale"]["xy"] = xy
    with pytest.raises(ValueError, match="invalid_manual_pixel"):
        manual_observation(doc, row, mapping, (100, 200, 3), allow_unverified=True)


def test_visibility_must_be_boolean_and_view_may_be_absent(manual_case):
    doc, row, mapping = manual_case
    doc["views"]["right_profile"]["points"]["pronasale"]["visible"] = 1
    with pytest.raises(ValueError, match="explicit_boolean"):
        manual_observation(doc, row, mapping, (100, 200, 3), allow_unverified=True)
    row["view"] = "front"
    assert manual_observation(doc, row, mapping, (100, 200, 3), allow_unverified=True) is None


def test_unverified_point_stays_unverified_even_with_document_approval(manual_case):
    doc, row, mapping = manual_case
    doc.update(review_status="approved", reviewer="synthetic_test_reviewer")
    doc["views"]["right_profile"].update(review_status="approved", face_count=1)
    result = manual_observation(doc, row, mapping, (100, 200, 3), allow_unverified=True)
    assert result["review_status"] == "unverified"


def test_profile_normalizer_comes_from_visible_manual_source_anchors():
    mapping = SimpleNamespace(names=["nasion", "pronasale", "subnasale", "eye_outer_right", "chin"])
    points = {
        name: dict(xy=xy, visible=True, review_status="unverified")
        for name, xy in zip(mapping.names, [[60, 20], [90, 40], [80, 50], [40, 20], [80, 80]])
    }
    view = dict(
        image_sha256="a" * 64,
        width=200,
        height=100,
        review_status="unverified",
        points=points,
        normalizer_anchors=["nasion", "chin"],
    )
    doc = dict(
        subject_id="fixture",
        protocol_version="london-nose-face-2d-v2",
        review_status="unverified",
        views={"right_profile": view},
    )
    row = dict(subject_id="fixture", view="right_profile", image_sha256="a" * 64)
    observed = manual_observation(doc, row, mapping, (100, 200, 3), allow_unverified=True)
    assert observed["normalizer"] == pytest.approx(np.sqrt(20**2 + 60**2) / 200)
    assert observed["normalizer_source"] == "manual_nasion_chin_distance_not_metric_depth"
    assert observed["review_status"] == "unverified"
    points["nasion"]["visible"] = False
    with pytest.raises(ValueError, match="manual_normalizer_anchors_must_be_visible"):
        manual_observation(doc, row, mapping, (100, 200, 3), allow_unverified=True)
