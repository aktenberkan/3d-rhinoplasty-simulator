"""Bind cached detector output to exact local photo bytes, view and detector asset."""

import copy
import hashlib
import importlib.metadata

from .detection import TASK_SHA256

SCHEMA = "london-detector-observation-v2"


def bind_cached_observation(observation, row, archive_sha256, payload, shape):
    if hashlib.sha256(payload).hexdigest() != row["image_sha256"]:
        raise ValueError("observation_source_image_hash_mismatch")
    result = copy.deepcopy(observation)
    result["cache_binding"] = dict(
        schema=SCHEMA,
        subject_id=row["subject_id"],
        view=row["view"],
        image_sha256=row["image_sha256"],
        archive_sha256=archive_sha256,
        width=int(shape[1]),
        height=int(shape[0]),
        detector="mediapipe_face_landmarker",
        task_sha256=TASK_SHA256,
        detector_version=importlib.metadata.version("mediapipe"),
        coordinate_space="exif_transposed_image_pixel_centers",
        review_status="unreviewed_detector",
    )
    return result


def validate_cached_observation(observation, row, archive_sha256, shape=None):
    binding = observation.get("cache_binding", {})
    expected = dict(
        schema=SCHEMA,
        subject_id=row["subject_id"],
        view=row["view"],
        image_sha256=row["image_sha256"],
        archive_sha256=archive_sha256,
        detector="mediapipe_face_landmarker",
        task_sha256=TASK_SHA256,
        coordinate_space="exif_transposed_image_pixel_centers",
        review_status="unreviewed_detector",
    )
    if any(binding.get(k) != v for k, v in expected.items()) or not binding.get("detector_version"):
        raise ValueError("observation_cache_binding_mismatch_regenerate_preprocessing")
    for name in ("width", "height"):
        if type(binding.get(name)) is not int or binding[name] <= 0:
            raise ValueError("observation_cache_image_dimensions_invalid")
    if shape is not None and (binding["width"], binding["height"]) != (shape[1], shape[0]):
        raise ValueError("observation_cache_image_dimensions_mismatch")
    return observation
