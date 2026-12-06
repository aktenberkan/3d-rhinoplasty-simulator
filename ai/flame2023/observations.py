"""Hash-bound manual 2D observations; never fabricate hidden points or 3D truth."""

import numpy as np

NOMINAL_YAW = {"front": 0.0, "right_45": 45.0, "left_45": -45.0, "right_profile": 90.0, "left_profile": -90.0}


def manual_observation(document, row, mapping, image_shape, *, allow_unverified=False):
    if document.get("subject_id") != row["subject_id"]:
        raise ValueError("manual_subject_mismatch")
    if document.get("protocol_version") != "london-nose-face-2d-v2":
        raise ValueError("manual_protocol_v2_required")
    approved = document.get("review_status") == "approved" and bool(document.get("reviewer"))
    if not approved and not allow_unverified:
        raise ValueError("manual_review_required")
    view = document.get("views", {}).get(row["view"])
    if view is None:
        return None
    height, width = image_shape[:2]
    if view.get("image_sha256") != row["image_sha256"]:
        raise ValueError("manual_image_hash_mismatch")
    if view.get("width") != width or view.get("height") != height:
        raise ValueError("manual_image_dimensions_mismatch")
    if not allow_unverified and (view.get("review_status") != "approved" or view.get("face_count") != 1):
        raise ValueError("manual_view_review_required")
    points = view.get("points", {})
    target = np.zeros((len(mapping.names), 2), float)
    visible = np.zeros(len(mapping.names), float)
    for i, name in enumerate(mapping.names):
        entry = points.get(name)
        if entry is None:
            continue
        if not isinstance(entry.get("visible"), bool):
            raise ValueError("manual_visibility_must_be_explicit_boolean")
        if not entry["visible"]:
            continue
        if not allow_unverified and entry.get("review_status") != "approved":
            raise ValueError("manual_point_review_required")
        xy = np.asarray(entry.get("xy"), dtype=float)
        if (
            xy.shape != (2,)
            or not np.isfinite(xy).all()
            or np.any(xy < 0)
            or xy[0] >= width
            or xy[1] >= height
        ):
            raise ValueError("invalid_manual_pixel_coordinates")
        target[i] = xy / width
        visible[i] = 1
    if visible.sum() < 3:
        raise ValueError("insufficient_visible_manual_points")
    # These are initialization priors, never calibrated 45/90-degree camera measurements.
    yaw = view.get("yaw_prior_deg", NOMINAL_YAW[row["view"]])
    if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or not np.isfinite(yaw) or abs(yaw) > 180:
        raise ValueError("invalid_manual_yaw_prior")
    iod = None
    if {"eye_outer_left", "eye_outer_right"} <= set(mapping.names):
        left = mapping.names.index("eye_outer_left")
        right = mapping.names.index("eye_outer_right")
        if visible[left] and visible[right]:
            iod = float(np.linalg.norm(target[left] - target[right]))
    normalizer_source = "visible_outer_eye_distance" if iod is not None else None
    anchors = view.get("normalizer_anchors")
    if anchors is not None:
        if anchors != ["nasion", "chin"] or any(name not in mapping.names for name in anchors):
            raise ValueError("unsupported_manual_normalizer_anchors")
        indices = [mapping.names.index(name) for name in anchors]
        if not all(visible[index] for index in indices):
            raise ValueError("manual_normalizer_anchors_must_be_visible")
        iod = float(np.linalg.norm(target[indices[0]] - target[indices[1]]))
        if iod <= 0 or not np.isfinite(iod):
            raise ValueError("invalid_manual_normalizer")
        normalizer_source = "manual_nasion_chin_distance_not_metric_depth"
    fully_reviewed = (
        approved
        and view.get("review_status") == "approved"
        and type(view.get("face_count")) is int
        and view["face_count"] == 1
        and all(entry.get("review_status") == "approved" for entry in points.values() if entry.get("visible"))
    )
    return dict(
        target=target,
        visible=visible,
        normalizer=iod,
        normalizer_source=normalizer_source,
        yaw_deg=float(yaw),
        source="manual_2d",
        review_status="approved" if fully_reviewed else "unverified",
        yaw_source="human_recorded_role_prior_not_calibration",
        image_sha256=row["image_sha256"],
    )
