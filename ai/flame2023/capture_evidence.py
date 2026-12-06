"""Evidence states for the isolated preview; camera orbits are never observations."""

import math

ROLES = ("front", "right_45", "left_45", "right_profile", "left_profile")


def capture_evidence(provided, validations, skipped):
    states = {}
    for role in ROLES:
        validation = validations.get(role, {})
        if role not in provided:
            state = "not_provided"
        elif validation.get("accepted"):
            state = "provided_and_accepted"
        elif role in ROLES[:3]:
            state = "provided_but_rejected"
        else:
            state = "provided_but_skipped"
        states[role] = dict(
            state=state,
            issues=validation.get("issues", skipped.get(role, {}).get("issues", [])),
            hint=skipped.get(role, {}).get("message"),
            **{k: v for k, v in validation.items() if k not in {"accepted", "issues"}},
        )
    supporting = []
    for role in ROLES[3:]:
        yaw = validations.get(role, {}).get("yaw_deg")
        if (
            states[role]["state"] == "provided_and_accepted"
            and isinstance(yaw, (int, float))
            and math.isfinite(yaw)
            and (70 <= yaw <= 80 if role == "right_profile" else -80 <= yaw <= -70)
        ):
            supporting.append(role)
    core_ready = all(states[r]["state"] == "provided_and_accepted" for r in ROLES[:3])
    return dict(
        provided_views=[r for r in ROLES if r in provided],
        not_provided_views=[r for r in ROLES if r not in provided],
        view_states=states,
        quality_tier="nose_profile_supported" if supporting and core_ready else "quick_preview",
        profile_support_views=supporting,
        profile_geometry_confidence="unverified_2d_support" if supporting else "low_inferred",
        posterior_geometry_confidence="unobserved",
        anatomical_review_ready=False,
        render_angle_policy="camera_orbit_is_inferred_unless_corresponding_source_accepted; no_3d_ground_truth",
    )
