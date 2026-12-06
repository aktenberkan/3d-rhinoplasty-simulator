"""Synthetic image-boundary tests; not anatomical or 3D validation."""

import numpy as np
import pytest

from ai.flame2023.profile_contour import extract_profile_contour


@pytest.mark.parametrize("role", ["right_profile", "left_profile"])
def test_profile_boundary_uses_observed_pixels_and_preserves_source(role):
    yy, xx = np.mgrid[:256, :256]
    foreground = (xx - 128) ** 2 + (yy - 128) ** 2 < 80**2
    rgb = np.full((256, 256, 3), 210, np.uint8)
    rgb[foreground] = [160, 110, 80]
    before = rgb.copy()
    probs = np.zeros((256, 256, 6), np.float32)
    probs[..., 0] = ~foreground
    probs[..., 3] = foreground
    line, mask, meta = extract_profile_contour(rgb, probs, dict(x=48, y=48, width=160, height=160), role)
    assert len(line) > 30
    for x, y in line:
        expected = np.flatnonzero(foreground[int(y)])
        assert abs(x - (expected[-1] if role == "right_profile" else expected[0])) <= 3
    np.testing.assert_array_equal(rgb, before)
    assert not np.any(mask[~foreground])
    assert meta["ground_truth_3d"] is False and meta["production_allowed"] is False


def test_missing_profile_skin_is_rejected_instead_of_filled():
    rgb = np.full((256, 256, 3), 200, np.uint8)
    probs = np.zeros((256, 256, 6))
    probs[..., 4] = 1
    with pytest.raises(ValueError, match="insufficient_profile_skin_seeds"):
        extract_profile_contour(rgb, probs, dict(x=48, y=48, width=160, height=160), "right_profile")
