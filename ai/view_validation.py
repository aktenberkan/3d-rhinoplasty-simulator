"""Per-view input checks: one face, landmarks, sharpness, face size, head yaw vs the view's role.

Yaw comes from FaceVerse's own pose regression (``angles[1]`` of the 621-D
coefficient vector, layout from ``coeff_layout`` which mirrors upstream
``FaceVerseModel_torch.split_coeffs``). Sign convention, measured on real photos
(2026-12-05 QA set): a ``right_45`` photo (camera sees the subject's right cheek)
gives about -46 deg, a ``left_45`` photo about +48 deg. The ranges below are
defaults, not universal truth: override with ``ViewPolicy(yaw_ranges_deg=...)``
or the ``RHINO_VIEW_YAW_RANGES`` environment variable (JSON
``{"front": [-15, 15], ...}``).

Roles are never swapped silently: a required view that fails raises
``ViewValidationError`` and, if its yaw fits another role, says which one.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

from services.api.adapter import InvalidViewError

REQUIRED_VIEWS = ("front", "right_45", "left_45")

DEFAULT_YAW_RANGES_DEG = {
    "front": (-15.0, 15.0),
    "right_45": (-70.0, -20.0),
    "left_45": (20.0, 70.0),
    "right_profile": (-120.0, -60.0),
    "left_profile": (60.0, 120.0),
}


class ViewValidationError(InvalidViewError):
    """A required view is unusable. ``problems`` maps view name -> list of reasons."""

    def __init__(self, problems: dict):
        self.problems = problems
        super().__init__("; ".join(f"{k}: {', '.join(v)}" for k, v in problems.items()))


def _env_ranges() -> dict:
    raw = os.environ.get("RHINO_VIEW_YAW_RANGES")
    if not raw:
        return {}
    return {k: (float(v[0]), float(v[1])) for k, v in json.loads(raw).items()}


@dataclass
class ViewPolicy:
    yaw_ranges_deg: dict = field(default_factory=lambda: {**DEFAULT_YAW_RANGES_DEG, **_env_ranges()})
    min_sharpness: float = 15.0      # variance of Laplacian, face crop scaled to 256 px wide
    min_face_px: float = 160.0       # landmark bbox width in the original photo


def coeff_layout(fvd: dict) -> dict:
    """Slices of FaceVerse's coefficient vector exactly as upstream ``split_coeffs``:
    id, exp, tex (dims from the model file), gamma 27, angles 3 (x, y, z), trans 3, eyes 4."""
    i, e, t = fvd["idBase"].shape[1], fvd["exBase"].shape[1], fvd["texBase"].shape[1]
    a = i + e + t
    return {"id": slice(0, i), "exp": slice(i, i + e), "tex": slice(i + e, a),
            "gamma": slice(a, a + 27), "angles": slice(a + 27, a + 30),
            "trans": slice(a + 30, a + 33), "eyes": slice(a + 33, a + 37), "total": a + 37}


def yaw_deg(coeffs: np.ndarray, layout: dict) -> float:
    """Rotation about the vertical axis (upstream ``compute_rotation_matrix``: angles[1] -> rotY)."""
    return float(np.rad2deg(coeffs[layout["angles"]][1]))


def face_sharpness(img_rgb: np.ndarray, lms2d: np.ndarray) -> float:
    """Variance of the Laplacian inside the landmark box after scaling the face to 256 px wide,
    so the value does not depend on photo resolution."""
    import cv2

    x0, y0 = np.floor(lms2d.min(0)).astype(int)
    x1, y1 = np.ceil(lms2d.max(0)).astype(int)
    h, w = img_rgb.shape[:2]
    crop = img_rgb[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)]
    if crop.size == 0:
        return 0.0
    s = 256.0 / crop.shape[1]
    small = cv2.resize(crop, (256, max(int(round(crop.shape[0] * s)), 1)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


def check_view(name: str, yaw: float, sharpness: float, face_px: float, policy: ViewPolicy) -> list:
    """Return the list of problems for one view (empty = usable)."""
    problems = []
    lo, hi = policy.yaw_ranges_deg[name]
    if not lo <= yaw <= hi:
        msg = f"head yaw {yaw:+.1f} deg outside expected [{lo:+.0f}, {hi:+.0f}]"
        other = [k for k, (a, b) in policy.yaw_ranges_deg.items() if k != name and a <= yaw <= b]
        if other:
            msg += f", looks like {other[0]} (check the photo is in the right slot)"
        problems.append(msg)
    if sharpness < policy.min_sharpness:
        problems.append(f"too blurry (sharpness {sharpness:.1f} < {policy.min_sharpness:g})")
    if face_px < policy.min_face_px:
        problems.append(f"face too small ({face_px:.0f} px < {policy.min_face_px:g} px)")
    return problems
