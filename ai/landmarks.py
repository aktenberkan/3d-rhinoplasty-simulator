"""MediaPipe Face Landmarker (Apache-2.0): 478 landmarks, face count and head yaw per photo.

Yaw comes from MediaPipe's facial transformation matrix, reported in the same sign
convention ``ai.view_validation`` uses (a ``right_45`` photo, where the camera sees the
subject's right cheek, is negative; ``left_45`` positive).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

LANDMARKER_TASK = Path(os.environ.get(
    "RHINO_LANDMARKER_TASK", Path.home() / "workspace/rhino-ai/FaceVerse_v4/data/face_landmarker.task"))


class Landmarker:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import vision

        if not LANDMARKER_TASK.exists():
            raise FileNotFoundError(f"missing model file: {LANDMARKER_TASK}")
        self._mp = mp
        self.det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER_TASK)),
            running_mode=vision.RunningMode.IMAGE, num_faces=2,
            output_facial_transformation_matrixes=True))

    def detect(self, img_rgb: np.ndarray):
        """Returns (face_count, lms2d (478,2) px or None, yaw_deg or None)."""
        res = self.det.detect(self._mp.Image(self._mp.ImageFormat.SRGB, np.ascontiguousarray(img_rgb)))
        n = len(res.face_landmarks)
        if n != 1:
            return n, None, None
        h, w = img_rgb.shape[:2]
        lms = np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], dtype=np.float64)
        R = np.asarray(res.facial_transformation_matrixes[0])[:3, :3]
        yaw = float(np.rad2deg(np.arctan2(R[0, 2], R[2, 2])))
        return 1, lms, -yaw


def profile_box(probs: np.ndarray, min_frac: float = 0.005):
    """Face box of a true profile (MediaPipe finds no face there) from the Selfie Multiclass
    face-skin class: largest blob's corners as a (2,2) px array, or None. Only its extent is
    used (``flame_tracking.square_crop``), so the crop scale matches the landmark-box views."""
    import cv2

    m = (probs[..., 3] > 0.5).astype(np.uint8)
    k, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if k <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < min_frac * m.size:
        return None
    x, y, w, h = stats[i, :4]
    return np.array([[x, y], [x + w, y + h]], np.float64)
