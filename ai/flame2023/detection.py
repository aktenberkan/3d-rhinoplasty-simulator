"""Local MediaPipe Tasks observations. No face data leaves the process."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

TASK_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
TASK_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
# Verified on all 102 required-view triplets: raw right_45 median +36.12, left_45 -35.51 degrees.
# Positive FLAME Y rotation moves the nose toward image +X, matching the right_45 photos.
YAW_RANGES = {
    "front": (-20, 20),
    "right_45": (20, 75),
    "left_45": (-75, -20),
    "right_profile": (55, 120),
    "left_profile": (-120, -55),
}


def load_rgb(path_or_stream):
    with Image.open(path_or_stream) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


def view_problems(role, yaw, sharpness, crop_width, face_count):
    problems = []
    if face_count != 1:
        problems.append("expected_exactly_one_face")
    if not np.isfinite(yaw) or not YAW_RANGES[role][0] <= yaw <= YAW_RANGES[role][1]:
        problems.append("incorrect_view_angle")
    if not np.isfinite(sharpness) or sharpness < 15:
        problems.append("blurred_face")
    if crop_width < 160:
        problems.append("face_too_small")
    return problems


class FaceDetector:
    def __init__(self, task_path, *, min_detection_confidence=0.5, min_presence_confidence=0.5):
        for value in (min_detection_confidence, min_presence_confidence):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
                or not 0 < value <= 1
            ):
                raise ValueError("detector_confidence_must_be_in_0_1")
        import mediapipe as mp

        path = Path(task_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError("landmarker_asset_missing")
        if hashlib.sha256(path.read_bytes()).hexdigest() != TASK_SHA256:
            raise ValueError("unverified_landmarker_asset")
        self.mp = mp
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(path), delegate=mp.tasks.BaseOptions.Delegate.CPU
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=2,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
        )
        self.runner = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def close(self):
        self.runner.close()

    def observe(self, rgb):
        import cv2

        result = self.runner.detect(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        )
        count = len(result.face_landmarks)
        if count != 1:
            return dict(face_count=count, valid=False, problems=["expected_exactly_one_face"])
        points = np.array(
            [[p.x * rgb.shape[1], p.y * rgb.shape[0], p.z * rgb.shape[1]] for p in result.face_landmarks[0]]
        )
        matrix = np.asarray(result.facial_transformation_matrixes[0])
        # Polar decomposition removes scale/nonrotation noise before extracting yaw.
        u, _, vt = np.linalg.svd(matrix[:3, :3])
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            raise ValueError("invalid_detector_rotation")
        yaw = float(np.rad2deg(np.arctan2(rotation[0, 2], rotation[2, 2])))
        low = np.maximum(np.floor(points[:, :2].min(0)).astype(int), [0, 0])
        high = np.minimum(np.ceil(points[:, :2].max(0)).astype(int), [rgb.shape[1], rgb.shape[0]])
        crop = rgb[low[1] : high[1], low[0] : high[0]]
        sharp = 0.0
        if crop.size:
            small = cv2.resize(crop, (256, max(1, round(256 * crop.shape[0] / crop.shape[1]))))
            sharp = float(cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
        # This detector does not return reliable per-landmark visibility. Review must supply it.
        return dict(
            face_count=count,
            valid=True,
            landmarks=points.tolist(),
            yaw_deg=yaw,
            yaw_convention="atan2(R02,R22); positive=London right_45; polarity checked on 102 triplets; profiles need manual QA",
            transformation=matrix.tolist(),
            sharpness=sharp,
            crop_size=(high - low).tolist(),
            visibility_status="unreviewed",
            problems=[],
        )
