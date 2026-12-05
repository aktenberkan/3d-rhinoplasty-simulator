"""EXPERIMENTAL photo-space skin mask from MediaPipe Selfie Multiclass (flag, default off).

Model: ``selfie_multiclass_256x256.tflite`` (Google MediaPipe, Apache-2.0 per its model
card dated 2023-03-15). Class order is taken from the model's embedded ``labels.txt`` and
checked at load time against ``LABELS`` (also listed in the model card appendix):
0 background, 1 hair, 2 body-skin, 3 face-skin, 4 clothes, 5 others (accessories).

Policy (texture only; geometry is untouched):
  face-skin  -> may texture the face, still subject to landmark hull + z-buffer + view angle
  hair       -> rejected: FaceVerse V4 has no scalp/hair semantic region to receive it
  body-skin  -> rejected: ears/neck stay excluded by ``photo_region`` (team decision)
  clothes, background, others (earrings, glasses) -> rejected
The weight is a smooth ramp of the face-skin probability (soft, not argmax), so
uncertain borders fade to the model-colour fallback instead of switching hard.

The model is loaded only from a local file (``RHINO_SEGMENTER_MODEL`` or the default
path outside the repo); there is no runtime download.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

LABELS = ("background", "hair", "body-skin", "face-skin", "clothes", "others")
FACE_SKIN = LABELS.index("face-skin")
SEGMENTER_MODEL = Path(os.environ.get(
    "RHINO_SEGMENTER_MODEL",
    Path.home() / "workspace/rhino-ai/models/selfie_multiclass/selfie_multiclass_256x256.tflite"))
MODES = ("off", "selfie_multiclass")


def segmentation_mode() -> str:
    mode = os.environ.get("RHINO_TEXTURE_SEGMENTATION", "off")
    if mode not in MODES:
        raise ValueError(f"RHINO_TEXTURE_SEGMENTATION must be one of {MODES}, got {mode!r}")
    return mode


class SelfieMulticlassSegmenter:
    def __init__(self, model_path: str | os.PathLike | None = None):
        model_path = Path(model_path if model_path is not None else SEGMENTER_MODEL)
        if not model_path.is_file():
            raise FileNotFoundError(f"segmentation model missing: {model_path.name}")
        import mediapipe as mp
        from mediapipe.tasks.python import vision

        self._mp = mp
        self.model_path = model_path
        self.seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            output_confidence_masks=True, output_category_mask=False))
        if tuple(self.seg.labels) != LABELS:
            raise ValueError(f"unexpected segmenter labels {self.seg.labels}; expected {LABELS}")

    def probabilities(self, img_rgb: np.ndarray) -> np.ndarray:
        """H,W,6 float32 class probabilities at the photo's own resolution (MediaPipe
        resizes the confidence masks back to the input size; checked here)."""
        if img_rgb.ndim != 3 or img_rgb.shape[2] != 3 or img_rgb.dtype != np.uint8:
            raise ValueError("expected an RGB uint8 image H,W,3")
        res = self.seg.segment(self._mp.Image(self._mp.ImageFormat.SRGB, np.ascontiguousarray(img_rgb)))
        probs = np.stack([m.numpy_view() for m in res.confidence_masks], -1).astype(np.float32)
        if probs.shape != img_rgb.shape[:2] + (len(LABELS),):
            raise ValueError(f"segmenter output {probs.shape} does not match image {img_rgb.shape[:2]}")
        return probs


def skin_weight(probs: np.ndarray, lo: float = 0.3, hi: float = 0.7) -> np.ndarray:
    """Soft photo-space weight from the face-skin probability: 0 below ``lo``, 1 above ``hi``,
    smoothstep in between."""
    if probs.ndim != 3 or probs.shape[2] != len(LABELS):
        raise ValueError(f"expected H,W,{len(LABELS)} probabilities, got {probs.shape}")
    x = np.clip((probs[..., FACE_SKIN] - lo) / (hi - lo), 0.0, 1.0)
    return (x * x * (3 - 2 * x)).astype(np.float32)
