"""Isolated local experimental hybrid segmentation for full-head FLAME preview textures.

Uses Google MediaPipe ``selfie_multiclass_256x256.tflite`` (Apache-2.0) strictly from a
verified local file outside Git. Composes region-specific masks by intersecting/gating
the high-resolution MediaPipe face-mesh tessellation mask with SelfieMulticlass
probabilities, projecting 2D hair onto scalp and body-skin onto neck/ears conservatively
while strictly rejecting background, clothes, and accessories.

Never imported by production ``services.api.compose_ai``.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from .asset_loader import sha256_file
from .texture_projection import face_skin_mask

DEFAULT_SELFIE_SEGMENTER_MODEL = "/tmp/flame2023-private/models/selfie_multiclass_256x256.tflite"
SELFIE_SEGMENTER_SHA256 = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
SELFIE_SEGMENTER_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
)
SELFIE_LABELS = ("background", "hair", "body-skin", "face-skin", "clothes", "others")
IDX_BACKGROUND = 0
IDX_HAIR = 1
IDX_BODY_SKIN = 2
IDX_FACE_SKIN = 3
IDX_CLOTHES = 4
IDX_OTHERS = 5

TEXTURE_MODES = ("face_only", "hybrid_fullhead", "auto")
SURFACE_REGION_FACE = 0
SURFACE_REGION_EARS = 1
SURFACE_REGION_SCALP = 2
SURFACE_REGION_NECK = 3
SURFACE_REGION_NAMES = ("face", "ears", "scalp", "neck")

SELFIE_SEGMENTER_METADATA = {
    "name": "Google MediaPipe SelfieMulticlass (256x256 float32)",
    "license": "Apache-2.0",
    "source_url": SELFIE_SEGMENTER_URL,
    "expected_sha256": SELFIE_SEGMENTER_SHA256,
    "classes": list(SELFIE_LABELS),
    "hair_representation": "2d_texture_projection_only_not_3d_hair_geometry",
    "ear_class_note": (
        "SelfieMulticlass has no dedicated ear class; ear coverage uses conservative FLAME "
        "surface ROIs, visibility, body-skin/face-skin confidence, and observed views only."
    ),
}


def resolve_segmenter_model_path(model_path: str | os.PathLike | None = None) -> Path:
    if model_path is not None:
        return Path(model_path).expanduser()
    env_path = os.getenv("FLAME_PREVIEW_SEGMENTER_MODEL")
    if env_path:
        return Path(env_path).expanduser()
    return Path(DEFAULT_SELFIE_SEGMENTER_MODEL).expanduser()


def resolve_requested_texture_mode(texture_mode: str | None = None) -> str:
    mode = (texture_mode if texture_mode is not None else os.getenv("FLAME_PREVIEW_TEXTURE_MODE", "face_only")).strip()
    if mode not in TEXTURE_MODES:
        raise ValueError(f"texture_mode must be one of {TEXTURE_MODES}, got {mode!r}")
    return mode


class VerifiedSelfieMulticlassSegmenter:
    """Checksum-verified MediaPipe SelfieMulticlass segmenter wrapper for local preview."""

    def __init__(
        self,
        model_path: str | os.PathLike | None = None,
        *,
        expected_sha256: str = SELFIE_SEGMENTER_SHA256,
    ):
        path = resolve_segmenter_model_path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"segmenter_model_missing: {path}")
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha256:
            raise ValueError(f"segmenter_checksum_mismatch: {actual_sha} != {expected_sha256}")

        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        self._mp = mp
        self.model_path = path
        self.model_sha256 = actual_sha
        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(path), delegate=BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.IMAGE,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self.seg = vision.ImageSegmenter.create_from_options(options)
        if tuple(self.seg.labels) != SELFIE_LABELS:
            self.close()
            raise ValueError(f"unexpected_segmenter_labels: {self.seg.labels!r} != {SELFIE_LABELS!r}")

    def close(self) -> None:
        if getattr(self, "seg", None) is not None:
            self.seg.close()
            self.seg = None

    def probabilities(self, img_rgb: np.ndarray) -> np.ndarray:
        """Return float32 ``(H, W, 6)`` class probabilities upsampled to source resolution."""
        if self.seg is None:
            raise RuntimeError("segmenter_closed")
        if img_rgb.ndim != 3 or img_rgb.shape[2] != 3 or img_rgb.dtype != np.uint8:
            raise ValueError("expected RGB uint8 image of shape (H, W, 3)")
        h, w = img_rgb.shape[:2]
        res = self.seg.segment(self._mp.Image(self._mp.ImageFormat.SRGB, np.ascontiguousarray(img_rgb)))
        probs = np.stack([np.squeeze(m.numpy_view()) for m in res.confidence_masks], axis=-1).astype(np.float32)
        if probs.ndim != 3 or probs.shape[2] != len(SELFIE_LABELS):
            raise ValueError(f"unexpected_segmenter_output_shape: {probs.shape}")
        if probs.shape[:2] != (h, w):
            probs = cv2.resize(probs, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        return np.clip(probs, 0.0, 1.0)


def flame_surface_regions(v_template: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Deterministically partition FLAME template faces into face(0), ears(1), scalp(2), neck(3)."""
    c = np.asarray(v_template, dtype=np.float64)[np.asarray(faces, dtype=np.int64)].mean(axis=1)
    ears = (
        (np.abs(c[:, 0]) > 0.068)
        & (c[:, 2] < -0.025)
        & (c[:, 2] > -0.095)
        & (c[:, 1] > -0.042)
        & (c[:, 1] < 0.045)
    )
    neck = (~ears) & ((c[:, 1] < -0.088) | ((c[:, 1] < -0.068 + 0.34 * (0.015 - c[:, 2])) & (c[:, 2] < 0.015)))
    scalp = (~ears) & (~neck) & ((c[:, 1] > 0.072) | (c[:, 2] < -0.028))
    region = np.full(len(faces), SURFACE_REGION_FACE, dtype=np.int32)
    region[ears] = SURFACE_REGION_EARS
    region[scalp] = SURFACE_REGION_SCALP
    region[neck] = SURFACE_REGION_NECK
    return region


def erode_soft_mask(
    prob: np.ndarray,
    *,
    threshold: float = 0.5,
    erode_px: int = 3,
    feather_px: float = 4.0,
) -> np.ndarray:
    """Conservatively erode and distance-feather a probability map to prevent edge halos."""
    binary = (prob >= threshold).astype(np.uint8)
    if not binary.any():
        return np.zeros(prob.shape[:2], dtype=np.float32)
    if erode_px > 0:
        kernel = np.ones((2 * erode_px + 1, 2 * erode_px + 1), dtype=np.uint8)
        eroded = cv2.erode(binary, kernel)
        if eroded.any():
            binary = eroded
        else:
            return np.zeros(prob.shape[:2], dtype=np.float32)
    if feather_px > 0:
        dist = distance_transform_edt(binary > 0)
        soft = np.clip(dist / float(feather_px), 0.0, 1.0)
        return (soft * np.clip(prob, 0.0, 1.0)).astype(np.float32)
    return (binary * np.clip(prob, 0.0, 1.0)).astype(np.float32)


def compose_hybrid_region_masks(
    image_shape: tuple[int, int] | tuple[int, int, int],
    mp_landmarks: np.ndarray,
    selfie_probs: np.ndarray,
) -> dict[int, np.ndarray]:
    """Compose per-region photo-space weights combining MediaPipe face tessellation & SelfieMulticlass."""
    h, w = int(image_shape[0]), int(image_shape[1])
    probs = np.asarray(selfie_probs, dtype=np.float32)
    if probs.ndim != 3 or probs.shape[2] != len(SELFIE_LABELS):
        raise ValueError(f"expected (H, W, {len(SELFIE_LABELS)}) probabilities, got {probs.shape}")
    if probs.shape[:2] != (h, w):
        probs = cv2.resize(probs, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    probs = np.clip(probs, 0.0, 1.0)

    bg = probs[..., IDX_BACKGROUND]
    hair = probs[..., IDX_HAIR]
    body_skin = probs[..., IDX_BODY_SKIN]
    face_skin = probs[..., IDX_FACE_SKIN]
    clothes = probs[..., IDX_CLOTHES]
    others = probs[..., IDX_OTHERS]

    scale = min(1.0, min(h, w) / 128.0)
    res_scale = max(min(h, w) / 256.0, 0.25)
    erode_head = max(1, int(round(4 * scale)))
    erode_bad = max(1, int(round(5 * scale)))
    feather_px = max(1.5, 5.0 * scale)

    head_fg = np.clip(hair + body_skin + face_skin, 0.0, 1.0)
    bad_fg = np.clip(bg + clothes + others, 0.0, 1.0)
    head_safe = erode_soft_mask(head_fg, threshold=0.60, erode_px=erode_head, feather_px=feather_px)
    no_bad = erode_soft_mask(1.0 - bad_fg, threshold=0.65, erode_px=erode_bad, feather_px=feather_px)
    hard_reject = np.clip(1.0 - 2.0 * bad_fg, 0.0, 1.0).astype(np.float32)
    fg_gate = (np.minimum(head_safe, no_bad) * hard_reject).astype(np.float32)

    tess_mask = face_skin_mask((h, w), mp_landmarks, erode_fraction=0.012, feather_fraction=0.03).astype(np.float32)
    face_highres = tess_mask * np.clip((face_skin + 0.35 * hair + 0.50 * body_skin) / 0.35, 0.0, 1.0)
    face_border = np.clip(face_skin + 0.85 * hair + 0.55 * body_skin, 0.0, 1.0)

    # SelfieMulticlass outputs 256x256 logits upsampled to working size: scale clothes/backdrop erosion proportionally.
    clothes_erode = max(2, int(round(6.0 * res_scale)))
    outer_erode = max(2, int(round(3.5 * res_scale)))
    no_clothes_strict = erode_soft_mask(
        1.0 - clothes, threshold=0.85, erode_px=clothes_erode, feather_px=max(2.0, 5.0 * res_scale)
    )
    no_bad_outer = erode_soft_mask(
        1.0 - bad_fg, threshold=0.75, erode_px=outer_erode, feather_px=max(2.0, 4.0 * res_scale)
    )
    no_clothes_soft = (1.0 - np.clip(clothes * 5.0, 0.0, 1.0)).astype(np.float32)
    face_mask = (np.maximum(face_highres, face_border) * fg_gate * no_clothes_soft).astype(np.float32)
    ear_mask = (
        np.clip(body_skin + face_skin + 0.65 * hair, 0.0, 1.0)
        * fg_gate
        * no_bad_outer
        * no_clothes_soft
        * (others < 0.08)
    ).astype(np.float32)
    scalp_mask = (
        np.clip(hair + 0.45 * face_skin + 0.35 * body_skin, 0.0, 1.0) * fg_gate * no_bad_outer * no_clothes_soft
    ).astype(np.float32)
    neck_mask = (
        np.clip(body_skin + 0.85 * face_skin, 0.0, 1.0)
        * fg_gate
        * no_clothes_strict
        * no_bad_outer
        * (bg < 0.06)
        * (others < 0.05)
    ).astype(np.float32)

    return {
        SURFACE_REGION_FACE: face_mask,
        SURFACE_REGION_EARS: ear_mask,
        SURFACE_REGION_SCALP: scalp_mask,
        SURFACE_REGION_NECK: neck_mask,
    }
