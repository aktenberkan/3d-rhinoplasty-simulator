"""Thin adapter around the upstream FaceVerse V4 code (LizhenWangT/FaceVerse_v4).

The upstream repo, its weights and the MediaPipe task file live OUTSIDE this git
repo (default ~/workspace/rhino-ai/FaceVerse_v4, override with FACEVERSE_V4_DIR).
We import upstream modules directly instead of shelling out to run.py, because
run.py declares its flags with ``type=bool`` (so ``--smooth False`` is True) and
only exports vertex-coloured PLY.

The per-image pipeline mirrors upstream run.py (image mode, smooth off):
MediaPipe 478 landmarks -> square bbox + pupil offsets -> ResNet50 -> 621 coeffs.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FACEVERSE_DIR = Path(os.environ.get("FACEVERSE_V4_DIR", Path.home() / "workspace/rhino-ai/FaceVerse_v4"))
FACEVERSE_NPY = FACEVERSE_DIR / "data/faceverse_v4_2.npy"
FACEVERSE_PTH = FACEVERSE_DIR / "data/faceverse_resnet50.pth"
LANDMARKER_TASK = FACEVERSE_DIR / "data/face_landmarker.task"

if str(FACEVERSE_DIR) not in sys.path:
    sys.path.insert(0, str(FACEVERSE_DIR))


class FaceCountError(ValueError):
    """Landmark detection did not find exactly one face in the view."""


@dataclass
class ViewFit:
    """FaceVerse fit of one photo. Arrays are numpy, batch dim removed."""

    name: str
    image_rgb: np.ndarray            # H,W,3 uint8
    lms2d: np.ndarray                # 478,2 MediaPipe landmarks in pixels
    coeffs: np.ndarray               # 621
    bbox: np.ndarray                 # 4, crop box in pixels
    vs_canonical: np.ndarray         # V,3 identity+expression, before pose
    vs_proj: np.ndarray              # V,3 (u px, v px, camera depth; smaller = closer)
    normals_cam: np.ndarray          # V,3 normals after head rotation
    model_colors: np.ndarray         # V,3 in [0,1], FaceVerse latent texture + SH light
    timings_ms: dict = field(default_factory=dict)


class FaceVerseRunner:
    def __init__(self, device: str = "cuda"):
        import mediapipe as mp
        import torch
        from mediapipe.tasks.python import vision

        for p in (FACEVERSE_NPY, FACEVERSE_PTH, LANDMARKER_TASK):
            if not p.exists():
                raise FileNotFoundError(f"missing model file: {p}")

        self.torch = torch
        self.device = torch.device(device)
        t0 = time.perf_counter()
        from faceversev4 import FaceVerseRecon

        self.fvr = FaceVerseRecon(str(FACEVERSE_NPY), str(FACEVERSE_PTH), self.device)
        self.fvd = self.fvr.fvd
        opts = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER_TASK)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=2,  # 2 so we can reject multi-face photos
        )
        self._mp = mp
        self.landmarker = vision.FaceLandmarker.create_from_options(opts)
        self.load_ms = (time.perf_counter() - t0) * 1000

    # --- landmarks (same maths as upstream FrameLoader.detect_lms) -----------
    def detect(self, img_rgb: np.ndarray):
        res = self.landmarker.detect(self._mp.Image(self._mp.ImageFormat.SRGB, np.ascontiguousarray(img_rgb)))
        n = len(res.face_landmarks)
        if n != 1:
            return n, None, None, None
        h, w = img_rgb.shape[:2]
        lms = np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], dtype=np.float64)

        def _norm(x):
            return x / np.linalg.norm(x)

        def _eye(pupil, a, b):
            vec = _norm(lms[a] - lms[b])
            mid = (lms[b] + lms[a]) / 2
            d = np.linalg.norm(lms[a] - lms[b])
            ex = np.dot(lms[pupil] - mid, vec) / d * 3
            ey = np.dot(lms[pupil] - mid, vec[[1, 0]]) / d * -1.5
            return ey, ex

        ley, lex = _eye(473, 362, 263)
        rey, rex = _eye(468, 33, 133)
        x0, y0 = lms.min(0)
        x1, y1 = lms.max(0)
        side = max(x1 - x0, y1 - y0)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        box = np.array([cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2], np.float32)
        eyes = np.array([ley, lex, rey, rex], np.float32)
        return 1, lms, box, eyes

    # --- single image fit -----------------------------------------------------
    def fit(self, img_rgb: np.ndarray, name: str = "view") -> ViewFit:
        torch = self.torch
        timings: dict = {}
        t = time.perf_counter()
        n_faces, lms, box, eyes = self.detect(img_rgb)
        timings["landmarks_ms"] = (time.perf_counter() - t) * 1000
        if n_faces != 1:
            raise FaceCountError(f"{name}: expected exactly 1 face, found {n_faces}")

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.inference_mode():
            coeffs, bbox_list = self.fvr.process_imgs(img_rgb, box[None, :])  # single image: lms shape [1,4]
            coeffs[:, -4:] = torch.from_numpy(eyes[None]).to(coeffs.device)  # pupils from MediaPipe, as upstream
            vs, vs_proj, normal, colors = self.fvr.from_coeffs(coeffs, bbox_list)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        timings["inference_ms"] = (time.perf_counter() - t) * 1000

        return ViewFit(
            name=name,
            image_rgb=img_rgb,
            lms2d=lms,
            coeffs=coeffs[0].detach().cpu().numpy(),
            bbox=bbox_list[0],
            vs_canonical=vs[0],
            vs_proj=vs_proj[0],
            normals_cam=normal[0],
            model_colors=colors[0],
            timings_ms=timings,
        )


def load_rgb(path: str | os.PathLike) -> np.ndarray:
    """Read an image as RGB uint8, honouring EXIF orientation."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
