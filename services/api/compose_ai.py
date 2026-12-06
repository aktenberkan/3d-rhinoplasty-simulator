"""Dedicated one-worker API for the FaceVerse CUDA host."""

from __future__ import annotations

import os
from importlib import import_module

from services.api.adapter import AdapterUnavailable, ReconstructionAdapter
from services.api.main import create_app

_OPTIONAL_MODULES = {
    "cv2",
    "faceversev4",
    "mediapipe",
    "scipy",
    "Sim3DR",
    "Sim3DR_Cython",
    "torch",
    "torchvision",
}


class LazyFaceVerseAdapter:
    """Load on the first job under the API's worker lock and reuse the adapter."""

    def __init__(self):
        self._adapter: ReconstructionAdapter | None = None

    def reconstruct_subject(self, **inputs) -> dict:
        try:
            if self._adapter is None:
                torch = import_module("torch")
                try:
                    cuda_available = torch.cuda.is_available()
                    if cuda_available:
                        torch.cuda.init()
                except (RuntimeError, AssertionError) as exc:
                    raise AdapterUnavailable("cuda_initialization_failed") from exc
                if not cuda_available:
                    raise AdapterUnavailable("cuda_unavailable")
                self._adapter = import_module("ai.reconstruct").FaceVerseAdapter()
            # FaceVerse maps missing checkpoints during its own runner initialization.
            return self._adapter.reconstruct_subject(**inputs)
        except ModuleNotFoundError as exc:
            # Allowlist optional dependencies, including those imported during reconstruction.
            root_module = (exc.name or "").partition(".")[0]
            if root_module in _OPTIONAL_MODULES:
                raise AdapterUnavailable("ai_runtime_missing") from exc
            raise


app = create_app(adapter=LazyFaceVerseAdapter())

if os.environ.get("RHINO_PIPELINE", "").strip().lower() == "flame":
    try:  # load the Pixel3DMM models in the background now, not inside the first job
        import_module("ai.flame_tracking").WORKER.start_async()
    except ModuleNotFoundError:
        pass
