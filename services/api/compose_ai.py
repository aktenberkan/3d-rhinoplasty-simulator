"""Default FLAME Open composition; FaceVerse remains an explicit legacy option."""

from __future__ import annotations

import os
import tempfile
from importlib import import_module
from pathlib import Path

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


class LazyFlame2023OpenAdapter:
    def __init__(self):
        self._adapter = None

    def reconstruct_subject(self, **inputs):
        try:
            if self._adapter is None:
                self._adapter = import_module("ai.flame2023.adapter").Flame2023OpenAdapter()
            return self._adapter.reconstruct_subject(**inputs)
        except ModuleNotFoundError as exc:
            if (exc.name or "").partition(".")[0] in _OPTIONAL_MODULES:
                raise AdapterUnavailable("flame_runtime_missing") from exc
            raise

    def reconstruct_subject_with_progress(self, *, progress, **inputs):
        try:
            if self._adapter is None:
                self._adapter = import_module("ai.flame2023.adapter").Flame2023OpenAdapter()
            return self._adapter.reconstruct_subject(progress=progress, **inputs)
        except ModuleNotFoundError as exc:
            if (exc.name or "").partition(".")[0] in _OPTIONAL_MODULES:
                raise AdapterUnavailable("flame_runtime_missing") from exc
            raise


_private_root = Path(tempfile.gettempdir()) / "rhino-flame-runtime"
app = create_app(
    adapter=LazyFlame2023OpenAdapter(),
    runtime_root=os.getenv("NOSE_RUNTIME_ROOT", str(_private_root / "inputs")),
    outputs_root=os.getenv("NOSE_OUTPUTS_ROOT", str(_private_root / "outputs")),
)
