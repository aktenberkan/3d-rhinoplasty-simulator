"""CPU-only composition and error routing, using synthetic inputs and a fake runtime."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from services.api import compose_faceverse_legacy as compose_ai
from services.api.adapter import AdapterUnavailable, InvalidViewError
from services.api.main import create_app
from tests.test_api import post


def test_ai_composition_import_is_lazy_and_default_app_stays_unavailable():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from fastapi.testclient import TestClient
from services.api.adapter import UnavailableAdapter
from services.api.main import app as default_app
from services.api.compose_faceverse_legacy import app, LazyFaceVerseAdapter
for module in ("ai", "torch", "mediapipe", "cv2", "faceversev4"):
    assert module not in sys.modules, module
assert isinstance(app.state.adapter, LazyFaceVerseAdapter)
assert isinstance(default_app.state.adapter, UnavailableAdapter)
assert TestClient(app).get("/health").json() == {
    "status": "ok", "model_status": "adapter_configured", "adapter_available": True, "code": None,
}
assert TestClient(default_app).get("/health").json() == {
    "status": "ok", "model_status": "not_ready", "adapter_available": False, "code": "adapter_unavailable",
}
for module in ("ai", "torch", "mediapipe", "cv2", "faceversev4"):
    assert module not in sys.modules, module
""",
        ],
        check=True,
    )


def test_lazy_adapter_constructs_once_and_delegates_every_argument(monkeypatch):
    calls = []

    class FakeFaceVerse:
        def __init__(self):
            calls.append("constructed")

        def reconstruct_subject(self, **inputs):
            calls.append(inputs)
            return result

    result = {"model": {}, "artifacts": {}}
    modules = {
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True, init=lambda: calls.append("cuda_init"))
        ),
        "ai.reconstruct": SimpleNamespace(FaceVerseAdapter=FakeFaceVerse),
    }
    monkeypatch.setattr(compose_ai, "import_module", modules.__getitem__)

    adapter = compose_ai.LazyFaceVerseAdapter()
    inputs = dict(
        front_path="front.png",
        right_45_path="right_45.png",
        left_45_path="left_45.png",
        right_profile_path=None,
        left_profile_path="left_profile.png",
        video_path="video.mp4",
        output_dir="output",
    )
    assert calls == []
    assert adapter.reconstruct_subject(**inputs) is result
    assert adapter.reconstruct_subject(**inputs) is result
    assert calls == ["cuda_init", "constructed", inputs, inputs]


@pytest.mark.parametrize("failure", ["missing_torch", "no_cuda", "cuda_init"])
def test_runtime_initialization_failure_is_adapter_unavailable(monkeypatch, failure):
    def load(name):
        assert name == "torch"
        if failure == "missing_torch":
            raise ModuleNotFoundError("/private/runtime/path", name="torch")

        def init():
            raise RuntimeError("/private/CUDA/driver")

        return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: failure == "cuda_init", init=init))

    monkeypatch.setattr(compose_ai, "import_module", load)
    with pytest.raises(AdapterUnavailable) as exc:
        compose_ai.LazyFaceVerseAdapter().reconstruct_subject()
    assert "/private" not in str(exc.value)


@pytest.mark.parametrize(
    ("exception", "expected_code", "expected_stage", "expected_message"),
    [
        (
            InvalidViewError("/private/photo/example.png"),
            "invalid_view",
            "validating",
            "Fotoğraflardan biri beklenen açı veya kalite koşullarını karşılamıyor. "
            "Fotoğraf yönergelerine göre yeniden yükleyin.",
        ),
        (
            AdapterUnavailable("/private/checkpoint"),
            "adapter_unavailable",
            "reconstructing",
            "AI adaptörü henüz hazır değil.",
        ),
        (
            ModuleNotFoundError("/private/MediaPipe", name="mediapipe"),
            "adapter_unavailable",
            "reconstructing",
            "AI adaptörü henüz hazır değil.",
        ),
        (
            ValueError("/private/inference"),
            "reconstruction_failed",
            "reconstructing",
            "Model üretilemedi; tekrar deneyin.",
        ),
        (
            ModuleNotFoundError("/private/bug", name="unexpected_module"),
            "reconstruction_failed",
            "reconstructing",
            "Model üretilemedi; tekrar deneyin.",
        ),
    ],
)
def test_composed_job_error_preserves_state_history_and_redacts(
    photos, tmp_path, monkeypatch, exception, expected_code, expected_stage, expected_message
):
    class FakeFaceVerse:
        def reconstruct_subject(self, **inputs):
            raise exception

    modules = {
        "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, init=lambda: None)),
        "ai.reconstruct": SimpleNamespace(FaceVerseAdapter=FakeFaceVerse),
    }
    monkeypatch.setattr(compose_ai, "import_module", modules.__getitem__)
    app = create_app(
        adapter=compose_ai.LazyFaceVerseAdapter(),
        runtime_root=tmp_path / "private",
        outputs_root=tmp_path / "outputs",
    )
    with TestClient(app) as client:
        response = post(client, photos)
        assert response.status_code == 202
        url = "/api/v1/jobs/" + response.json()["job_id"]
        job, result = client.get(url), client.get(url + "/result")
        assert job.status_code == 200
        assert result.status_code == 409
        error = {"code": expected_code, "stage": expected_stage, "message": expected_message}
        assert job.json()["status"] == "failed"
        assert job.json()["stage"] == expected_stage
        assert job.json()["history"] == ["validating", "queued", "reconstructing", "failed"]
        assert job.json()["error"] == error
        assert result.json() == {"error": error}
        assert "/private" not in job.text and "/private" not in result.text
    assert not list((tmp_path / "private").iterdir())
    assert not list((tmp_path / "outputs").iterdir())
