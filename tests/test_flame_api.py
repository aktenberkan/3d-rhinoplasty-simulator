"""Default FLAME composition and honest failure. No synthetic mesh as ready output."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from services.api import compose_ai
from services.api.adapter import AdapterUnavailable, InvalidViewError
from services.api.main import create_app
from tests.test_api import post


def test_default_flame_import_is_lazy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from services.api.compose_ai import app,LazyFlame2023OpenAdapter
assert isinstance(app.state.adapter,LazyFlame2023OpenAdapter)
for name in ('torch','mediapipe','ai.flame2023.adapter','ai.reconstruct','faceversev4'):
    assert name not in sys.modules,name
""",
        ],
        check=True,
    )


def test_lazy_flame_constructed_once(monkeypatch):
    calls = []

    class Fake:
        def __init__(self):
            calls.append("init")

        def reconstruct_subject(self, **kwargs):
            calls.append(kwargs)
            return {"fixture": "not_a_ready_model"}

    def load(name):
        assert name == "ai.flame2023.adapter"
        return SimpleNamespace(Flame2023OpenAdapter=Fake)

    monkeypatch.setattr(compose_ai, "import_module", load)
    adapter = compose_ai.LazyFlame2023OpenAdapter()
    assert adapter.reconstruct_subject(front_path="fixture")["fixture"] == "not_a_ready_model"
    adapter.reconstruct_subject(front_path="fixture")
    assert calls == ["init", {"front_path": "fixture"}, {"front_path": "fixture"}]


@pytest.mark.parametrize(
    "exception,code",
    [
        (AdapterUnavailable("/private/model"), "adapter_unavailable"),
        (InvalidViewError("/private/image"), "invalid_view"),
        (ValueError("/private/failure"), "reconstruction_failed"),
    ],
)
def test_flame_error_redaction_and_private_cleanup(photos, tmp_path, monkeypatch, exception, code):
    class Fake:
        def reconstruct_subject(self, **inputs):
            raise exception

    monkeypatch.setattr(compose_ai, "import_module", lambda _: SimpleNamespace(Flame2023OpenAdapter=Fake))
    app = create_app(
        adapter=compose_ai.LazyFlame2023OpenAdapter(),
        runtime_root=tmp_path / "inputs",
        outputs_root=tmp_path / "outputs",
    )
    with TestClient(app) as client:
        response = post(client, photos)
        job = client.get("/api/v1/jobs/" + response.json()["job_id"]).json()
        assert job["status"] == "failed" and job["error"]["code"] == code
        assert "/private" not in str(job)
    assert not list((tmp_path / "inputs").glob("*"))
    assert not list((tmp_path / "outputs").glob("*"))


def test_real_flame_adapter_refuses_missing_reviewed_assets(monkeypatch):
    pytest.importorskip("torch")
    from ai.flame2023.adapter import Flame2023OpenAdapter

    for k in ("FLAME_LANDMARK_MAPPING", "FLAME_NOSE_REGIONS", "FLAME_NOSE_WEIGHTS", "FACE_LANDMARKER_PATH"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(AdapterUnavailable, match="reviewed_flame_assets_missing"):
        Flame2023OpenAdapter().reconstruct_subject("front", "right", "left")
