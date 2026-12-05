"""All successful adapter outputs in this file are SYNTHETIC TEST fixtures."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from geometry.nose_regions import MASK_NAMES, mesh_identity
from services.api.main import create_app
from tests.conftest import image_bytes


class SyntheticAdapter:
    def reconstruct_subject(self, output_dir=None, **kwargs):
        from pathlib import Path

        out = Path(output_dir)
        mesh = trimesh.creation.icosphere(subdivisions=1)
        uv = np.column_stack(((mesh.vertices[:, 0] + 1) / 2, (mesh.vertices[:, 1] + 1) / 2))
        mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv, image=Image.new("RGB", (4, 4), "blue"))
        mesh.export(out / "original.glb")
        # Binding is against the exported buffers, including GLB float32 quantization.
        exported = trimesh.load(out / "original.glb", force="scene", process=False)
        actual = next(iter(exported.geometry.values()))
        vh, th = mesh_identity(actual.vertices, actual.faces)
        weights = {name: np.zeros(len(actual.vertices)) for name in MASK_NAMES}
        x, y, z = actual.vertices.T
        weights["tip"] = ((z > 0.8) & (x != 0)).astype(float)
        weights["bridge"] = ((y > 0.8) & (x != 0)).astype(float)
        weights["dorsal_hump"] = weights["bridge"].copy()
        weights["alar_left"] = ((x > 0.8) & (abs(y) < 0.1) & (abs(z) < 0.1)).astype(float)
        weights["alar_right"] = ((x < -0.8) & (abs(y) < 0.1) & (abs(z) < 0.1)).astype(float)
        # This is a mathematically mirrored synthetic sphere, not inferred face correspondence.
        lookup = {tuple(position): index for index, position in enumerate(actual.vertices)}
        pairs = [[i, lookup[(-px, py, pz)]] for i, (px, py, pz) in enumerate(actual.vertices) if px > 0]
        np.savez(out / "masks.npz", **weights)
        scale = {"unit": "mm_estimated", "mm_to_world": None, "source": "pending_calibration"}
        model = dict(
            schema_version="1.0",
            model_id="SYNTHETIC-TEST",
            subject_id="synthetic",
            coordinate_system="RH_Y_UP_Z_FORWARD",
            mesh={
                "url": "/temporary",
                "vertex_count": len(actual.vertices),
                "face_count": len(actual.faces),
                "vertex_order_hash": vh,
                "topology_id": th,
            },
            texture={"url": None, "source": "projected_user_photos"},
            landmarks={"url": "/temporary"},
            scale=scale,
        )
        from services.api.results import LANDMARKS

        landmarks = {
            "coordinate_system": "RH_Y_UP_Z_FORWARD",
            "landmarks": {
                name: {"vertex_index": i, "xyz": actual.vertices[i].tolist()}
                for i, name in enumerate(LANDMARKS)
            },
        }
        regions = {
            "coordinate_system": "RH_Y_UP_Z_FORWARD",
            "pivot": actual.vertices[2].tolist(),
            "centerline_x": 0,
            "width_pairs": pairs,
            "vertex_order_hash": vh,
            "topology_id": th,
        }
        metadata = {
            "model_name": "SYNTHETIC TEST ONLY",
            "model_repo_commit": "test",
            "weights_file": "none-test",
            "weights_sha256": "0" * 64,
            "license_status": "synthetic_test",
            "source_views": ["front", "right_45", "left_45"],
            "scale": scale,
            "coordinate_system": "RH_Y_UP_Z_FORWARD",
            "timings": {"total_backend_ms": 1},
        }
        for filename, obj in [
            ("landmarks.json", landmarks),
            ("regions.json", regions),
            ("metadata.json", metadata),
        ]:
            (out / filename).write_text(json.dumps(obj))
        return {
            "model": model,
            "artifacts": {
                "baseline_glb": "original.glb",
                "metadata": "metadata.json",
                "landmarks": "landmarks.json",
                "nose_regions": "regions.json",
                "masks": "masks.npz",
            },
        }


@pytest.fixture
def app(tmp_path):
    return create_app(runtime_root=tmp_path / "private", outputs_root=tmp_path / "outputs")


@pytest.fixture
def client(app):
    with TestClient(app) as client:
        yield client


def post(client, photos, **kwargs):
    return client.post("/api/v1/reconstruct", files=photos, data={"consent": "true"}, **kwargs)


def test_health_and_unknown(client):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_status"] == "not_ready"
    assert health.json()["code"] == "adapter_unavailable"
    assert client.get("/api/v1/jobs/unknown").status_code == 404
    assert client.get("/api/v1/jobs/unknown/result").status_code == 404


def test_missing_consent_and_missing_photos(client, photos):
    assert client.post("/api/v1/reconstruct").json()["error"]["code"] == "missing_photos"
    assert client.post("/api/v1/reconstruct", files=photos).json()["error"]["code"] == "consent_required"
    for missing in photos:
        response = post(client, {k: v for k, v in photos.items() if k != missing})
        assert response.status_code == 400
        assert response.json()["error"]["stage"] == "validating"


@pytest.mark.parametrize(
    "payload,mime,code",
    [
        (b"", "image/png", "empty_file"),
        (b"garbage", "image/png", "invalid_image"),
        (b"GIF89a", "image/gif", "unsupported_format"),
        (image_bytes(format="JPEG"), "image/png", "mime_mismatch"),
        (image_bytes((32, 32)), "image/png", "invalid_dimensions"),
    ],
)
def test_bad_uploads(client, app, photos, payload, mime, code, tmp_path):
    photos["front"] = ("../../secret.jpg", payload, mime)
    response = post(client, photos)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == code
    assert not list((tmp_path / "private").glob("*"))
    assert list(app.state.jobs.records.values())[0]["status"] == "failed"


def test_file_and_total_limits(tmp_path, photos):
    app = create_app(runtime_root=tmp_path / "in", outputs_root=tmp_path / "out", max_file_bytes=8)
    with TestClient(app) as client:
        assert post(client, photos).status_code == 413
    app = create_app(runtime_root=tmp_path / "in", outputs_root=tmp_path / "out", max_request_bytes=10)
    with TestClient(app) as client:
        assert post(client, photos).json()["error"]["code"] == "request_too_large"


def test_unavailable_lifecycle_cleanup_and_elapsed(client, app, photos, tmp_path):
    response = post(client, photos)
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    job = client.get("/api/v1/jobs/" + job_id).json()
    assert job["history"] == ["validating", "queued", "reconstructing", "failed"]
    assert job["error_code"] == "adapter_unavailable"
    assert job["elapsed_ms"] == client.get("/api/v1/jobs/" + job_id).json()["elapsed_ms"]
    result = client.get("/api/v1/jobs/" + job_id + "/result")
    assert result.status_code == 409 and result.json()["error"]["code"] == "adapter_unavailable"
    assert not list((tmp_path / "private").glob("*"))
    assert not list((tmp_path / "outputs").glob("*"))


def test_synthetic_success_and_publication(app, photos, tmp_path):
    app.state.adapter = SyntheticAdapter()
    with TestClient(app) as client:
        response = post(client, photos)
        job_id = response.json()["job_id"]
        job = client.get("/api/v1/jobs/" + job_id).json()
        assert job["history"] == ["validating", "queued", "reconstructing", "texturing", "ready"]
        result = client.get("/api/v1/jobs/" + job_id + "/result").json()
        assert result["model"]["model_id"] == "SYNTHETIC-TEST"
        for url in result["artifacts"].values():
            file = client.get(url)
            assert file.status_code == 200 and file.content
            assert file.headers["cache-control"] == "no-store"
        assert not list((tmp_path / "private").glob("*"))
        assert client.get("/files/" + job_id + "/not-registered.json").status_code == 404
        (tmp_path / "outputs" / job_id / "unregistered.json").write_text("{}")
        assert client.get("/files/" + job_id + "/unregistered.json").status_code == 404
        for attack in (
            "%2e%2e/private/front.png",
            "%2e%2e%5cprivate%5cfront.png",
            job_id + "/%2e%2e/metadata.json",
            "/etc/passwd",
        ):
            assert client.get("/files/" + attack).status_code == 404
        path = tmp_path / "outputs" / job_id / "metadata.json"
        path.unlink()
        secret = tmp_path / "secret.json"
        secret.write_text('{"secret":true}')
        path.symlink_to(secret)
        assert client.get("/files/" + job_id + "/metadata.json").status_code == 404


def test_failure_redaction(app, photos):
    class BrokenAdapter:
        def reconstruct_subject(self, **kwargs):
            raise RuntimeError("/private/secret user contents traceback")

    app.state.adapter = BrokenAdapter()
    with TestClient(app) as client:
        job_id = post(client, photos).json()["job_id"]
        response = client.get("/api/v1/jobs/" + job_id)
        assert response.json()["status"] == "failed"
        assert "secret" not in response.text and "traceback" not in response.text


def test_not_ready_and_poll_during_inference(app, photos):
    entered, release = threading.Event(), threading.Event()

    class WaitingAdapter:
        def reconstruct_subject(self, **kwargs):
            entered.set()
            assert release.wait(10)
            raise RuntimeError("test termination")

    app.state.adapter = WaitingAdapter()
    with TestClient(app) as client, ThreadPoolExecutor() as executor:
        future = executor.submit(post, client, photos)
        try:
            assert entered.wait(5)
            job_id = next(iter(app.state.jobs.records))
            assert client.get("/api/v1/jobs/" + job_id).json()["status"] == "reconstructing"
            result = client.get("/api/v1/jobs/" + job_id + "/result")
            assert result.status_code == 409 and result.json()["error"]["code"] == "not_ready"
            assert client.get("/health").status_code == 200
        finally:
            release.set()
        assert future.result().status_code == 202


def test_cors(client, photos):
    response = client.options(
        "/api/v1/reconstruct",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
    )
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    response = client.options(
        "/api/v1/reconstruct",
        headers={"Origin": "https://untrusted.invalid", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in response.headers


@pytest.mark.parametrize("field", ["right_profile", "left_profile"])
def test_optional_photos(client, photos, field):
    photos[field] = ("anything.png", image_bytes(), "image/png")
    response = post(client, photos)
    assert response.status_code == 202


def test_optional_video_validation(client, photos):
    photos["video"] = ("test.mp4", b"bad MP4", "video/mp4")
    assert post(client, photos).json()["error"]["code"] == "invalid_video"
    photos["video"] = ("test.mov", b"garbage", "video/quicktime")
    assert post(client, photos).json()["error"]["code"] == "unsupported_format"


def test_malformed_adapter_artifacts_never_published(app, photos, tmp_path):
    class BadResultAdapter(SyntheticAdapter):
        def reconstruct_subject(self, **kwargs):
            result = super().reconstruct_subject(**kwargs)
            result["model"]["mesh"]["vertex_order_hash"] = "incorrect"
            return result

    app.state.adapter = BadResultAdapter()
    with TestClient(app) as client:
        job_id = post(client, photos).json()["job_id"]
        assert client.get("/api/v1/jobs/" + job_id).json()["status"] == "failed"
        assert app.state.artifacts.registered == {}
        assert not list((tmp_path / "outputs").glob("*"))


def test_generated_input_names_and_cleanup(app, photos, tmp_path):
    seen = []

    class InspectAdapter:
        def reconstruct_subject(self, **kwargs):
            from pathlib import Path

            for field in ("front", "right_45", "left_45"):
                path = Path(kwargs[field + "_path"])
                assert path.name == field + ".png" and path.is_file()
                seen.append(path)
            raise RuntimeError("test done")

    app.state.adapter = InspectAdapter()
    photos["front"] = ("../../escape.png", image_bytes(), "image/png")
    with TestClient(app) as client:
        assert post(client, photos).status_code == 202
    assert len(seen) == 3 and all(not path.exists() for path in seen)


def test_state_machine_rejects_invalid_transition(app):
    jobs = app.state.jobs
    job_id = jobs.create()
    with pytest.raises(ValueError):
        jobs.transition(job_id, "ready")


def test_reserved_artifact_filename_not_published(app, photos):
    class ReservedAdapter(SyntheticAdapter):
        def reconstruct_subject(self, **kwargs):
            result = super().reconstruct_subject(**kwargs)
            result["artifacts"]["metadata"] = "model.json"
            return result

    app.state.adapter = ReservedAdapter()
    with TestClient(app) as client:
        job_id = post(client, photos).json()["job_id"]
        assert client.get("/api/v1/jobs/" + job_id).json()["status"] == "failed"
        assert not app.state.artifacts.registered


@pytest.mark.parametrize("failure", ["missing_pairs", "empty_bridge", "unequal_weights"])
def test_incompatible_width_masks_prevent_ready_state(app, photos, failure):
    class InvalidWidthAdapter(SyntheticAdapter):
        def reconstruct_subject(self, **kwargs):
            from pathlib import Path

            result = super().reconstruct_subject(**kwargs)
            root = Path(kwargs["output_dir"])
            if failure == "missing_pairs":
                path = root / "regions.json"
                regions = json.loads(path.read_text())
                del regions["width_pairs"]
                path.write_text(json.dumps(regions))
            else:
                with np.load(root / "masks.npz") as data:
                    weights = {name: data[name].copy() for name in MASK_NAMES}
                if failure == "empty_bridge":
                    weights["bridge"][:] = 0
                else:
                    weights["tip"][np.flatnonzero(weights["tip"])[0]] = 0.5
                np.savez(root / "masks.npz", **weights)
            return result

    app.state.adapter = InvalidWidthAdapter()
    with TestClient(app) as client:
        job_id = post(client, photos).json()["job_id"]
        assert client.get("/api/v1/jobs/" + job_id).json()["status"] == "failed"
        assert not app.state.artifacts.registered


def test_all_fixed_width_support_cannot_advertise_six_tools(app, photos):
    class FixedOnlyAdapter(SyntheticAdapter):
        def reconstruct_subject(self, **kwargs):
            from pathlib import Path

            result = super().reconstruct_subject(**kwargs)
            path = Path(kwargs["output_dir"]) / result["artifacts"]["nose_regions"]
            regions = json.loads(path.read_text())
            pairs = np.array(regions["width_pairs"])
            with np.load(Path(kwargs["output_dir"]) / "masks.npz") as archive:
                active = np.any(np.stack([archive[k] > 0 for k in MASK_NAMES]), axis=0)
            inactive = ~active[pairs].any(axis=1)
            assert inactive.any()
            regions["width_pairs"] = pairs[inactive][:1].tolist()
            remaining = ~np.isin(pairs[:, 0], np.array(regions["width_pairs"])[:, 0])
            regions["width_fixed_vertices"] = pairs[remaining].ravel().tolist()
            path.write_text(json.dumps(regions))
            return result

    app.state.adapter = FixedOnlyAdapter()
    with TestClient(app) as client:
        job_id = post(client, photos).json()["job_id"]
        assert client.get("/api/v1/jobs/" + job_id).json()["status"] == "failed"
        assert app.state.artifacts.registered == {}
