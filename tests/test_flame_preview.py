"""Isolated local experimental FLAME preview tests and production guard checks."""

# ruff: noqa: E402
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from ai.flame2023.preview_adapter import (
    EXPERIMENTAL_BANNER,
    Flame2023LocalPreviewAdapter,
    prepare_image,
)
from scripts.cleanup_flame_preview import cleanup_preview
from services.api import compose_ai
from services.api.adapter import AdapterUnavailable, InvalidViewError
from services.api.main import create_app
from services.api.preview_app import create_preview_app, parse_loopback_origins
from tests.test_api import post


def _write_fake_preview_artifacts(
    out_dir: Path, *, production_allowed=False, mm_to_world=None, include_regions=False
):
    mesh = trimesh.creation.icosphere(subdivisions=1)
    uv = np.column_stack(((mesh.vertices[:, 0] + 1) / 2, (mesh.vertices[:, 1] + 1) / 2))
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv, image=Image.new("RGB", (8, 8), "tan"))
    mesh.export(out_dir / "flame_experimental_UNVERIFIED.glb")
    exported = trimesh.load(out_dir / "flame_experimental_UNVERIFIED.glb", force="scene", process=False)
    actual = next(iter(exported.geometry.values()))
    from geometry.nose_regions import mesh_identity

    vh, th = mesh_identity(actual.vertices, actual.faces)
    Image.new("RGB", (8, 8), "tan").save(out_dir / "albedo_UNVERIFIED.png")
    scale = {"unit": "mm_estimated", "mm_to_world": mm_to_world, "source": "pending_calibration"}
    if mm_to_world is not None:
        scale["source"] = "other"
        scale["notes"] = "unexpected"
    model = dict(
        schema_version="1.0",
        model_id="flame-open-exp-test",
        subject_id=out_dir.name,
        coordinate_system="RH_Y_UP_Z_FORWARD",
        mesh={
            "url": "flame_experimental_UNVERIFIED.glb",
            "format": "glb",
            "vertex_count": len(actual.vertices),
            "face_count": len(actual.faces),
            "vertex_order_hash": vh,
            "topology_id": th,
        },
        texture={"url": "albedo_UNVERIFIED.png", "source": "projected_user_photos", "uv_available": True},
        landmarks={"url": "landmarks_UNVERIFIED.json", "coordinate_space": "mesh"},
        scale=scale,
    )
    landmarks = {
        "coordinate_system": "RH_Y_UP_Z_FORWARD",
        "review_status": "unverified",
        "production_allowed": False,
        "landmarks": {},
    }
    metadata = {
        "experimental_banner": EXPERIMENTAL_BANNER,
        "review_status": "unverified",
        "production_allowed": production_allowed,
        "likeness_review": "pending",
        "ground_truth_3d": False,
        "reference_kind": "personal_photos_2d_only",
        "model_name": "FLAME 2023 Open",
        "model_repo_commit": "test",
        "weights_file": "flame2023_Open.pkl",
        "weights_sha256": "0" * 64,
        "license_status": "CC-BY-4.0",
        "source_views": ["front", "right_45", "left_45"],
        "scale": scale,
        "coordinate_system": "RH_Y_UP_Z_FORWARD",
        "timings": {"total_backend_ms": 1},
    }
    (out_dir / "landmarks_UNVERIFIED.json").write_text(json.dumps(landmarks))
    (out_dir / "reconstruction_metadata.json").write_text(json.dumps(metadata))
    artifacts = {
        "baseline_glb": "flame_experimental_UNVERIFIED.glb",
        "metadata": "reconstruction_metadata.json",
        "landmarks": "landmarks_UNVERIFIED.json",
        "texture": "albedo_UNVERIFIED.png",
    }
    if include_regions:
        (out_dir / "nose_regions.json").write_text("{}")
        artifacts["nose_regions"] = "nose_regions.json"
    return {"model": model, "artifacts": artifacts}


def test_compose_flame_preview_refuses_import_without_explicit_flag(monkeypatch):
    env = dict(os.environ)
    env.pop("FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW", None)
    proc = subprocess.run(
        [sys.executable, "-c", "import services.api.compose_flame_preview"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW=1" in proc.stderr

    env["FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW"] = "0"
    proc_zero = subprocess.run(
        [sys.executable, "-c", "import services.api.compose_flame_preview"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_zero.returncode != 0


def test_preview_cors_rejects_wildcard_and_non_loopback(monkeypatch, tmp_path):
    monkeypatch.setenv("FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW", "1")
    with pytest.raises(ValueError, match="wildcard"):
        parse_loopback_origins("*")
    with pytest.raises(ValueError, match="non-loopback"):
        parse_loopback_origins("http://192.168.1.25:5173")
    with pytest.raises(ValueError, match="loopback-only"):
        create_preview_app(
            runtime_root=tmp_path / "in",
            outputs_root=tmp_path / "out",
            allowed_origins=["https://example.com"],
        )
    assert parse_loopback_origins() == ["http://localhost:5173", "http://127.0.0.1:5173"]


def test_production_api_still_refuses_unverified_assets_even_with_preview_env(photos, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv("FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW", "1")
    for k in ("FLAME_LANDMARK_MAPPING", "FLAME_NOSE_REGIONS", "FLAME_NOSE_WEIGHTS", "FACE_LANDMARKER_PATH"):
        monkeypatch.delenv(k, raising=False)
    app = create_app(
        adapter=compose_ai.LazyFlame2023OpenAdapter(),
        runtime_root=tmp_path / "inputs",
        outputs_root=tmp_path / "outputs",
    )
    with TestClient(app) as client:
        response = post(client, photos)
        assert response.status_code == 202
        job_id = response.json()["job_id"]
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        result = client.get(f"/api/v1/jobs/{job_id}/result")
        assert job["status"] == "failed"
        assert job["error"]["code"] == "adapter_unavailable"
        assert result.status_code == 409


def test_preview_adapter_requires_double_guard(monkeypatch):
    monkeypatch.delenv("FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW", raising=False)
    with pytest.raises(AdapterUnavailable, match="local_unverified_preview_disabled"):
        Flame2023LocalPreviewAdapter(allow_unverified=True).reconstruct_subject("f", "r", "l")
    monkeypatch.setenv("FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW", "1")
    with pytest.raises(AdapterUnavailable, match="local_unverified_preview_disabled"):
        Flame2023LocalPreviewAdapter(allow_unverified=False).reconstruct_subject("f", "r", "l")


def test_preview_app_publishes_readonly_experimental_result_and_blocks_unsafe_metadata(
    photos, tmp_path, monkeypatch
):
    monkeypatch.setenv("FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW", "1")

    class GoodFake:
        def reconstruct_subject(self, output_dir=None, **kwargs):
            return _write_fake_preview_artifacts(Path(output_dir))

    app = create_preview_app(
        adapter=GoodFake(),
        runtime_root=tmp_path / "in1",
        outputs_root=tmp_path / "out1",
    )
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["experimental_preview"] is True
        assert health["production_allowed"] is False
        assert health["review_status"] == "unverified"
        res = post(client, photos)
        assert res.status_code == 202
        job_id = res.json()["job_id"]
        result = client.get(f"/api/v1/jobs/{job_id}/result").json()
        assert result["capabilities"] == {
            "editable_mesh": False,
            "photo_projected_texture": True,
            "nose_tools": [],
        }
        assert result["experimental"]["banner"] == EXPERIMENTAL_BANNER
        assert result["experimental"]["production_allowed"] is False
        assert result["experimental"]["ground_truth_3d"] is False
        assert result["model"]["scale"]["mm_to_world"] is None
    assert not list((tmp_path / "in1").glob("*"))

    for bad_kwargs in [
        dict(production_allowed=True),
        dict(mm_to_world=0.001),
        dict(include_regions=True),
    ]:

        class BadFake:
            def __init__(self, kw):
                self.kw = kw

            def reconstruct_subject(self, output_dir=None, **kwargs):
                return _write_fake_preview_artifacts(Path(output_dir), **self.kw)

        bad_app = create_preview_app(
            adapter=BadFake(bad_kwargs),
            runtime_root=tmp_path / "in_bad",
            outputs_root=tmp_path / "out_bad",
        )
        with TestClient(bad_app) as client:
            job_id = post(client, photos).json()["job_id"]
            job = client.get(f"/api/v1/jobs/{job_id}").json()
            assert job["status"] == "failed"
            assert job["error"]["code"] == "reconstruction_failed"
        assert not list((tmp_path / "out_bad").glob("*"))


def test_preview_error_redaction_and_turkish_invalid_view_messages(photos, tmp_path, monkeypatch):
    monkeypatch.setenv("FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW", "1")

    class InvalidAdapter:
        def __init__(self, msg):
            self.msg = msg

        def reconstruct_subject(self, **kwargs):
            raise InvalidViewError(self.msg)

    app_clean = create_preview_app(
        adapter=InvalidAdapter("Ön (0°): Fotoğrafta yüz tespit edilemedi."),
        runtime_root=tmp_path / "in_a",
        outputs_root=tmp_path / "out_a",
    )
    with TestClient(app_clean) as client:
        job_id = post(client, photos).json()["job_id"]
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        assert job["status"] == "failed"
        assert job["error"]["code"] == "invalid_view"
        assert job["error"]["message"] == "Ön (0°): Fotoğrafta yüz tespit edilemedi."

    app_redact = create_preview_app(
        adapter=InvalidAdapter("/private/secret/path/front.jpg failed"),
        runtime_root=tmp_path / "in_b",
        outputs_root=tmp_path / "out_b",
    )
    with TestClient(app_redact) as client:
        job_id = post(client, photos).json()["job_id"]
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        assert job["error"]["code"] == "invalid_view"
        assert "/private" not in job["error"]["message"]


def test_prepare_image_preserves_portrait_aspect_ratio(tmp_path):
    p = tmp_path / "portrait.jpg"
    Image.new("RGB", (1800, 2400), (120, 110, 100)).save(p)
    prepared = prepare_image(p, max_side=1600)
    assert prepared["original_size"] == [1800, 2400]
    assert prepared["working_size"] == [1200, 1600]
    assert prepared["image"].shape == (1600, 1200, 3)


def test_duplicate_photo_rejection_without_detector(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW", "1")
    adapter = Flame2023LocalPreviewAdapter(allow_unverified=True)
    # Stub initialized internals so duplicate check executes without model files.
    adapter.model = object()
    adapter.detector = SimpleNamespace(
        observe=lambda rgb: {"valid": False, "face_count": 0, "problems": ["expected_exactly_one_face"]}
    )
    adapter.mapping = SimpleNamespace(nose=np.array([True, False, False, False, False, False]))
    adapter.arrays = {"f": np.zeros((1, 3), dtype=np.int64), "v_template": np.zeros((1, 3))}
    adapter.metadata = {}
    adapter.atlas = None
    p = tmp_path / "same.png"
    Image.new("RGB", (200, 200), (140, 130, 120)).save(p)
    with pytest.raises(InvalidViewError, match="aynı fotoğraf"):
        adapter.reconstruct_subject(str(p), str(p), str(p), output_dir=tmp_path / "out")


def test_cleanup_flame_preview_safety_and_deletion(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    with pytest.raises(ValueError, match="Git repository"):
        cleanup_preview(repo_root / "outputs", delete_all=True)

    root = tmp_path / "preview-runtime"
    (root / "outputs" / "job_a").mkdir(parents=True)
    (root / "outputs" / "job_b").mkdir(parents=True)
    (root / "inputs" / "job_a").mkdir(parents=True)
    (root / "outputs" / "job_a" / "test.txt").write_text("x")

    listed = cleanup_preview(root)
    assert listed["existing_jobs"] == ["job_a", "job_b"]
    assert listed["removed_jobs"] == []

    res_one = cleanup_preview(root, job_id="job_a")
    assert res_one["removed_jobs"] == ["job_a"]
    assert not (root / "outputs" / "job_a").exists()
    assert not (root / "inputs" / "job_a").exists()
    assert (root / "outputs" / "job_b").exists()

    res_all = cleanup_preview(root, delete_all=True)
    assert res_all["removed_jobs"] == ["job_b"]
    assert not (root / "outputs" / "job_b").exists()


def test_real_flame_preview_api_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("mediapipe")
    model_path = Path(os.getenv("FLAME_MODEL_PATH", Path.home() / "Models/FLAME2023/flame2023_Open.pkl"))
    task_path = Path(os.getenv("FACE_LANDMARKER_PATH", "/tmp/face_landmarker.task"))
    mapping_path = Path("/tmp/flame2023-private/nose-review/mapping.unverified.v1.json")
    manifest_path = Path("/tmp/flame2023-private/manifest.json")
    if not (
        model_path.is_file() and task_path.is_file() and mapping_path.is_file() and manifest_path.is_file()
    ):
        pytest.skip("private local FLAME preview assets missing")

    manifest = json.loads(manifest_path.read_text())
    archive_path = Path(manifest["archive_path"])
    if not archive_path.is_file():
        pytest.skip("London dataset archive missing")

    dev_rows = [r for r in manifest["files"] if r["split"] == "development"]
    subject = "subject_e50f9ace999f"
    rows = {r["view"]: r for r in dev_rows if r["subject_id"] == subject}
    if not {"front", "right_45", "left_45"} <= rows.keys():
        pytest.skip("expected development subject missing")

    monkeypatch.setenv("FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW", "1")
    monkeypatch.setenv("FLAME_MODEL_PATH", str(model_path))
    monkeypatch.setenv("FACE_LANDMARKER_PATH", str(task_path))
    monkeypatch.setenv("FLAME_PREVIEW_LANDMARK_MAPPING", str(mapping_path))
    monkeypatch.setenv("FLAME_DEVICE", "cpu")
    monkeypatch.setenv("FLAME_FIT_CONFIG", json.dumps({"alignment_steps": 40, "shape_steps": 80}))
    monkeypatch.delenv("FLAME_PREVIEW_DIAGNOSTIC_CAPTURE", raising=False)
    monkeypatch.setenv("NOSE_PREVIEW_DIAGNOSTIC_ROOT", str(tmp_path / "diag_capture"))

    with zipfile.ZipFile(archive_path) as zf:
        files = {
            role: (
                f"{role}.jpg",
                zf.read(rows[role]["zip_member"]),
                "image/jpeg",
            )
            for role in ("front", "right_45", "left_45", "right_profile")
        }

    app = create_preview_app(
        runtime_root=tmp_path / "inputs",
        outputs_root=tmp_path / "outputs",
    )
    try:
        with TestClient(app) as client:
            res = client.post("/api/v1/reconstruct", files=files, data={"consent": "true"})
            assert res.status_code == 202
            job_id = res.json()["job_id"]
            job = client.get(f"/api/v1/jobs/{job_id}").json()
            assert job["status"] == "ready", job
            result = client.get(f"/api/v1/jobs/{job_id}/result").json()
            assert result["capabilities"] == {
                "editable_mesh": False,
                "photo_projected_texture": True,
                "nose_tools": [],
            }
            assert result["model"]["scale"]["mm_to_world"] is None
            assert result["experimental"]["production_allowed"] is False
            assert result["experimental"]["ground_truth_3d"] is False

            meta_res = client.get(result["artifacts"]["metadata"]).json()
            assert meta_res["person_conditioned"] is True
            assert meta_res["shape_norm"] > 0.1
            assert meta_res["texture"]["photo_space_masking"] is True
            # Connected charts allocate by physical surface area, including the
            # unobserved posterior, rather than giving every tiny face equal area.
            assert meta_res["texture"]["photo_fraction"] > 0.10
            assert meta_res["texture"]["region_coverage"]["face"] > 0.30
            assert meta_res["nose_refinement"] == "disabled_pending_reviewed_holdout_gain"
            assert meta_res["mesh_integrity"]["collapsed_faces"] == 0
            assert meta_res["mesh_integrity"]["inverted_relative_to_reference"] == 0

            glb_res = client.get(result["artifacts"]["baseline_glb"])
            assert glb_res.status_code == 200
            from geometry.export import load_editable_glb

            _, mesh = load_editable_glb(io.BytesIO(glb_res.content))
            assert 5023 <= len(mesh.vertices) < 29928 and len(mesh.faces) == 9976
            assert meta_res["texture"]["uv_atlas"]["method"] == "xatlas_connected_charts"
            assert meta_res["texture"]["uv_atlas"]["face_order_preserved"] is True
        assert not list((tmp_path / "inputs").glob("*"))
        assert not (tmp_path / "diag_capture").exists()
    finally:
        app.state.adapter.close()


def test_diagnostic_capture_refuses_git_and_captures_when_enabled(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("mediapipe")
    model_path = Path(os.getenv("FLAME_MODEL_PATH", Path.home() / "Models/FLAME2023/flame2023_Open.pkl"))
    task_path = Path(os.getenv("FACE_LANDMARKER_PATH", "/tmp/face_landmarker.task"))
    mapping_path = Path("/tmp/flame2023-private/nose-review/mapping.unverified.v1.json")
    manifest_path = Path("/tmp/flame2023-private/manifest.json")
    if not (
        model_path.is_file() and task_path.is_file() and mapping_path.is_file() and manifest_path.is_file()
    ):
        pytest.skip("private local FLAME preview assets missing")
    manifest = json.loads(manifest_path.read_text())
    archive_path = Path(manifest["archive_path"])
    if not archive_path.is_file():
        pytest.skip("London dataset archive missing")

    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW", "1")
    monkeypatch.setenv("FLAME_MODEL_PATH", str(model_path))
    monkeypatch.setenv("FACE_LANDMARKER_PATH", str(task_path))
    monkeypatch.setenv("FLAME_PREVIEW_LANDMARK_MAPPING", str(mapping_path))
    monkeypatch.setenv("FLAME_DEVICE", "cpu")
    monkeypatch.setenv("FLAME_FIT_CONFIG", json.dumps({"alignment_steps": 20, "shape_steps": 40}))
    monkeypatch.setenv("FLAME_PREVIEW_DIAGNOSTIC_CAPTURE", "1")
    monkeypatch.setenv("NOSE_PREVIEW_DIAGNOSTIC_ROOT", str(repo_root / "outputs"))

    rows = {
        r["view"]: r
        for r in manifest["files"]
        if r["split"] == "development" and r["subject_id"] == "subject_e50f9ace999f"
    }
    in_dir = tmp_path / "in_photos"
    in_dir.mkdir()
    with zipfile.ZipFile(archive_path) as zf:
        for role in ("front", "right_45", "left_45"):
            (in_dir / f"{role}.jpg").write_bytes(zf.read(rows[role]["zip_member"]))

    adapter = Flame2023LocalPreviewAdapter(allow_unverified=True)
    try:
        with pytest.raises(ValueError, match="outside Git"):
            adapter.reconstruct_subject(
                str(in_dir / "front.jpg"),
                str(in_dir / "right_45.jpg"),
                str(in_dir / "left_45.jpg"),
                output_dir=tmp_path / "out_git_err",
            )
        diag_root = tmp_path / "diag_capture"
        monkeypatch.setenv("NOSE_PREVIEW_DIAGNOSTIC_ROOT", str(diag_root))
        out_dir = tmp_path / "out_ok"
        adapter.reconstruct_subject(
            str(in_dir / "front.jpg"),
            str(in_dir / "right_45.jpg"),
            str(in_dir / "left_45.jpg"),
            output_dir=out_dir,
        )
        captured = diag_root / out_dir.name
        assert (captured / "input_front.jpg").is_file()
        assert (captured / "detected_observations.json").is_file()
        assert (captured / "fitted_parameters.npz").is_file()
        assert (captured / "reconstruction_metadata.json").is_file()
        assert (captured / "flame_experimental_UNVERIFIED.glb").is_file()
    finally:
        adapter.close()


def test_preview_mapping_resolution_and_landmark_weights(tmp_path, monkeypatch):
    import torch

    from ai.flame2023.preview_adapter import (
        apply_preview_landmark_weights,
        preview_fit_config,
        resolve_preview_mapping_path,
    )

    explicit = tmp_path / "explicit.json"
    env_p = tmp_path / "env.json"
    monkeypatch.setenv("FLAME_PREVIEW_LANDMARK_MAPPING", str(env_p))
    assert resolve_preview_mapping_path(explicit) == explicit
    assert resolve_preview_mapping_path(None) == env_p
    monkeypatch.delenv("FLAME_PREVIEW_LANDMARK_MAPPING", raising=False)
    monkeypatch.delenv("FLAME_FIT_CONFIG", raising=False)
    cfg = preview_fit_config()
    assert cfg.shape_prior == pytest.approx(1e-4)
    assert cfg.expression_prior == pytest.approx(3e-3)
    vis = torch.ones((2, 6), dtype=torch.float32)
    weighted = apply_preview_landmark_weights(
        vis,
        ["nasion", "gonion_left", "jaw_mid_right", "brow_mid_left", "temple_right", "chin"],
    )
    np.testing.assert_allclose(
        weighted.numpy(),
        [[1.0, 0.25, 0.25, 0.5, 0.7, 1.0], [1.0, 0.25, 0.25, 0.5, 0.7, 1.0]],
    )


def test_segmenter_missing_and_checksum_failure_handling(tmp_path, monkeypatch):
    from ai.flame2023.asset_loader import load_asset
    from ai.flame2023.preview_segmentation import VerifiedSelfieMulticlassSegmenter

    missing_seg = tmp_path / "missing_segmenter.tflite"
    with pytest.raises(FileNotFoundError, match="segmenter_model_missing"):
        VerifiedSelfieMulticlassSegmenter(missing_seg)

    corrupt_seg = tmp_path / "corrupt_segmenter.tflite"
    corrupt_seg.write_bytes(b"corrupted-bytes")
    with pytest.raises(ValueError, match="segmenter_checksum_mismatch"):
        VerifiedSelfieMulticlassSegmenter(corrupt_seg)

    model_path = Path(os.getenv("FLAME_MODEL_PATH", Path.home() / "Models/FLAME2023/flame2023_Open.pkl"))
    task_path = Path(os.getenv("FACE_LANDMARKER_PATH", "/tmp/face_landmarker.task"))
    mapping_path = Path("/tmp/flame2023-private/nose-review/mapping.unverified.v1.json")
    if not (model_path.is_file() and task_path.is_file() and mapping_path.is_file()):
        pytest.skip("private local FLAME preview assets missing")
    load_asset(model_path)
    monkeypatch.setenv("FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW", "1")
    monkeypatch.setenv("FLAME_MODEL_PATH", str(model_path))
    monkeypatch.setenv("FACE_LANDMARKER_PATH", str(task_path))
    monkeypatch.setenv("FLAME_PREVIEW_LANDMARK_MAPPING", str(mapping_path))

    # Strict hybrid_fullhead fails clearly on missing or corrupted segmenter model.
    adapter_missing = Flame2023LocalPreviewAdapter(
        allow_unverified=True, texture_mode="hybrid_fullhead", segmenter_model_path=missing_seg
    )
    with pytest.raises(AdapterUnavailable, match="segmenter_model_missing"):
        adapter_missing._initialize()

    adapter_corrupt = Flame2023LocalPreviewAdapter(
        allow_unverified=True, texture_mode="hybrid_fullhead", segmenter_model_path=corrupt_seg
    )
    with pytest.raises(AdapterUnavailable, match="segmenter_checksum_mismatch"):
        adapter_corrupt._initialize()

    # Auto mode explicitly falls back to face_only when missing, but still rejects corrupted checksum.
    adapter_auto_missing = Flame2023LocalPreviewAdapter(
        allow_unverified=True, texture_mode="auto", segmenter_model_path=missing_seg
    )
    adapter_auto_missing._initialize()
    try:
        assert adapter_auto_missing.active_texture_mode == "face_only"
        assert adapter_auto_missing.texture_fallback_reason == "segmenter_model_missing"
    finally:
        adapter_auto_missing.close()

    adapter_auto_corrupt = Flame2023LocalPreviewAdapter(
        allow_unverified=True, texture_mode="auto", segmenter_model_path=corrupt_seg
    )
    with pytest.raises(AdapterUnavailable, match="segmenter_checksum_mismatch"):
        adapter_auto_corrupt._initialize()


def test_experimental_flags_cannot_relax_production_compose_ai(photos, tmp_path, monkeypatch):
    monkeypatch.setenv("FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW", "1")
    monkeypatch.setenv("FLAME_PREVIEW_TEXTURE_MODE", "hybrid_fullhead")
    monkeypatch.setenv("FLAME_PREVIEW_CAMERA_MODEL", "pinhole_fixed_f115")
    monkeypatch.setenv("FLAME_PREVIEW_STAGED_NASAL_REFINE", "1")
    monkeypatch.setenv("FLAME_MODEL_PATH", str(tmp_path / "nonexistent_flame.pkl"))
    monkeypatch.setenv("FLAME_LANDMARK_MAPPING", str(tmp_path / "nonexistent_reviewed.json"))
    app = create_app(
        adapter=compose_ai.LazyFlame2023OpenAdapter(),
        runtime_root=tmp_path / "inputs",
        outputs_root=tmp_path / "outputs",
    )
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert "experimental_preview" not in health
        resp = post(client, photos)
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        assert job["status"] == "failed"
        assert job["error"]["code"] == "adapter_unavailable"
        assert client.get(f"/api/v1/jobs/{job_id}/result").status_code == 409


def test_hybrid_fullhead_preview_adapter_metadata_and_neutral_gray_fallback(tmp_path, monkeypatch):
    model_path = Path(os.getenv("FLAME_MODEL_PATH", Path.home() / "Models/FLAME2023/flame2023_Open.pkl"))
    task_path = Path(os.getenv("FACE_LANDMARKER_PATH", "/tmp/face_landmarker.task"))
    seg_path = Path(
        os.getenv(
            "FLAME_PREVIEW_SEGMENTER_MODEL",
            "/tmp/flame2023-private/models/selfie_multiclass_256x256.tflite",
        )
    )
    manifest_path = Path("/tmp/flame2023-private/manifest.json")
    if not (model_path.is_file() and task_path.is_file() and seg_path.is_file() and manifest_path.is_file()):
        pytest.skip("private local FLAME preview + segmenter assets missing")
    manifest = json.loads(manifest_path.read_text())
    archive_path = Path(manifest["archive_path"])
    if not archive_path.is_file():
        pytest.skip("London dataset archive missing")

    monkeypatch.setenv("FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW", "1")
    monkeypatch.setenv("FLAME_MODEL_PATH", str(model_path))
    monkeypatch.setenv("FACE_LANDMARKER_PATH", str(task_path))
    monkeypatch.setenv("FLAME_DEVICE", "cpu")
    monkeypatch.setenv("FLAME_FIT_CONFIG", json.dumps({"alignment_steps": 20, "shape_steps": 40}))

    rows = {
        r["view"]: r
        for r in manifest["files"]
        if r["split"] == "development" and r["subject_id"] == "subject_e50f9ace999f"
    }
    in_dir = tmp_path / "in_photos"
    in_dir.mkdir()
    with zipfile.ZipFile(archive_path) as zf:
        for role in ("front", "right_45", "left_45"):
            (in_dir / f"{role}.jpg").write_bytes(zf.read(rows[role]["zip_member"]))

    out_dir = tmp_path / "out_hybrid"
    adapter = Flame2023LocalPreviewAdapter(
        allow_unverified=True,
        texture_mode="hybrid_fullhead",
        segmenter_model_path=seg_path,
    )
    try:
        adapter.reconstruct_subject(
            str(in_dir / "front.jpg"),
            str(in_dir / "right_45.jpg"),
            str(in_dir / "left_45.jpg"),
            output_dir=out_dir,
        )
    finally:
        adapter.close()

    meta = json.loads((out_dir / "reconstruction_metadata.json").read_text())
    assert meta["production_allowed"] is False
    assert meta["review_status"] == "unverified"
    assert meta["scale"]["mm_to_world"] is None
    assert meta["active_texture_mode"] == "hybrid_fullhead"
    assert meta["requested_texture_mode"] == "hybrid_fullhead"
    assert meta["landmark_weighting_policy"] == "phase2_experiment_e_robust_51pt"
    assert meta["hair_representation"] == "2d_texture_projection_only_not_3d_hair_geometry"
    assert "no dedicated ear class" in meta["ear_class_note"]
    assert meta["segmenter"]["license"] == "Apache-2.0"
    assert meta["texture"]["fallback"] == "neutral_gray_unobserved"
    assert meta["texture"]["region_coverage"]["scalp"] > 0.0
    assert meta["profile_views_used"] == []


def test_estimate_preview_visibility_retains_profile_nasal_ridge_and_hides_far_side():
    pytest.importorskip("torch")
    from ai.flame2023.asset_loader import load_asset
    from ai.flame2023.cameras import yaw_matrix
    from ai.flame2023.landmarks import SurfaceLandmarks
    from ai.flame2023.model import FlameModel
    from ai.flame2023.preview_adapter import estimate_preview_visibility

    model_path = Path(os.getenv("FLAME_MODEL_PATH", Path.home() / "Models/FLAME2023/flame2023_Open.pkl"))
    dense_path = Path("/tmp/flame2023-private/nose-review/mapping.preview_dense.unverified.v1.json")
    if not (model_path.is_file() and dense_path.is_file()):
        pytest.skip("private dense FLAME preview assets missing")
    arrays, meta = load_asset(model_path)
    doc = json.loads(dense_path.read_text())
    mapping = SurfaceLandmarks(doc, arrays["f"], meta["weights_sha256"], allow_unverified=True)
    assert mapping.experimental_unverified is True
    assert doc.get("production_allowed") is False
    model = FlameModel(
        arrays,
        identity_components=meta["identity_components"],
        basis_layout_source=meta["basis_layout_source"],
    )
    R = yaw_matrix(-65.5).numpy()
    vr = arrays["v_template"] @ R.T
    xy = np.column_stack([(vr[:, 0] + 0.12) / 0.24, (-vr[:, 1] + 0.14) / 0.28])
    det_xy = np.zeros((478, 2), dtype=float)
    for row in doc["points"]:
        det_xy[row["detector_index"]] = xy[row["vertex_index"]]
    vis = estimate_preview_visibility(model, mapping, det_xy, -65.5)
    by_name = dict(zip(mapping.names, vis))
    for nose_mid in (
        "nasion",
        "nose_rhinion",
        "nose_dorsum_lower",
        "nose_supratip",
        "pronasale",
        "subnasale",
    ):
        assert by_name[nose_mid] == 1.0
    for far_side in ("eye_outer_right", "alare_right", "gonion_right", "zygoma_right"):
        assert by_name[far_side] == 0.0


@pytest.mark.parametrize("preview_details", [False, True])
def test_required_rejection_evidence_is_preview_only(photos, tmp_path, preview_details):
    from ai.flame2023.preview_adapter import PreviewViewRejected

    states = {
        "front": {
            "state": "provided_but_rejected",
            "issues": ["blurred_face"],
            "hint": "Daha net bir fotoğraf yükleyin.",
        },
        "right_profile": {"state": "not_provided", "issues": [], "hint": None},
    }

    class RejectedAdapter:
        def reconstruct_subject(self, **kwargs):
            raise PreviewViewRejected("Ön fotoğraf bulanık.", states)

    app = create_app(
        adapter=RejectedAdapter(),
        runtime_root=tmp_path / "inputs",
        outputs_root=tmp_path / "outputs",
        detailed_invalid_view_messages=preview_details,
    )
    with TestClient(app) as client:
        result = post(client, photos)
        error = client.get("/api/v1/jobs/" + result.json()["job_id"]).json()["error"]
        assert error["code"] == "invalid_view"
        if preview_details:
            assert error["preview_view_states"] == states
        else:
            assert "preview_view_states" not in error
    assert list((tmp_path / "inputs").iterdir()) == []
    assert list((tmp_path / "outputs").iterdir()) == []


def test_actual_required_rejection_states_redact_observations(tmp_path):
    from ai.flame2023.preview_adapter import PreviewViewRejected

    paths = []
    for i in range(3):
        path = tmp_path / f"photo_{i}.png"
        Image.new("RGB", (320, 400), (100 + i * 20, 120, 130)).save(path)
        paths.append(path)
    adapter = Flame2023LocalPreviewAdapter()
    adapter._initialize = lambda: None
    adapter.mapping = SimpleNamespace(nose=np.array([True, False]))
    adapter.detector = SimpleNamespace(
        observe=lambda rgb: dict(valid=False, problems=["expected_exactly_one_face"], face_count=0)
    )
    with pytest.raises(PreviewViewRejected) as caught:
        adapter.reconstruct_subject(*paths, output_dir=tmp_path / "result")
    states = caught.value.preview_view_states
    assert states["front"]["state"] == "provided_but_rejected"
    assert states["front"]["issues"] == ["expected_exactly_one_face"]
    assert states["right_45"]["issues"] == ["not_evaluated_due_to_required_view_failure"]
    assert states["right_profile"]["state"] == "not_provided"
    assert all(set(row) == {"state", "issues", "hint"} for row in states.values())
