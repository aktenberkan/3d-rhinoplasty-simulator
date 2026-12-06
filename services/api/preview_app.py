"""Local-only experimental FLAME preview FastAPI factory and strict read-only validator."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from importlib import import_module
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from geometry.export import load_editable_glb
from geometry.nose_regions import mesh_identity
from services.api.adapter import AdapterUnavailable
from services.api.main import create_app
from services.api.schemas import validate_contract

EXPERIMENTAL_BANNER = "EXPERIMENTAL — UNVERIFIED ANATOMICAL MAPPING"
PREVIEW_ENV_FLAG = "FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW"
DEFAULT_LOOPBACK_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
_OPTIONAL_MODULES = {"cv2", "mediapipe", "scipy", "torch", "trimesh"}


def require_local_preview_env() -> None:
    if os.getenv(PREVIEW_ENV_FLAG) != "1":
        raise RuntimeError(
            "Local unverified preview is disabled; set FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW=1 explicitly."
        )


def parse_loopback_origins(raw: str | None = None) -> list[str]:
    text = raw if raw is not None else os.getenv("NOSE_PREVIEW_ALLOWED_ORIGINS", DEFAULT_LOOPBACK_ORIGINS)
    origins = [item.strip() for item in text.split(",") if item.strip()]
    if not origins or "*" in origins:
        raise ValueError("explicit loopback origins required; wildcard CORS is forbidden")
    for origin in origins:
        parsed = urlparse(origin)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"localhost", "127.0.0.1"}:
            raise ValueError(f"non-loopback CORS origin forbidden for local preview: {origin}")
    return origins


def validate_preview_result(result, job_id, store):
    artifacts = result["artifacts"]
    required = {"baseline_glb", "landmarks", "metadata", "texture"}
    if not required <= artifacts.keys():
        raise ValueError("required preview artifacts missing")
    if "nose_regions" in artifacts or "masks" in artifacts:
        raise ValueError("unverified nose regions cannot be published by preview")
    expected_suffix = {
        "baseline_glb": {".glb"},
        "landmarks": {".json"},
        "metadata": {".json"},
        "texture": {".png", ".jpg"},
        "texture_completed": {".png", ".jpg"},
        "texture_provenance": {".png"},
        "texture_coverage": {".png"},
    }
    if set(artifacts) - set(expected_suffix):
        raise ValueError("unknown preview artifact")
    if len(set(artifacts.values())) != len(artifacts) or "model.json" in artifacts.values():
        raise ValueError("artifact filenames must be unique; model.json is reserved")

    paths = {}
    for name, relative in artifacts.items():
        if not isinstance(relative, str) or Path(relative).name != relative:
            raise ValueError("adapter paths must be flat relative filenames")
        if Path(relative).suffix.lower() not in expected_suffix[name]:
            raise ValueError("unexpected artifact format")
        paths[name] = store.checked_path(job_id + "/" + relative)

    model = result["model"].copy()
    validate_contract("model", model)
    _, mesh = load_editable_glb(paths["baseline_glb"])
    vh, th = mesh_identity(mesh.vertices, mesh.faces)
    expected = model["mesh"]
    if (expected["vertex_count"], expected["face_count"]) != (len(mesh.vertices), len(mesh.faces)):
        raise ValueError("exported mesh counts mismatch")
    if (expected.get("vertex_order_hash"), expected.get("topology_id")) != (vh, th):
        raise ValueError("exported mesh correspondence mismatch")
    if (
        not hasattr(mesh.visual, "uv")
        or mesh.visual.uv is None
        or mesh.visual.uv.shape != (len(mesh.vertices), 2)
        or not np.isfinite(mesh.visual.uv).all()
    ):
        raise ValueError("per-vertex UV required")
    material = mesh.visual.material
    texture = getattr(material, "baseColorTexture", None)
    if texture is None:
        texture = getattr(material, "image", None)
    if texture is None or model["texture"]["source"] != "projected_user_photos":
        raise ValueError("embedded photo-derived texture required")

    metadata = json.loads(paths["metadata"].read_text())
    for key in (
        "model_name",
        "model_repo_commit",
        "weights_file",
        "weights_sha256",
        "license_status",
        "source_views",
        "scale",
        "coordinate_system",
        "timings",
    ):
        if not metadata.get(key):
            raise ValueError("missing reconstruction provenance: " + key)
    if metadata["scale"] != model["scale"] or metadata["coordinate_system"] != model["coordinate_system"]:
        raise ValueError("inconsistent scale or coordinates")
    if not {"front", "right_45", "left_45"} <= set(metadata["source_views"]):
        raise ValueError("three source views required")
    if metadata.get("production_allowed") is not False:
        raise ValueError("preview metadata must keep production_allowed=false")
    if metadata.get("ground_truth_3d") is not False:
        raise ValueError("preview metadata must keep ground_truth_3d=false")
    if metadata.get("likeness_review") != "pending":
        raise ValueError("preview metadata must keep likeness_review=pending")
    if metadata.get("review_status") != "unverified":
        raise ValueError("preview metadata must keep review_status=unverified")
    if metadata["scale"].get("mm_to_world") is not None:
        raise ValueError("preview scale.mm_to_world must remain null")
    if metadata.get("experimental_banner") != EXPERIMENTAL_BANNER:
        raise ValueError("preview experimental banner required")

    model["mesh"] = {**model["mesh"], "url": "/files/" + job_id + "/" + artifacts["baseline_glb"]}
    model["landmarks"] = {**model["landmarks"], "url": "/files/" + job_id + "/" + artifacts["landmarks"]}
    model["texture"] = {
        **model["texture"],
        "url": "/files/" + job_id + "/" + artifacts["texture"],
        "uv_available": True,
    }
    validate_contract("model", model)
    model_path = paths["baseline_glb"].parent / "model.json"
    model_path.write_text(json.dumps(model, allow_nan=False))
    public_paths = [job_id + "/" + relative for relative in artifacts.values()] + [job_id + "/model.json"]
    store.register(public_paths)
    return {
        "artifacts": {
            **{name: "/files/" + job_id + "/" + relative for name, relative in artifacts.items()},
            "model": "/files/" + job_id + "/model.json",
        },
        "model": model,
        "capabilities": {
            "editable_mesh": False,
            "photo_projected_texture": True,
            "nose_tools": [],
        },
        "experimental": {
            "banner": EXPERIMENTAL_BANNER,
            "review_status": "unverified",
            "production_allowed": False,
            "likeness_review": "pending",
            "ground_truth_3d": False,
            "reference_kind": metadata.get("reference_kind", "personal_photos_2d_only"),
            "readonly_reason": (
                "Anatomik eşleme, burun ROI maskeleri ve milimetre ölçeği onaylanmadığı için "
                "deneysel önizleme salt-okunurdur."
            ),
        },
    }


class LazyFlameLocalPreviewAdapter:
    """Load local preview FLAME adapter lazily under the single-worker job lock."""

    def __init__(self, *, mapping_path=None, task_path=None, device=None, fit_config=None):
        self._adapter = None
        self._kwargs = dict(
            allow_unverified=True,
            mapping_path=mapping_path,
            task_path=task_path,
            device=device,
            fit_config=fit_config,
        )

    def _ensure_adapter(self):
        if self._adapter is None:
            cls = import_module("ai.flame2023.preview_adapter").Flame2023LocalPreviewAdapter
            self._adapter = cls(**self._kwargs)
        return self._adapter

    def reconstruct_subject(self, **inputs):
        try:
            return self._ensure_adapter().reconstruct_subject(**inputs)
        except ModuleNotFoundError as exc:
            if (exc.name or "").partition(".")[0] in _OPTIONAL_MODULES:
                raise AdapterUnavailable("flame_runtime_missing") from exc
            raise

    def reconstruct_subject_with_progress(self, *, progress, **inputs):
        try:
            return self._ensure_adapter().reconstruct_subject(progress=progress, **inputs)
        except ModuleNotFoundError as exc:
            if (exc.name or "").partition(".")[0] in _OPTIONAL_MODULES:
                raise AdapterUnavailable("flame_runtime_missing") from exc
            raise

    def close(self):
        if self._adapter is not None:
            self._adapter.close()
            self._adapter = None


def create_preview_app(
    *,
    adapter=None,
    runtime_root=None,
    outputs_root=None,
    allowed_origins=None,
):
    require_local_preview_env()
    origins = allowed_origins if allowed_origins is not None else parse_loopback_origins()
    if any(urlparse(origin).hostname not in {"localhost", "127.0.0.1"} for origin in origins) or "*" in origins:
        raise ValueError("local preview CORS must remain loopback-only")
    default_root = Path(tempfile.gettempdir()) / "flame2023-private" / "preview-runtime"
    active_adapter = adapter if adapter is not None else LazyFlameLocalPreviewAdapter()
    app = create_app(
        adapter=active_adapter,
        runtime_root=runtime_root or os.getenv("NOSE_PREVIEW_RUNTIME_ROOT", str(default_root / "inputs")),
        outputs_root=outputs_root or os.getenv("NOSE_PREVIEW_OUTPUTS_ROOT", str(default_root / "outputs")),
        allowed_origins=origins,
        result_validator=validate_preview_result,
        detailed_invalid_view_messages=True,
        health_extra={
            "experimental_preview": True,
            "review_status": "unverified",
            "production_allowed": False,
            "banner": EXPERIMENTAL_BANNER,
        },
    )
    previous_lifespan = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(target_app):
        async with previous_lifespan(target_app):
            try:
                yield
            finally:
                close_fn = getattr(active_adapter, "close", None)
                if close_fn is not None:
                    close_fn()

    app.router.lifespan_context = lifespan
    return app
