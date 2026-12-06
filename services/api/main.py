"""Single-process API. Default adapter is explicitly unavailable."""

import os
import shutil
from pathlib import Path
from time import perf_counter
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException

from services.api.adapter import AdapterUnavailable, InvalidViewError, UnavailableAdapter
from services.api.jobs import Jobs
from services.api.results import validate_result
from services.api.storage import ArtifactStore
from services.api.uploads import InputError, save_upload


def error(code, stage, message, status):
    return JSONResponse({"error": {"code": code, "stage": stage, "message": message}}, status_code=status)


class BodyLimitMiddleware:
    """Bound the entire multipart body, including requests without Content-Length.

    A bounded in-memory body precedes Starlette parsing; per-file limits follow.
    """

    def __init__(self, app, limit):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        scope["upload_started"] = perf_counter()
        chunks, size = [], 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > self.limit:
                return await error("request_too_large", "validating", "Yükleme boyutu sınırı aşıldı.", 413)(
                    scope, receive, send
                )
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        body = b"".join(chunks)
        delivered = False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


def create_app(
    adapter=None,
    *,
    runtime_root=None,
    outputs_root=None,
    max_file_bytes=10 * 1024 * 1024,
    max_request_bytes=80 * 1024 * 1024,
    min_dimension=128,
    allowed_origins=None,
    result_validator=None,
    health_extra=None,
    detailed_invalid_view_messages=False,
):
    app = FastAPI(title="3D Rhinoplasty Simulator", version="0.1.0")
    runtime = Path(runtime_root or os.getenv("NOSE_RUNTIME_ROOT", "runtime/inputs")).resolve()
    outputs = Path(outputs_root or os.getenv("NOSE_OUTPUTS_ROOT", "outputs")).resolve()
    if runtime == outputs or runtime in outputs.parents or outputs in runtime.parents:
        raise ValueError("inputs and outputs must be separate nonnested roots")
    app.state.adapter = adapter if adapter is not None else UnavailableAdapter()
    app.state.jobs = Jobs()
    app.state.artifacts = ArtifactStore(outputs)
    app.add_middleware(BodyLimitMiddleware, limit=max_request_bytes)
    origins = (
        allowed_origins
        if allowed_origins is not None
        else [
            x.strip()
            for x in os.getenv("NOSE_ALLOWED_ORIGINS", "http://localhost:5173").split(",")
            if x.strip()
        ]
    )
    if "*" in origins:
        raise ValueError("explicit private LAN origins required")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        allow_credentials=False,
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return error("invalid_input", "validating", "Yükleme alanlarını kontrol edin.", 400)

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return error(
            "not_found" if exc.status_code == 404 else "invalid_request",
            "request",
            "İstek veya kaynak geçerli değil.",
            exc.status_code,
        )

    @app.exception_handler(Exception)
    async def unexpected_error(request, exc):
        return error("internal_error", "request", "İşlem tamamlanamadı.", 500)

    @app.get("/health")
    def health():
        unavailable = isinstance(app.state.adapter, UnavailableAdapter)
        payload = {
            "status": "ok",
            "model_status": "not_ready" if unavailable else "adapter_configured",
            "adapter_available": not unavailable,
            "code": "adapter_unavailable" if unavailable else None,
        }
        if health_extra:
            payload.update(health_extra)
        return payload

    def run_job(job_id, inputs):
        jobs = app.state.jobs
        out_dir = outputs / job_id
        validator = result_validator or validate_result
        try:
            with jobs.worker_lock:
                jobs.transition(job_id, "reconstructing")
                out_dir.mkdir(parents=True, mode=0o700, exist_ok=False)
                progress_method = getattr(app.state.adapter, "reconstruct_subject_with_progress", None)
                if progress_method is not None:
                    result = progress_method(
                        progress=lambda state: jobs.transition(job_id, state),
                        **inputs,
                        output_dir=str(out_dir),
                    )
                else:
                    result = app.state.adapter.reconstruct_subject(**inputs, output_dir=str(out_dir))
                # FLAME reports the actual texturing boundary; legacy adapters complete atomically.
                if jobs.get(job_id)["status"] != "texturing":
                    jobs.transition(job_id, "texturing")
                output = validator(result, job_id, app.state.artifacts)
                jobs.transition(job_id, "ready", output=output)
        except Exception as exc:
            stage = jobs.get(job_id)["status"]
            if isinstance(exc, InvalidViewError):
                code, stage = "invalid_view", "validating"
                default_message = (
                    "Fotoğraflardan biri beklenen açı veya kalite koşullarını karşılamıyor. "
                    "Fotoğraf yönergelerine göre yeniden yükleyin."
                )
                detail = str(exc).strip() if detailed_invalid_view_messages else ""
                if detail and "/" not in detail and "\\" not in detail:
                    message = detail
                else:
                    message = default_message
            elif isinstance(exc, AdapterUnavailable):
                code, message = "adapter_unavailable", "AI adaptörü henüz hazır değil."
            else:
                code, message = "reconstruction_failed", "Model üretilemedi; tekrar deneyin."
            error = {"code": code, "stage": stage, "message": message}
            # Preview-only opt-in: production keeps the original error contract.
            if detailed_invalid_view_messages and isinstance(exc, InvalidViewError):
                states = getattr(exc, "preview_view_states", None)
                if isinstance(states, dict):
                    error["preview_view_states"] = states
            jobs.transition(job_id, "failed", error=error)
            shutil.rmtree(out_dir, ignore_errors=True)
        finally:
            shutil.rmtree(runtime / job_id, ignore_errors=True)

    @app.post("/api/v1/reconstruct", status_code=202)
    async def reconstruct(
        request: Request,
        background: BackgroundTasks,
        front: Optional[UploadFile] = File(None),
        right_45: Optional[UploadFile] = File(None),
        left_45: Optional[UploadFile] = File(None),
        right_profile: Optional[UploadFile] = File(None),
        left_profile: Optional[UploadFile] = File(None),
        video: Optional[UploadFile] = File(None),
        consent: bool = Form(False),
    ):
        files = dict(
            front=front,
            right_45=right_45,
            left_45=left_45,
            right_profile=right_profile,
            left_profile=left_profile,
            video=video,
        )
        job_id = app.state.jobs.create(request.scope.get("upload_started"))
        directory = runtime / job_id
        try:
            if any(files[name] is None for name in ("front", "right_45", "left_45")):
                raise InputError("missing_photos", "Ön, sağ 45° ve sol 45° fotoğrafları yükleyin.")
            if not consent:
                raise InputError("consent_required", "Yarışma kapsamında veri kullanım onayı gereklidir.")
            directory.mkdir(parents=True, mode=0o700, exist_ok=False)
            inputs = {}
            for field, upload in files.items():
                inputs[field + "_path"] = (
                    (await save_upload(upload, field, directory, max_file_bytes, min_dimension))
                    if upload is not None
                    else None
                )
            app.state.jobs.transition(job_id, "queued")
            background.add_task(run_job, job_id, inputs)
            return {"job_id": job_id, "status": "queued"}
        except InputError as exc:
            app.state.jobs.transition(
                job_id, "failed", error={"code": exc.code, "stage": "validating", "message": exc.message}
            )
            shutil.rmtree(directory, ignore_errors=True)
            return error(exc.code, "validating", exc.message, exc.status)
        except Exception:
            app.state.jobs.transition(
                job_id,
                "failed",
                error={"code": "upload_failed", "stage": "validating", "message": "Yükleme tamamlanamadı."},
            )
            shutil.rmtree(directory, ignore_errors=True)
            return error("upload_failed", "validating", "Yükleme tamamlanamadı.", 500)
        finally:
            for upload in files.values():
                if upload is not None:
                    await upload.close()

    def find_job(job_id):
        try:
            return app.state.jobs.get(job_id)
        except KeyError:
            return None

    @app.get("/api/v1/jobs/{job_id}")
    def get_job(job_id: str):
        return find_job(job_id) or error("job_not_found", "request", "İş bulunamadı.", 404)

    @app.get("/api/v1/jobs/{job_id}/result")
    def get_result(job_id: str):
        job = find_job(job_id)
        if job is None:
            return error("job_not_found", "request", "İş bulunamadı.", 404)
        if job["status"] == "failed":
            return JSONResponse({"error": job["error"]}, status_code=409)
        if job["status"] != "ready":
            return error("not_ready", job["stage"], "Model henüz hazır değil.", 409)
        return {
            "job_id": job_id,
            "status": "ready",
            "elapsed_ms": job["elapsed_ms"],
            **job["output_metadata"],
        }

    @app.get("/files/{path:path}")
    def file(path: str):
        try:
            artifact = app.state.artifacts.get(path)
        except ValueError:
            return error("artifact_not_found", "files", "Çıktı bulunamadı.", 404)
        return FileResponse(
            artifact, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
        )

    return app


app = create_app()
