# FLAME 2023 Open — Local Experimental Real-Photo Preview Guide

This guide covers the **isolated, local-only experimental preview** path for testing personal photos (`front`, `right_45`, `left_45`, plus optional `right_profile`, `left_profile`) through the real FLAME 2023 Open pipeline and inspecting the textured GLB in the React/Three.js viewer.

> **Status:** `EXPERIMENTAL — UNVERIFIED ANATOMICAL MAPPING`  
> `production_allowed=false`, `ground_truth_3d=false`, `likeness_review=pending`, `mm_to_world=null`.

## 1. Strict Isolation from Production

- Production entry point `services.api.compose_ai:app` is **unchanged**: it still requires reviewed anatomical mapping, reviewed ROI/weights, reviewed coordinate/yaw/visibility policies, and refuses unverified assets (`adapter_unavailable`, HTTP 409).
- Preview entry point `services.api.compose_flame_preview:app` lives separately:
  - Refuses to start unless `FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW=1` is set explicitly.
  - Binds loopback only (`127.0.0.1`) and rejects wildcard or non-loopback CORS origins.
  - Emits read-only GLB previews (`capabilities.editable_mesh=false`, `nose_tools=[]`) with all six nose sliders disabled and `mm_to_world=null`.
  - Never falls back to mock heads, generic templates, or FaceVerse on failure.

## 2. Verified Local Prerequisites

Before launching, ensure these verified local files exist outside Git:
- Official FLAME 2023 Open binary: `~/Models/FLAME2023/flame2023_Open.pkl`  
  SHA-256: `e75a0990728ba038c7da2a420ae4396f7ddd7781366c13026066c5b24f127623`
- MediaPipe Face Landmarker bundle: `/tmp/face_landmarker.task`  
  SHA-256: `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`
- Unverified candidate surface mapping: `/tmp/flame2023-private/nose-review/mapping.unverified.v1.json`
- Native ARM64 Python 3.11.18 environment: `/tmp/rhino-flame-native/bin/python`
- Installed frontend packages: `apps/web/node_modules`

## 3. Launch Commands

### Option A — One-command launcher (recommended)

From the repository root:

```bash
./scripts/start_flame_preview.sh
```

Then open `http://localhost:5173` in your browser. Pressing `Ctrl+C` stops both the preview API and Vite.

### Option B — Two-command manual launch

Terminal 1 (preview API on `127.0.0.1:8001`, 1 worker):

```bash
export FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW=1
export FLAME_MODEL_PATH="$HOME/Models/FLAME2023/flame2023_Open.pkl"
export FACE_LANDMARKER_PATH=/tmp/face_landmarker.task
export FLAME_PREVIEW_LANDMARK_MAPPING=/tmp/flame2023-private/nose-review/mapping.unverified.v1.json
export FLAME_DEVICE=cpu
export NOSE_PREVIEW_RUNTIME_ROOT=/tmp/flame2023-private/preview-runtime/inputs
export NOSE_PREVIEW_OUTPUTS_ROOT=/tmp/flame2023-private/preview-runtime/outputs
export NOSE_PREVIEW_ALLOWED_ORIGINS="http://localhost:5173,http://127.0.0.1:5173"
/tmp/rhino-flame-native/bin/python -m uvicorn services.api.compose_flame_preview:app --host 127.0.0.1 --port 8001 --workers 1
```

Terminal 2 (frontend on `127.0.0.1:5173`):

```bash
cd apps/web
VITE_API_MODE=api VITE_API_BASE=http://127.0.0.1:8001 VITE_FLAME_PREVIEW=1 npm run dev -- --host 127.0.0.1 --port 5173
```

## 4. Personal Photo Guidance & Privacy

- Upload **required**: `front` (0°), `right_45` (+45°), `left_45` (-45°).
- Upload **optional**: `right_profile` (+90°), `left_profile` (-90°).
- Large images (up to 8192 px) are automatically resized proportionally to a max side of `1600` px while preserving exact aspect ratio (portrait, square, or landscape).
- Duplicate photos across views, missing/multiple faces, extreme blur, under/over-exposure, or wrong yaw angles on required views return explicit Turkish guidance without guessing or swapping views.
- Optional profiles that fail detection or angle checks are logged in `skipped_views` and skipped cleanly without failing the required triplet.
- All processing runs locally on your Mac. No image leaves loopback. Uploaded temporary inputs and failed job directories are automatically deleted on completion/failure.

## 5. Local Cleanup Command

List or delete successful private preview job outputs under `/tmp/flame2023-private/preview-runtime`:

```bash
/tmp/rhino-flame-native/bin/python -m scripts.cleanup_flame_preview --list
/tmp/rhino-flame-native/bin/python -m scripts.cleanup_flame_preview --job-id <job_id>
/tmp/rhino-flame-native/bin/python -m scripts.cleanup_flame_preview --all
```

## 6. Measured Apple M4 CPU E2E Reference (Unverified)

Measured via `apps/web/scripts/flame-qa/check-preview-e2e.mjs` on consented development subject `subject_e50f9ace999f` (`front`, `right_45`, `left_45`, `right_profile`, `FLAME_DEVICE=cpu`):
- `upload_to_ready_ms`: `8364 ms`
- `upload_to_viewer_ms`: `8583 ms`
- `total_backend_ms`: `6729.07 ms` (`model_init_ms`: `336.90 ms`, `multiview_fit_ms`: `1553.22 ms`, `texture_ms`: `2899.59 ms`, `export_ms`: `763.78 ms`)
- `photo_fraction`: `65.19%` (`507225 / 778128` occupied texels; remaining `34.81%` neutral gray unobserved)
- `shape_norm`: `11.49` (person-conditioned; `0` collapsed/inverted faces, `0` invalid normals)
- Console errors: `0`; remote requests: `0`; leftover input files: `0`.

These are Apple M4 CPU measurements on an unverified mapping; they are **not** RTX 5070 CUDA measurements or anatomical/likeness acceptance.
