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
- Optional MediaPipe SelfieMulticlass segmenter (`hybrid_fullhead` texture mode): `/tmp/flame2023-private/models/selfie_multiclass_256x256.tflite`  
  SHA-256: `c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0`
- Unverified candidate surface mapping: `/tmp/flame2023-private/nose-review/mapping.preview_dense.unverified.v1.json` (auto-reproduced deterministically via `scripts/build_dense_preview_mapping.py` after FLAME checksum verification, or 13-point diagnostic baseline `/tmp/flame2023-private/nose-review/mapping.unverified.v1.json`)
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

## 4. Preview Feature Flags & Honest Limitations

- `FLAME_PREVIEW_TEXTURE_MODE` (`face_only` | `hybrid_fullhead` | `auto`):
  - `face_only` keeps the MediaPipe face-tessellation-only mask (`ears/scalp/neck = 0`, neutral gray outside facial skin).
  - `hybrid_fullhead` requires the verified `selfie_multiclass_256x256.tflite` binary (fails clearly if missing or SHA-256 fails), preserves the high-resolution face-tessellation mask on `face`, gates `scalp` (`hair`), `neck` (`body-skin`), and `ears` (`body-skin`/`face-skin` ROI + visibility), and strictly rejects `background`, `clothes`, and `others` (accessories).
  - `auto` uses `hybrid_fullhead` when the valid model exists and explicitly records `texture_fallback_reason="segmenter_model_missing"` when missing (still fails on SHA-256 mismatch).
- `FLAME_PREVIEW_CAMERA_MODEL` (`weak_perspective` default | `pinhole_fixed_f115` isolated experimental fixed portrait pinhole option).
- `FLAME_PREVIEW_STAGED_NASAL_REFINE` (`0` default | `1` optional constrained nasal-only second-stage refinement).
- **Important visual notes:** Painting segmented hair onto the FLAME cranial scalp mesh is a **2D texture approximation only** and does not reconstruct 3D hairstyle geometry. `SelfieMulticlass` has **no dedicated ear class**; unobserved or grazing ear/crown texels remain honest neutral gray (`128`).

## 5. Personal Photo Guidance & Privacy

- Upload **required**: `front` (0°), `right_45` (+45°), `left_45` (-45°).
- Upload **optional**: `right_profile`, `left_profile`.
- **Profile capture tip:** True 90° right profiles frequently miss automated landmark detectors; if capturing `right_profile`, aim for a **right-oblique angle around 70–80°** with good resolution, the **same camera/lens/distance**, and a **neutral expression**.
- Large images (up to 8192 px) are automatically resized proportionally to a max side of `1600` px while preserving exact aspect ratio (portrait, square, or landscape).
- Duplicate photos across views, missing/multiple faces, extreme blur, under/over-exposure, or wrong yaw angles on required views return explicit Turkish guidance without guessing or swapping views.
- Optional profiles that fail detection or angle checks are logged in `skipped_views` and `profile_views_skipped` cleanly without fabricating unseen profile landmarks or failing the required triplet.
- All processing runs locally on your Mac. No image leaves loopback. Uploaded temporary inputs and failed job directories are automatically deleted on completion/failure.

## 6. Local Cleanup Command

List or delete successful private preview job outputs under `/tmp/flame2023-private/preview-runtime`:

```bash
/tmp/rhino-flame-native/bin/python -m scripts.cleanup_flame_preview --list
/tmp/rhino-flame-native/bin/python -m scripts.cleanup_flame_preview --job-id <job_id>
/tmp/rhino-flame-native/bin/python -m scripts.cleanup_flame_preview --all
```

## 7. Measured Apple M4 CPU E2E Reference (Unverified)

Measured via `apps/web/scripts/flame-qa/check-preview-e2e.mjs` on consented development subject `subject_e50f9ace999f` (`front`, `right_45`, `left_45`, `right_profile`, `FLAME_DEVICE=cpu`):
- `upload_to_ready_ms`: `8364 ms`
- `upload_to_viewer_ms`: `8583 ms`
- `total_backend_ms`: `6729.07 ms` (`model_init_ms`: `336.90 ms`, `multiview_fit_ms`: `1553.22 ms`, `texture_ms`: `2899.59 ms`, `export_ms`: `763.78 ms`)
- `photo_fraction`: `65.19%` (`507225 / 778128` occupied texels; remaining `34.81%` neutral gray unobserved)
- `shape_norm`: `11.49` (person-conditioned; `0` collapsed/inverted faces, `0` invalid normals)
- Console errors: `0`; remote requests: `0`; leftover input files: `0`.

These are Apple M4 CPU measurements on an unverified mapping; they are **not** RTX 5070 CUDA measurements or anatomical/likeness acceptance.
