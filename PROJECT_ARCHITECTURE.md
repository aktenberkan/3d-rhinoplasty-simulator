# Project architecture

Photo → personal textured editable 3D head → nose deformation → GLB/JSON. Specs: `docs/hackathon-plan/`. Ownership: see `README.md` (Person 1 API/geometry, Person 2 web, Person 3 AI).

```text
ai/                         Person 3 — reconstruction pipeline (runs in ~/workspace/rhino-ai/.venv)
  faceverse_adapter.py      upstream FaceVerse V4 import, MediaPipe landmarks, single-photo fit (ViewFit)
  texture_projection.py     UV texel map (cached), per-texel photo projection + z-buffer + per-view landmark-hull face mask, colour balance, fill
  view_validation.py        per-view checks (one face, blur, face size, yaw range per role), coeff layout from upstream split_coeffs
  segmentation.py           EXPERIMENTAL Selfie Multiclass face-skin weight for texture (RHINO_TEXTURE_SEGMENTATION, default off)
  multiview.py              EXPERIMENTAL identity fusion (RHINO_MULTIVIEW_FUSION, default off), landmark NME/refit tools
  mesh_export.py            single-primitive GLB (head + eyes, one atlas), frame conversion, UV-seam split
  nose_masks.py             five smooth tool masks, subnasale pivot, width_pairs from FaceVerse symm, centerline snap
  reconstruct.py            FaceVerseAdapter.reconstruct_subject() -> {'model','artifacts'} (backend contract)
  HANDOFF.md                Person 3 -> Team Lead handoff: injection, artifacts, timings, open issues
  quality.py                CPU turntable renders for QA
  env_check.py              CUDA/sm_120/matmul check
  inspect_faceverse_model.py  dump of faceverse_v4_2.npy structure
apps/web/                   Person 2 — React/Three.js (empty scaffold)
services/api/               Person 1 — FastAPI app, job queue, adapter seam (adapter.py), result validator (results.py)
geometry/                   Person 1 — RegionMasks binding (nose_regions.py), deformation (deform.py), GLB loader/export (export.py)
shared/contracts/           model.schema.json, changes.schema.json
scripts/benchmark_inference.py  run the adapter on 3 photos, backend validate_result, QA render
scripts/multiview_fusion_experiment.py  front-only vs fused identity: landmark NME (in-sample, held-out), shape change, renders
scripts/verify_ai_output.py  26 integration checks on a real adapter output dir (GLB, hashes, masks, pairs vs symm, defaults)
scripts/texture_mask_comparison.py  QA: no mask vs landmark hull vs hull+segmentation on the same fits
requirements-ai.txt         AI venv pins (torch cu128, mediapipe, opencv, trimesh, scipy) layered on the API/dev locks
tests/test_ai_reconstruct_smoke.py  AI smoke test (skips without weights): contract, coeff layout vs upstream, wrong-slot rejection, fusion flag
tests/test_ai_segmentation.py  segmentation weight, label order, missing model, hull+seg combination (no GPU)
tests/test_ai_texture_and_views.py  deterministic face-mask / view-check unit tests (no weights)
models/cache/               generated UV texel map cache (gitignored)
outputs/                    generated meshes (gitignored)
docs/licenses.md            third-party licence/weights register
```

External (not in git): `~/workspace/rhino-ai/FaceVerse_v4` (upstream @19c67cc, Linux Sim3DR build, `data/` weights), `~/workspace/rhino-ai/models/selfie_multiclass/` (experimental segmenter) and `~/workspace/rhino-ai/.venv` (Py 3.9, torch 2.7.1+cu128). Override with `FACEVERSE_V4_DIR` / `RHINO_SEGMENTER_MODEL`.

## Key flows and conventions

- Photo → MediaPipe 478 lms → square bbox → FaceVerse ResNet50 (621 coeffs) → 19546-vertex mesh; head = first 13916 vertices.
- GLB = one primitive: head 0..13915 (== FaceVerse order), 29 seam copies, left eye, right eye (`vertex_segments` in metadata).
- Export frame RH_Y_UP_Z_FORWARD = FaceVerse `(x, -y, -z)`; units uncalibrated (`mm_estimated`).
- Texture is baked from photos into FaceVerse's UV; only samples inside each photo's MediaPipe landmark hull count; non-photo texels flagged in `texture_generated_mask.png`.
- Views are validated before use (`ViewValidationError` for required views; never auto-swapped).
