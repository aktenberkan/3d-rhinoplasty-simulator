# Project architecture

Photo → personal textured editable 3D head → nose deformation → GLB/JSON. Specs: `docs/hackathon-plan/`. Ownership: see `README.md` (Person 1 API/geometry, Person 2 web, Person 3 AI).

```text
ai/                         Person 3 — reconstruction pipeline (runs in ~/workspace/rhino-ai/.venv)
  faceverse_adapter.py      upstream FaceVerse V4 import, MediaPipe landmarks, single-photo fit (ViewFit)
  texture_projection.py     UV texel map (cached), per-texel photo projection + z-buffer + per-view landmark-hull face mask, colour balance, smooth fill (extend_fill_px); torch/CUDA path for the per-texel work (RHINO_TEXTURE_GPU=0: NumPy reference)
  view_validation.py        per-view checks (one face, blur, face size, yaw range per role), coeff layout from upstream split_coeffs
  segmentation.py           EXPERIMENTAL Selfie Multiclass face-skin weight for texture (RHINO_TEXTURE_SEGMENTATION, default off)
  multiview.py              EXPERIMENTAL identity fusion (RHINO_MULTIVIEW_FUSION, default off), landmark NME/refit tools
  multiview_fit.py          EXPERIMENTAL joint shape fit: shared id+exp vs all views' landmarks (RHINO_GEOMETRY_FIT=multiview, default off)
  profile_fit.py            profile-photo silhouette: leading edge, align (yaw bounded ±8° in both stages), frozen scoring grids, ProfileLoss
  profile_refinement.py     regularised five-basis nose depth correction from one profile, ≤1.5 mm default; fixed-placement scoring and triangle safety
  head_fit.py               EXPERIMENTAL scalp/hair volume: non-face vertices moved along normals to head silhouettes (RHINO_HEAD_FIT=silhouette)
  mesh_export.py            single-primitive GLB (head + eyes, one atlas), frame conversion, UV-seam split
  nose_masks.py             five smooth tool masks, subnasale pivot, width_pairs from FaceVerse symm, centerline snap
  reconstruct.py            FaceVerseAdapter.reconstruct_subject() -> {'model','artifacts'}; RHINO_PIPELINE=flame delegates to flame_reconstruct
  flame_assets.py           FLAME 2023 Open topology: UVs, region masks, exact mirror map, nose landmark vertices, fvd-like dict for nose_masks
  flame_tracking.py         Pixel3DMM multi-view FLAME fit via a long-lived worker (own venv), per-view projection to photo px, ViewCamera per view
  pixel3dmm_worker.py       runs IN the Pixel3DMM venv: crop, face parsing, normal/UV nets, tracker kept loaded; JSON lines over stdin/stdout
  flame_reconstruct.py      EXPERIMENTAL FLAME pipeline: checks -> tracking -> skin-only photo texture -> GLB/masks -> hair shell (hair.glb)
  hair_shell.py             hair as a separate mesh: FLAME scalp patch fitted to head+hair outlines, hair-pixel texture, alpha hairline
  nose_prior.py             learned three-view nose-depth prior (5 depth bases, ridge on the fit's own nose profile); model numbers in ai/nose_prior.json; trained by scripts/train_nose_prior.py
  nose_projection.py        side-view nose calibration: 90° projection ratio + tip_projection_mm bisection towards the photo average (RHINO_NOSE_PROJ_ALPHA, default 0 = off)
  detail_fit.py             REJECTED experiment (not wired): per-vertex refine to Pixel3DMM normal maps; worsened held-out nose gap, kept for reference
  landmarks.py              MediaPipe Face Landmarker wrapper (478 points + yaw); profile_box from face-skin segmentation
  HANDOFF.md                Person 3 -> Team Lead handoff: injection, artifacts, timings, open issues
  quality.py                CPU turntable renders for QA
  env_check.py              CUDA/sm_120/matmul check
  inspect_faceverse_model.py  dump of faceverse_v4_2.npy structure
apps/web/                   Person 2 — React/Three.js studio; src/three/softTissue.ts = optional skin follow-through around nose edits (check: npm run check:soft-tissue); src/three/bonusTools.ts = the six bonus tools as preview deformations on the contract masks (check: npm run check:bonus-tools)
services/api/               Person 1 — FastAPI app, job queue, adapter seam (adapter.py), result validator (results.py; optional hair_glb artifact); form field hair_mesh; compose_ai starts the Pixel3DMM worker when RHINO_PIPELINE=flame
geometry/                   Person 1 — RegionMasks binding (nose_regions.py), deformation (deform.py), GLB loader/export (export.py)
shared/contracts/           model.schema.json, changes.schema.json
scripts/benchmark_inference.py  run the adapter on 3 photos, backend validate_result, QA render
scripts/multiview_fusion_experiment.py  front-only vs fused identity: landmark NME (in-sample, held-out), shape change, renders
scripts/verify_ai_output.py  26 integration checks on a real adapter output dir (GLB, hashes, masks, pairs vs symm, defaults)
scripts/texture_mask_comparison.py  QA: no mask vs landmark hull vs hull+segmentation on the same fits
scripts/eval_geometry_fit.py  held-out face/nose metrics on a multi-view set: leave-one-45-out landmark NME, unseen-profile line gap
scripts/eval_flame.py     FLAME held-out profile gap (whole line + nose band) and tracking time on the London set
scripts/train_nose_prior.py  London nose prior: extract (teacher fits to real profiles), subject-disjoint K-fold CV, fit -> ai/nose_prior.json; private outputs in outputs/nose-prior/
scripts/eval_profile_batch.py  locked 8 development / 12 test subject protocol, left-profile fit/right-profile control, private overlays + JSON
tests/test_ai_profile_refinement.py  synthetic depth recovery, unchanged width/support, geometry safety, missing-profile fallbacks
scripts/eval_head_fit.py  held-out head/hair outline (IoU, chamfer) on an unseen profile: bald base vs head fit
requirements-ai.txt         AI venv pins (torch cu128, mediapipe, opencv, trimesh, scipy) layered on the API/dev locks
tests/test_ai_reconstruct_smoke.py  AI smoke test (skips without weights): contract, coeff layout vs upstream, wrong-slot rejection, fusion flag
tests/test_ai_segmentation.py  segmentation weight, label order, missing model, hull+seg combination (no GPU)
tests/test_ai_flame.py      FLAME assets (mirror, landmarks, UV, masks), crop mapping, hair region (CPU); opt-in GPU adapter test
tests/test_ai_geometry_fit.py  profile alignment/loss on synthetic profiles, head-fit weights, masks, raster union (CPU)
tests/test_ai_texture_and_views.py  deterministic face-mask / view-check unit tests (no weights)
models/cache/               generated UV texel map cache (gitignored)
outputs/                    generated meshes (gitignored)
docs/licenses.md            third-party licence/weights register (incl. Pixel3DMM, FLAME 2023 Open)
tools/pixel3dmm/            out-of-repo Pixel3DMM setup for RHINO_PIPELINE=flame: setup.sh, env.sh, local upstream patch, README
```

External (not in git): `~/workspace/rhino-ai/FaceVerse_v4` (upstream @19c67cc, Linux Sim3DR build, `data/` weights), `~/workspace/rhino-ai/models/selfie_multiclass/` (experimental segmenter) and `~/workspace/rhino-ai/.venv` (Py 3.9, torch 2.7.1+cu128). Override with `FACEVERSE_V4_DIR` / `RHINO_SEGMENTER_MODEL`.

## Key flows and conventions

- Photo → MediaPipe 478 lms → square bbox → FaceVerse ResNet50 (621 coeffs) → 19546-vertex mesh; head = first 13916 vertices.
- GLB = one primitive: head 0..13915 (== FaceVerse order), 29 seam copies, left eye, right eye (`vertex_segments` in metadata).
- Export frame RH_Y_UP_Z_FORWARD = FaceVerse `(x, -y, -z)`; units uncalibrated (`mm_estimated`).
- Texture is baked from photos into FaceVerse's UV; only samples inside each photo's MediaPipe landmark hull count; non-photo texels flagged in `texture_generated_mask.png`.
- Views are validated before use (`ViewValidationError` for required views; never auto-swapped).
