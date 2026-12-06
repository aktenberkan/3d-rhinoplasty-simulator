# FLAME 2023 Open — Local Experimental Real-Photo Preview Guide

This guide covers the **isolated, local-only experimental preview** path for testing personal photos (`front`, `right_45`, `left_45`, plus optional `right_profile`, `left_profile`) through the real FLAME 2023 Open pipeline and inspecting the textured GLB in the React/Three.js viewer.

> **Status:** `EXPERIMENTAL — UNVERIFIED ANATOMICAL MAPPING`  
> `production_allowed=false`, `ground_truth_3d=false`, `likeness_review=pending`, `mm_to_world=null`.

## 1. Strict Isolation from Production

- Production entry point `services.api.compose_ai:app` is **unchanged**: it still requires reviewed anatomical mapping, reviewed ROI/weights, reviewed coordinate/yaw/visibility policies, and refuses unverified assets (`adapter_unavailable`, HTTP 409).
- Preview entry point `services.api.compose_flame_preview:app` lives separately:
  - Refuses to start unless `FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW=1` is set explicitly.
  - Binds loopback only (`127.0.0.1`) and rejects wildcard or non-loopback CORS origins.
  - Emits an unverified GLB contract (`capabilities.editable_mesh=false`, `nose_tools=[]`, `mm_to_world=null`). The experimental UI separately offers six normalized visual controls, Undo/Reset and edited GLB export; these do not enable production capabilities or claim calibrated millimetres.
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

## Capture evidence and offline contour experiments

Preview metadata now distinguishes `not_provided`, `provided_and_accepted`,
`provided_but_skipped`, and `provided_but_rejected`. `source_views` remains the
accepted fitting set for compatibility; `provided_views`, `not_provided_views`,
`view_states`, and `source_image_manifest` preserve the upload/evidence distinction.
Only an accepted profile-slot observation with measured absolute yaw 70–80° plus
all three accepted core photos reaches `nose_profile_supported`; this tier is still
unverified 2D evidence and never enables anatomical editing. All camera orbits are
labelled as inferred render views. Posterior geometry remains unobserved.

Video is unsupported in this preview: the UI rejects it and the adapter fails
explicitly before loading models instead of accepting an unused contribution.
Capture guidance is available in Turkish and English in the upload flow. HEIC
must be exported locally to JPEG before uploading; original JPEG EXIF is retained
in private metadata. Orientation is applied once; the oriented-to-working resize
matrix and inverse are recorded independently for each rounded dimension.

Texture color is sampled from the original oriented RGB files, using the resize
pixel-center transform. Visibility and semantic masks remain in the working frame,
so original-resolution color does not require a full-resolution rasterization buffer.
Diagnostic capture additionally exports private observed/neutral, dominant-source,
conflict, and surface-region atlas maps with a legend. No source selection gate is
relaxed. The face-focus control changes camera distance only; full-head inspection
and the neutral-unobserved legend remain available.

Offline experiment commands (outputs must be outside Git):

```bash
/tmp/rhino-flame-native/bin/python -m scripts.evaluate_flame_personal \
  --sources /tmp/flame2023-private/source_paths.private.json \
  --output /tmp/flame2023-private/new-evaluation
/tmp/rhino-flame-native/bin/python -m scripts.annotate_flame_profile \
  --image /absolute/private/profile.jpeg \
  --output /tmp/flame2023-private/new-profile-annotation
```

The source JSON maps role names to local files. Evaluation uses one dense scoring
map across the 13-point, uniform 51-point and robust 51-point fits. With at least four
accepted views it refits training identity and aligns only nuisance parameters for
the held-out photo; identity and observations are detached/frozen during alignment.
This measures cross-view 2D consistency, not anatomical accuracy.

The annotation page runs offline with network connections disabled and binds saved
clicks to the source hash, working dimensions and coordinate frame. The tested
point-to-polyline contour loss is an experimental primitive only: it does not infer
a mesh's apparent contour and is not wired into production or preview fitting.
Reliable named annotations, visible surface correspondences and held-out evaluation
are still prerequisites for silhouette/local-offset experiments. No local nasal
residual or new anatomical ROI is enabled by this work.

Evaluation audit: held-out nuisance alignment now uses the same dense mapping and
binary visibility in every variant, instead of each training variant's mapping and
weights. Primary profile scores use that view's face-crop width at |yaw| ≥55°;
front/oblique scores use local IOD. The former IOD scores are retained separately
for comparison. Alignment retains local IOD with a local crop-width fallback and
never borrows another view's scale. Each fold saves its frozen identity/nuisance
parameters, residual overlay and clay render at the estimated source camera.

The evaluator pins weak perspective and disables staged nasal refinement explicitly,
records mapping hashes/weighting/configuration, and refuses an existing destination
to preserve baselines. Preview-only constructor policies `uniform` and
`midpoint_robust_uniform` are explicit experiments; the robust default is unchanged.
The studio evidence disclosure shows measured yaw, observation counts and sharpness,
with the template-visibility limitation stated separately from detector confidence.

A failed required-view validation now carries redacted `preview_view_states` in the
local preview error only. It distinguishes a rejected input, absent profiles and
remaining photos not evaluated because the request was rejected. These payloads
contain no image bytes, hashes or landmark arrays. Production keeps the original
error fields; negative tests cover this boundary. The upload page displays the
capture-specific correction hint while preserving the selected photos for retry.

Final neutral-capture holdout policy: only rigid root head rotation and weak camera
scale/translation are optimized on the held-out photo. Identity, expression and
articulated jaw/neck/gaze are fixed. The earlier free-nuisance replay produced open
mouths on neutral sources and is retained only as a superseded diagnostic; it is
not acceptance evidence. This policy changes offline evaluation, not global preview
fitting or production.
# Private London development / validation protocol

The existing London v5 archive, manifest and observation cache are read-only inputs.
Keep all outputs outside Git. `scripts/benchmark_london_protocol.py` evaluates a
shared identity with leave-one-usable-view-out folds. It reports detection,
quality acceptance and fitting eligibility separately for each of the five roles.
The 13-point, robust 51-point and constrained regional nasal PCA candidates use
the same identities, accepted roles, camera policy and dense held-out mapping.
Held-out alignment freezes identity, expression, jaw, neck and gaze; only root
rotation and weak camera change. These are 2D consistency scores, not scan truth.

```sh
PYTHONPATH=. python scripts/benchmark_london_protocol.py \
  --manifest /private/path/manifest.json --cache /private/path/existing-cache \
  --split development --output /private/path/new-development-run
```

Programmatic `run` also accepts named candidate configuration overrides and a
development-only manual annotation directory. `london_annotation_panel.py` creates
an offline development-only panel using the actual mapping names. Annotations
bind original image SHA-256, dimensions, visible points and reviewer status;
agent annotations remain unverified. Explicit visible nasion/chin anchors can
provide a profile image-plane normalizer without inventing a hidden eye corner.

`probe_london_profiles.py` writes derived observations to a fresh private cache.
`probe_london_detector_stage.py` compares the detector already embedded inside
the verified task with combined landmark output. Confidence overrides are
explicit experiment arguments; the production/default threshold remains 0.5.
Mirrored detections are diagnostic only until landmark permutation is validated.

Freeze a selection plan before validation. `ai.flame2023.london_selection.select`
requires all 62 development and 20 validation identities, paired common folds,
configuration/source bindings, integrity checks, bounded non-nasal regression
and paired subject-bootstrap evidence. The private selection report includes
per-subject regressions and the exact selected configuration. The lower shape
prior candidate is an explicit experimental setting (`FLAME_FIT_CONFIG` with
`shape_prior: 0.0001`); it does not silently change preview defaults.

Locked-test access has no CLI switch. Only `consume_locked_once` can issue its
in-memory permit after rechecking the frozen selection, input hashes and fitting
source hashes. It creates an exclusive receipt; never delete, overwrite or bypass
that receipt to retry. Pass the same permit into the one final geometry run and
texture evaluation. A failure after issuance must be reported, not reset.

`benchmark_london_texture.py` compares face and hybrid masks on fixed stored
geometry/cameras. Its `--geometry-candidate` names the stored fit; both mask modes
retain identical blending settings. Coverage/conflicts are appearance evidence,
not geometric accuracy. `report_london_acceptance.py PRIVATE_RUN_ROOT` assembles
the completed partition results, pose diagnostics and private visuals without
opening photos/cache or refitting. Keep Berkan's personal evaluation separate:
London performance never proves personal likeness. No commit/push is authorized
until Berkan reviews the complete private report.

## Connected UV atlas and final local delivery

The experimental preview now uses `xatlas==0.0.11`, pinned in the isolated FLAME
requirements. Both [the Python binding](https://github.com/mworchel/xatlas-python)
and [xatlas](https://github.com/jpcy/xatlas) are MIT licensed. The installed macOS
arm64 CPython 3.11 wheel has no runtime network requirement. No photographs are
sent to an unwrap service. Install the isolated requirements before starting the
preview; the production composition remains separate.

The unwrap starts from the shared FLAME template. Its source-vertex remap is
explicit, and original face order/winding must survive exactly. A numerical
1000× scale is applied only to the unwrap input to avoid xatlas treating tiny
valid FLAME triangles as degenerate; exported geometry is never scaled or welded.
Packing fits isotropically into the requested square atlas (2048 by default).
Private output includes chart layout, seam/density metrics and the original
vertex mapping. Automatic seams follow curvature; anatomical seam placement is
not guaranteed. Linear filtering uses gutter-only dilation: surface texels must
never be overwritten by a neighboring face's padding.

Photographic baking estimates bounded CIELAB exposure/white-balance offsets from
reliable overlapping face samples, then blends continuously by visibility, angle
and semantic confidence. Completed texture preserves every accepted observed
texel exactly. Unseen skin/scalp transitions diffuse over shared geometry, and
unseen hair has explicitly synthetic directional 2D appearance. Four-class
provenance remains separate from the seven-class coverage diagnostic. Percentages
are occupied-atlas counts and change when chart allocation changes; they do not
measure likeness or clinical accuracy.

After the established contour fit, a small identity-only stage freezes cameras,
pose, jaw and expression. Its candidate is accepted only if non-nasal landmark
error improves, contour error stays within 3%, maximum canonical nasal drift is
at most 0.001 of the nasal span, and maximum projected nasal drift stays within
0.25 working-image pixels. Otherwise the accepted baseline is retained and the
rejection is recorded. Identity coefficient norm is not a likeness score.

The export modal offers the unchanged observed GLB and a completed-texture
baseline GLB. Edited GLB export embeds the selected observed/completed texture;
it reopens the result and checks geometry, UVs, normals and material pixels.
Modification JSON identifies normalized preview units with `mm_to_world=null`.
All six edit values start at zero. Completion changes texture only, never geometry.

Build a private visual pack from explicit existing run directories:

```bash
PYTHONPATH=. /tmp/rhino-flame-native/bin/python scripts/build_connected_uv_acceptance.py \
  --baseline /absolute/private/baseline-run \
  --final /absolute/private/final-run \
  --output /absolute/private/new-acceptance-pack
```

The builder independently checks UV triangle intersections, embedded 2K payloads,
geometry/provenance invariants and renders six matching views. True profiles and
posterior remain inferred when no matching photographs were accepted. For local
Chrome installations with unstable headless graphics, run the existing real-photo
E2E command with `FLAME_QA_HEADED=1`; screenshots and exported mesh checks still
use the real API and Three.js viewer. `FLAME_QA_SOFTWARE_GL=1` is an optional
diagnostic renderer, not a substitute for visual review. No locked-set rerun is
needed or authorized by this delivery workflow.
