# FLAME 2023 Open runbook and GPU handoff

The new default dedicated API is `services.api.compose_ai:app`. It uses only FLAME
2023 Open and refuses unreviewed mapping/ROI/view conventions. The default generic
`services.api.main:app` remains unavailable until injection. The preserved FaceVerse
entry point is `services.api.compose_faceverse_legacy:app`, explicitly legacy with
checkpoint licensing unresolved; it is not a fallback.

## Verified asset and separate environment

Keep all model/data/private artifacts outside every Git checkout. The official
local `flame2023_Open.pkl` SHA256 is
`e75a0990728ba038c7da2a420ae4396f7ddd7781366c13026066c5b24f127623`.
Only these audited bytes are currently accepted. Source https://flame.is.tue.mpg.de/;
download through the official portal, never a mirror. New publisher assets require
a new provenance audit rather than changing `FLAME_MODEL_PATH` to another version.

Python 3.11.18, Torch 2.7.1, NumPy 1.26.4, SciPy 1.13.1 and MediaPipe 0.10.32 are the
current native ARM64 tested stack. `requirements-flame-macos.txt` is the complete tested Mac QA
snapshot (including dev tools, excluding PDF/JAX packages). It is not a CUDA lock. A fresh local environment:

```bash
uv venv --python 3.11.18 /private/tmp/rhino-flame-clean
uv pip install --python /private/tmp/rhino-flame-clean/bin/python -r requirements-flame-macos.txt
export FLAME_MODEL_PATH="$HOME/Models/FLAME2023/flame2023_Open.pkl"
/private/tmp/rhino-flame-clean/bin/python -m scripts.inspect_flame2023_open
/private/tmp/rhino-flame-clean/bin/python -m pytest -q
```

Use `FLAME_DEVICE=cpu` for this small landmark workload on the M4; measured CPU
optimization was faster than MPS. `mps` is supported and was tested with actual
model forward/backward and real-photo fitting. The Codex filesystem sandbox can
hide MPS/MediaPipe's macOS graphics service; run the local developer command in a
normal terminal if it reports unavailable. The detector uses CPU/XNNPACK. A fresh `/tmp/rhino-flame-native` environment with
58 packages passes `uv pip check`, the full test suite and actual local image
inference. The earlier 0.10.20 universal wheel's metadata issue is resolved by the
separate 0.10.32 native ARM64 wheel; no vendor wheel metadata was patched.

Official Face Landmarker float16/1 bundle:
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
SHA256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`.
Download only this model to a private model directory. No images are sent remotely.

## Reviewer workflow (Berkan / Team Lead)

Current private package: `/tmp/flame2023-private/nose-review/index.html` and
`surface_picker.html`. The original `/tmp/flame2023-private/template/surface_picker.html`
is updated to the same candidate panel. Six separate point sheets, six-view ROI
sheet, exact model hash, candidate vertex coordinates, geodesic regions and mutual
nearest-reflection *hypotheses* are present. None are approved anatomy or verified
mirror topology. `surface-picks.unverified.v1.json` contains private render-pixel
picks. Regenerate without committing annotations:

```bash
python -m scripts.flame_nose_mapping_qa --surface-picks /private/review/surface-picks.unverified.v1.json \
  --output /private/review/nose
python -m scripts.london_annotation_panel /private/data/london/manifest.json \
  --subject <anonymous-subject-id> --output /private/review/manual-2d.html
```

The picker supports surface point correction, IDs/coordinates, six views and versioned
JSON export. Approval is an explicit reviewer action. The manual 2D panel supports
23 points (16 nasal + 7 face anchors) and visible=false-by-default observations on all five photos, including
profiles the detector misses. Do not mark hidden points visible or treat a view-dependent
contour point as a fixed surface landmark. Keep detector IDs and FLAME vertices separate.

Generic shared-identity fitting is the production default. No reviewed
C holdout gain has been established; enable `FLAME_ENABLE_NOSE_AWARE=1` only after reviewed
holdout gain is documented (`nose_refinement_reviewed=true` in the approved mapping).
`FLAME_FIT_CONFIG` is a JSON object of `FitConfig` fields; its snapshot is exported.

Production correspondence document requires: `model_sha256`, `protocol_version`,
`reviewer`, `review_status=approved`; each point has `name`, `face_index`, a nonnegative
three-component `barycentric` summing to one, `detector_index`, `region=face|nose` and
approved per-point review. It must include six named nasal points plus stable face
anchors. After the actual photo overlays and frame are reviewed, add
`coordinate_frame_reviewed=true`, `view_policy_reviewed=true`, explicit
`flame_yaw_sign`/`detector_yaw_sign` (±1), and `visibility_by_role`: one reviewed weight
per mapped point for each accepted role. Do not approve these fields by editing a
status string without reviewing the evidence. The surface picker intentionally does
not automatically approve camera signs or visibility.

The separate reviewed ROI document requires the model hash, protocol/reviewer/status,
`weights_sha256` of the private five-array NPZ, `landmark_vertices` for the six names,
`centerline_x` and reviewed `width_pairs` (+X,−X). NPZ keys are `dorsal_hump`, `tip`,
`alar_left`, `alar_right`, `bridge`. Indices refer to original FLAME order. Candidate
geodesic ROIs overlap and approximate mirror pairs are **not** ready masks. The private
candidate compiler below makes smooth, disjoint supports and checks reflected oriented
faces in the active vertex stars. Review side support, fixed subnasale/alar anchors,
centerline convention and exact pair coverage separately. Numeric consistency does not
approve anatomy. The binder rejects invalid support, seam multiplicity mismatch and
an explicit `production_allowed=false`, including a document whose status was changed.

Optional `width_fixed_vertices` is an integer list in original FLAME order. These
reviewed midline hypotheses keep their existing X coordinates during width edits;
projection/rotation can still affect them. Their coordinates are never flattened.
Indices must be unique, in range and disjoint from pairs; all seam copies are expanded
before binding. Omitting the field preserves the previous contract. Each width tool
must still have active paired lateral vertices before the API can advertise it.

Generate review candidates and official-template engineering QA privately:

```bash
python -m scripts.compile_flame_regions \
  --mapping /tmp/flame2023-private/nose-review/mapping.unverified.v1.json \
  --raw-weights /tmp/flame2023-private/nose-review/roi.unverified.v1.npz \
  --output /tmp/flame2023-private/nose-review/compiled-v2
python -m scripts.flame_region_tools_qa \
  --mapping /tmp/flame2023-private/nose-review/mapping.unverified.v1.json \
  --raw-weights /tmp/flame2023-private/nose-review/roi.unverified.v1.npz \
  --output /tmp/flame2023-private/nose-review/tools-v2
```

Both scripts reject Git output directories. The compiler emits `unverified` regardless
of point mapping status; Berkan must review the resulting ROI and mirror hypotheses
independently. Its source mapping/weights/model hashes and code provenance are saved.
The QA report tests positive nominal value 1 for five distance tools and 2° rotation,
using a **test-only** scale of 0.001 times template height. It is not calibrated mm,
full slider-range acceptance, personal likeness evidence or production activation.
The QA index links the six-point surface picker and individual five-angle-plus-underside
sheets; colored ROI and tool renders stay outside Git.

UV seam copies are deterministic per-triangle charts (29928 exported vertices for
9976 original faces). Geometric source indices remain explicit. Export/reload occurs
before any binding. Masks and landmark indices are expanded to exact final buffers;
there is no post-binding remeshing. The original 5023-vertex model is not relabelled
as a different FLAME topology. Texture packing is a reference baseline, not an optimal
atlas: unobserved regions stay neutral gray and coverage is reported. Raster visibility
models self-occlusion, not arbitrary external occluders. Inspect seams, nostrils,
hair/ear boundaries and multiple-view double features before approval.

`mm_to_world` remains null: the local file does not prove coordinate units or personal
absolute scale. The five mm sliders remain disabled by the existing UI guard; degree
rotation can operate once real masks are approved. Calibrated scale and six-tool real
FLAME acceptance are still outstanding, not silently bypassed.

## Real-photo diagnostic / benchmark

```bash
python -m scripts.preprocess_london_face_set /private/data/london/manifest.json \
  --task /private/models/face_landmarker.task --output /private/data/london/qa
python -m scripts.benchmark_flame_london /private/data/london/manifest.json \
  --observations /private/data/london/qa --mapping /private/review/mapping.json \
  --limit 3 --steps 160 --device cpu --texture --output /private/qa/flame-run
```

Only for explicitly labelled private diagnostics, add `--allow-unverified` when
using the unapproved candidate mapping. That bypass exists only in the CLI; the
production adapter has no such option. The A/B/C run uses development identities
and holds out `left_45` by default. A uses front only; B/C use front + right45. They
each receive the same total iteration budget. The separately labelled full-view C
output fits all three required views after scoring. No heldout target enters identity
optimization. Holdout pose/camera are fixed from detector/template initialization,
not optimized against scoring residuals, and are identical across A/B/C. This rough
camera policy confounds geometry/camera error; do not interpret NME as accurate anatomy.
For the specified three-view B/C + profile holdout diagnostic, use `--held-out
right_profile` and repeat `--subject <development-id>` for development subjects
whose profile passes detection and view checks. Do not select subjects by metric
outcome. The detector still misses most profiles, so robust five-view acceptance
requires reviewed manual profile observations. The script refuses wrong-role
observations, split leakage, empty fitting budgets and an existing report directory.
It writes failure evidence even when no subject can be fitted. Private checkpoints
include the shared identity and all per-view expression/pose/camera tensors.

Every new report includes commit/branch/dirty status, a source-content hash, runtime
versions, exact model hash, actual heldout role and separate model-load timing.
Missing measurements remain null; CUDA peak memory is recorded only on CUDA.

### Manual 2D views and optional profile geometry

The v2 panel emits `<subject-id>.nose-2d.v2.json`, protocol `london-nose-face-2d-v2`.
Place real reviewer exports in a private directory. Files bind each view to its exact
JPEG SHA256/dimensions. Hidden points stay excluded. Unmapped contour samples do not
become model correspondences. Changing an observation resets UI review. Do not use
the browser regression's `UI_TEST_NOT_ANATOMY` download as a real annotation.

```bash
node apps/web/scripts/flame-qa/check-panels.mjs /private/review/manual-2d.html
python -m scripts.benchmark_flame_london /private/data/london/manifest.json \
  --observations /private/data/london/qa --mapping /private/review/mapping.json \
  --manual-annotations /private/review/2d --normalizer front_iod --fit-profiles \
  --held-out left_45 --subject <development-id> --steps 160 --device cpu --texture \
  --output /private/qa/profile-manual-run
```

Use `--allow-unverified` only for explicitly labelled private diagnostics. It applies
to both surface and manual observations and never promotes rows to approved. The
production API does not expose this flag. `per_view_iod` remains the benchmark default;
if a manual profile has a hidden eye, its IOD is unavailable rather than fabricated.
`front_iod` is a different explicit 2D normalization policy, not a calibration claim.
Reports record its denominator values and units. Do not pool incompatible policies.

`D_profiles` adds only accepted non-holdout profiles to identity fitting. Separate
full-view output uses all accepted views after scoring. Missing/insufficient profiles
are recorded; four accepted views must not be called five. At least three visible
face anchors are required for a training view; face/nose metrics below three visible
points are null. Reviewer data are still needed for real five-view acceptance.

The camera initializer is centered positive isotropic LS; global image translation
cannot alter estimated scale. The exported neutral identity is guarded by a projected
reference-triangle area ratio >=0.05, a barrier and bounded coefficient backtracking.
`geometry_min_ratio`, `geometry_barrier_weight` and `geometry_backtracking_steps` are
recorded in `FitConfig`. This preserves topology and valid orientation without a
mean-template fallback; global self-intersection and likeness remain separate gates.

## Local experimental real-photo preview

For local private testing with personal photos (`front`, `right_45`, `left_45`, optional
profiles) using the unverified candidate mapping in strict read-only mode, see
`docs/flame-local-preview.md` and run `./scripts/start_flame_preview.sh`. This uses the
isolated `services.api.compose_flame_preview:app` on `127.0.0.1:8001` and never alters
`services.api.compose_ai:app` production gates.

Generate or refresh Berkan's offline review hub (`review_pack.html`, zero external requests):

```bash
python -m scripts.build_flame_review_pack
```

## C / RTX 5070, Windows + WSL2

No SSH/GPU access is currently available. These are commands to run later, not measured
GPU results. Inspect C's versions and create a separate environment; never downgrade
the established FaceVerse environment.

- Target branch: `experiment/flame2023-open-pipeline` (push latest commit before pulling on C's host)
- Official model binary: `flame2023_Open.pkl`, SHA-256 `e75a0990728ba038c7da2a420ae4396f7ddd7781366c13026066c5b24f127623`
- Landmarker bundle: `face_landmarker.task`, SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`

```bash
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
uv venv --python 3.11.18 ~/workspace/rhino-flame-venv
PY=~/workspace/rhino-flame-venv/bin/python
uv pip install --python "$PY" torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$PY" -r requirements-api.txt -r requirements-flame.in pytest==8.4.2 httpx==0.28.1
uv pip check --python "$PY"
export FLAME_MODEL_PATH=/private/models/flame2023_Open.pkl
export FACE_LANDMARKER_PATH=/private/models/face_landmarker.task
"$PY" -m scripts.check_flame_environment
"$PY" -m pytest -q
# Run the identical frozen config/subject set from the Mac benchmark on CUDA:
"$PY" -m scripts.benchmark_flame_london /private/data/london/manifest.json \
  --observations /private/data/london/qa \
  --mapping /private/review/mapping.unverified.v1.json --allow-unverified \
  --limit 3 --steps 180 --device cuda --texture --output /private/qa/flame-cuda-benchmark
# Fresh process for cold run, then repeated subject in the same API/preview process for warm run.
```

Log `nvidia-smi`, GPU/driver, Torch/CUDA versions, exact code commit/model hash, fit
config, cold initialization, warm fitting, texture baking, GLB export, peak RAM/VRAM,
and true upload-to-editable/viewer-ready time into `/private/qa/flame-cuda-benchmark/report.json`.
Do not call a 160/180-step fitter timer an upload-to-editable time.
Use 1 worker and batch size 1 initially; accepted likeness must precede speed claims.

## API + frontend after review

```bash
export FLAME_MODEL_PATH=/private/models/flame2023_Open.pkl
export FACE_LANDMARKER_PATH=/private/models/face_landmarker.task
export FLAME_LANDMARK_MAPPING=/private/review/mapping.approved.v1.json
export FLAME_NOSE_REGIONS=/private/review/regions.approved.v1.json
export FLAME_NOSE_WEIGHTS=/private/review/weights.approved.v1.npz
export FLAME_DEVICE=cpu  # cuda on the tested NVIDIA host
export NOSE_RUNTIME_ROOT=/private/runtime/inputs
export NOSE_OUTPUTS_ROOT=/private/runtime/outputs
export NOSE_ALLOWED_ORIGINS=http://localhost:5173
python -m uvicorn services.api.compose_ai:app --host 127.0.0.1 --port 8000 --workers 1
# In apps/web, use VITE_API_MODE=api and VITE_API_BASE=http://localhost:8000:
npm ci
npm run dev
```

`/health` says adapter_configured only; it is not a license/mapping/inference acceptance
certificate. Missing reviewed assets produce `adapter_unavailable`; rejected required
views produce `invalid_view`; invalid fit/export produces redacted `reconstruction_failed`.
Inputs and failed output dirs are cleaned. Successful output retention remains the
operator's responsibility; delete event participant data after the event. Do not upload
faces/models/previews to GitHub. Legacy/mock results are never substituted in API mode.

Final acceptance still requires Berkan's correspondence/ROI review, real FLAME six-tool
validation with a justified scale, photo/likeness review, profile/manual holdout evidence,
a clean-environment real API→viewer job and C's RTX 5070 cold/warm/end-to-end run.


## Private browser inspection of an existing GLB

Use the actual product GLB parser, HeadViewer and exporter without creating a fake
API result or bypassing anatomical review:

```bash
cd apps/web
npm run check:normals
node scripts/flame-qa/check-glb.mjs \
  /private/photo-fit_UNVERIFIED.glb /private/new-browser-report london_2d_fit_unverified
```

For a model-only smoke test use `official_template_unverified` as the final argument.
Chrome must be installed. Output must be a new directory outside any Git checkout;
symlink-resolved ancestors are checked before creating it. Only loopback requests are
allowed and API calls are blocked. The test starts and closes its own Vite/Chrome
instances. It captures 12 six-view texture/clay screenshots plus two **unchanged**
comparison screenshots, verifies zero-edit/reset canvas pixels, reexports the baseline
and checks positions/faces/UV/texture/material and unchanged normals. The embedded
1600² photo texture remains local. This is an inspection of a previously generated
fit, not upload-to-editable timing, clinical scale or likeness acceptance.

Successful private run:
`/tmp/flame2023-private/browser-photo-fit-normal-fix-v1/index.html`.
The source is the earlier four-view London development fit; it is still unverified,
with visible eye/texture misalignment. A successful browser roundtrip does not approve
that reconstruction or activate candidate ROI masks.


## Texel-center UV charts and isolated texture filtering

Current atlas v2 uses glTF texel centers `(pixel + 0.5) / atlas_size`, not pixel positions
normalized by `size - 1`. CPU texture inspection samples at `uv * size - 0.5`, matching
glTF LINEAR filtering. All padding pixels use the nearest occupied texel in the same
reserved chart tile. Padding is excluded from photo coverage; unseen occupied texels
remain gray. Export explicitly sets LINEAR min/mag sampling and CLAMP_TO_EDGE. Atlas-wide
mipmaps are disabled for independent triangle charts because coarse levels combine
unrelated tiles. This baseline trades mipmap antialiasing for chart isolation; fine
features can still alias at very small viewing sizes. A future efficient unwrap should
use a separate validated filtering policy.

The GLB exporter and browser roundtrip check sampling/wrap properties as well as actual
texture pixels. The existing JSON model schema is unchanged; sampling provenance lives
in reconstruction texture metadata. Original FLAME indices and mesh hashes do not
change when UV coordinates/padding are regenerated, but the complete GLB hash does.
Do not reinterpret old atlas metadata as v2 or rewrite historical reports.

Reproduce a texture-only comparison from a stored development checkpoint:

```bash
python -m scripts.rebake_flame_checkpoint /private/manifest.json \
  --benchmark-report /private/previous-fit/report.json \
  --subject subject_HASH --output /private/new-texture-run
```

The script verifies archive/image/model hashes, reads view order from the previous
benchmark and requires the checkpoint to reproduce the old exported geometry exactly.
It performs no fitting, anatomical approval or physical calibration. Private final
run: `/tmp/flame2023-private/texture-texel-centers-v2/`; browser inspection:
`/tmp/flame2023-private/browser-texel-centers-v2/index.html`. The source still uses four
views and unverified correspondence. Improved texture sampling is not likeness proof.


## Hash-bound automatic observations and eye registration diagnosis

Automatic caches now require `london-detector-observation-v2` binding: exact image and
archive SHA, anonymous subject, view role, decoded dimensions, detector task SHA/version
and coordinate convention. This is provenance, not anatomical approval or a signature
from a trusted annotator. Old caches with only landmark coordinates are rejected;
regenerate into a **new** private directory using `preprocess_london_face_set`. Existing
summary directories cannot be overwritten. Complete manual observations keep their own
image-bound review protocol and do not require an automatic cache for that view.

Final local cache: `/tmp/flame2023-private/london-qa-bound-v2-clean/`. Use this path as
`--observations` for subsequent benchmarks. The former `london-qa-native32` artifacts
remain historical. A cache mismatch is persisted to the private benchmark failure
report and aborts before fitting/output. No filename-only migration is allowed.

Inspect source-photo registration and separate texture contributions while replaying
exactly the same fitted geometry:

```bash
python -m scripts.diagnose_flame_texture /private/manifest.json \
  --benchmark-report /private/previous-fit/report.json --subject subject_HASH \
  --mapping /private/review/mapping.json --observations /private/new-observations \
  --allow-unverified --output /private/new-eye-review
```

`--allow-unverified` is diagnostic only; it never enables production. The report hashes
mapping, checkpoint and observation files. Eye crops preserve aspect ratio and compare
individual source contributions with the all-view blend. Candidate corner distances
can include hidden/unreviewed points and are **not** heldout NME or true 3D errors.
The current 13-point surface candidate includes four eye corners but no iris/eyelid
contour observations. Direct gaze/eyelid evidence and reviewed visibility are still
needed before claiming eye reconstruction fidelity.

Both diagnosis and texture-only rebake support `--normal-power 8` as a local angular
weight experiment. Production stays at power2. The tested power8 candidate did not
resolve double iris imagery; it is not promoted or presented as a fitting gain. No
photo/mesh was altered to hide registration error. Final private inspection package:
`/tmp/flame2023-private/eye-registration-review-v2/index.html`.
