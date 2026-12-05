# AI / Computer Vision — Person 3

Owner: Person 3. Reconstruction, landmark mapping, nose region masks and photo-derived texture. Read `docs/hackathon-plan/TASK_PACKAGE_C_AI_CV_TR.md`.

## Environment (RTX 5070 Laptop, WSL2 Ubuntu)

Everything heavy lives **outside this repo** in `~/workspace/rhino-ai/` (override the upstream path with `FACEVERSE_V4_DIR`):

```text
~/workspace/rhino-ai/
├── .venv/                 # Python 3.9.25 (uv), isolated from system Python
└── FaceVerse_v4/          # upstream clone @ 19c67cc, Sim3DR built for Linux
    └── data/              # faceverse_v4_2.npy, faceverse_resnet50.pth, face_landmarker.task
```

Full setup from scratch (all pins in `requirements-ai.txt`, which is layered on Person 1's API/dev locks without changing them):

```bash
uv python install 3.9 && uv venv --python 3.9 ~/workspace/rhino-ai/.venv
PY=~/workspace/rhino-ai/.venv/bin/python
# RTX 50xx = Blackwell sm_120: torch 2.5.1 from upstream requirements has no sm_120 kernels
uv pip install --python $PY torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $PY -r requirements-api.txt -r requirements-dev.txt -r requirements-ai.txt   # from repo root
git clone https://github.com/LizhenWangT/FaceVerse_v4 ~/workspace/rhino-ai/FaceVerse_v4 && git -C ~/workspace/rhino-ai/FaceVerse_v4 checkout 19c67cc4d7234b1ea7d55a185a2cb55fd49bb877
cd ~/workspace/rhino-ai/FaceVerse_v4/Sim3DR && $PY setup.py build_ext --inplace   # g++, Linux .so
uv pip check --python $PY && $PY -m ai.env_check   # from repo root
```

`scipy` is required (`ai/nose_masks.py` uses `cKDTree`); it used to arrive only transitively via mediapipe and is now pinned explicitly.

Weights: the two FaceVerse files come from the OneDrive links in the upstream README (browser download; anonymous curl gets 403). SHA-256s are in `docs/licenses.md`. Never commit them.

## Run

```bash
PY=~/workspace/rhino-ai/.venv/bin/python
$PY -m ai.env_check                      # CUDA + sm_120 + real matmul check
$PY -m ai.inspect_faceverse_model        # model file structure / UV / MediaPipe mapping
$PY scripts/benchmark_inference.py --front F.jpg --right45 R.jpg --left45 L.jpg --output outputs/K1   # also runs backend validate_result
$PY scripts/multiview_fusion_experiment.py --front F.jpg --right45 R.jpg --left45 L.jpg --output outputs/fusion-exp
$PY scripts/verify_ai_output.py outputs/K1   # GLB/masks/landmarks/width_pairs/defaults checks on a real output
$PY -m pytest   # whole repo; AI smoke tests skip without weights/CUDA
```

Backend entry point on the trusted GPU network: `$PY -m uvicorn services.api.compose_ai:app --host 0.0.0.0 --port 8000 --workers 1`. Configure exact CORS origins with `NOSE_ALLOWED_ORIGINS`. The first job loads the model and subsequent jobs reuse it. See [HANDOFF.md](HANDOFF.md) for the contract, prior measured results and the pending GPU acceptance on this candidate.

## Modules

| File | Role |
|---|---|
| `faceverse_adapter.py` | Imports upstream FaceVerse directly (not `run.py`: its `type=bool` flags make `--smooth False` true). MediaPipe 478 landmarks → bbox/pupils → ResNet50 → 621 coeffs → mesh |
| `texture_projection.py` | Per-texel photo projection into FaceVerse's own UV atlas (z-buffer + view-angle weights + per-view landmark-hull face mask, colour balance, feathered fallback) |
| `view_validation.py` | Per-view checks (one face, sharpness, face size, yaw range per role), coefficient layout from upstream `split_coeffs` |
| `segmentation.py` | EXPERIMENTAL Selfie Multiclass face-skin weight for texture, behind `RHINO_TEXTURE_SEGMENTATION` (default off) |
| `multiview.py` | EXPERIMENTAL identity fusion behind `RHINO_MULTIVIEW_FUSION` (default off), landmark NME tools |
| `mesh_export.py` | Single-primitive GLB (head + eyeballs, one 4096×2048 atlas), RH_Y_UP_Z_FORWARD, smooth normals |
| `nose_masks.py` | Five smooth tool masks, subnasale pivot, `width_pairs` from FaceVerse `symm`, centerline snap |
| `reconstruct.py` | `FaceVerseAdapter` / `reconstruct_subject` → `{'model','artifacts'}` per `docs/ai-backend-handoff.md` |
| `quality.py` | CPU turntable renders for visual QA |
| `env_check.py`, `inspect_faceverse_model.py` | Environment and model-file diagnostics |

## Output contract

See `ai/HANDOFF.md` (artifact mapping, vertex layout, masks/pairs/pivot, timings, open issues). The format is the one checked by `services/api/results.validate_result`.

## Input checks (`view_validation.py`)

Each view must contain exactly one face with landmarks, be sharp enough (Laplacian variance of the face crop scaled to 256 px ≥ 15; sharp phone photos measure 185–290, a σ≈1 px blur 11–27), have a face ≥ 160 px wide, and have a FaceVerse head yaw inside its role's range. Defaults: front −15…15°, right_45 −70…−20°, left_45 20…70°, right_profile −120…−60°, left_profile 60…120° (sign convention measured on real photos: right_45 ≈ −46°, left_45 ≈ +48°). Override with `FaceVerseAdapter(policy=ViewPolicy(...))` or `RHINO_VIEW_YAW_RANGES='{"front": [-10, 10]}'`.

A failing required view raises `ai.view_validation.ViewValidationError` (a `ValueError`) listing every bad view, e.g. `right_45: head yaw +48.4 deg outside expected [-70, -20], looks like left_45 (check the photo is in the right slot)`. Roles are never swapped automatically. Failing optional profile views are skipped and listed in `skipped_views`; the video is always listed there as not used. Per-view yaw/sharpness/face size are in `reconstruction_metadata.json → view_checks`.

## Texture: photo-space face mask

The z-buffer only handles self-occlusion of the fitted mesh. Hair, earrings and background are not in the model, so mesh points behind the jaw or below the ear used to sample earrings and hair. Each photo now has its own soft mask: the convex hull of the 478 MediaPipe landmarks (equal to the face oval in a frontal photo; at ±45° it still contains the nose and far cheek, which the projected FACE_OVAL contour cuts off), with a 3 % feather at the edge. Samples outside it are rejected and counted (`texture_stats.rejected_by_face_mask`). Trade-off: hair and scalp are no longer photo-textured (model colour, flagged in the mask), so the photo fraction is lower but every photo texel is face skin.

## Experimental skin segmentation for texture (off by default)

`RHINO_TEXTURE_SEGMENTATION=selfie_multiclass` multiplies the landmark-hull mask by a soft face-skin weight from MediaPipe Selfie Multiclass (`ai/segmentation.py`, smoothstep of the face-skin probability 0.3→0.7). Hair, body skin, clothes, background and "others" (earrings, glasses) are never used. The model is loaded only from a local file: default `~/workspace/rhino-ai/models/selfie_multiclass/selfie_multiclass_256x256.tflite`, override `RHINO_SEGMENTER_MODEL`. Download once:

```bash
mkdir -p ~/workspace/rhino-ai/models/selfie_multiclass
curl -L -o ~/workspace/rhino-ai/models/selfie_multiclass/selfie_multiclass_256x256.tflite \
  https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite
sha256sum ~/workspace/rhino-ai/models/selfie_multiclass/selfie_multiclass_256x256.tflite   # c6748b12…07e0e0
```

If the flag is on and the file is missing, the adapter raises `AdapterUnavailable("checkpoint_missing")`; it never falls back silently. Hair is **not** projected: FaceVerse V4 has no scalp/hair semantic region (`parsing` only has ears, eyes, brows, lips, nose, skin), and long real hair does not lie on the bald head mesh anyway. Compare modes on the same fits with `scripts/texture_mask_comparison.py`.

## Experimental multi-view identity fusion (off by default)

`RHINO_MULTIVIEW_FUSION=id_weighted|id_median|id_joint` replaces the front fit's identity coefficients with a fused identity (expression/pose stay from the front view). Metadata then reports `geometry_source: front_expression_pose_multiview_identity` and `multiview_fusion: experimental_<mode>`. Default `off` keeps `geometry_source: front_view_fit`, `multiview_fusion: off`, `geometry_views: ["front"]`. Run `scripts/multiview_fusion_experiment.py` to compare; results so far in `PROJECT_LOG.md` (not justified as default yet).

## Current limitations

- Geometry is the **front-view fit only** by default; fusion exists only behind the experimental flag (metadata: `multiview_fusion: off`, `geometry_views: ["front"]`, `texture_views` lists the photos that gave colour). Side views add texture only.
- MP4 is ignored (listed in `skipped_views`).
- Hair/scalp, ears and neck use model skin colour (bald look). With the default hull-only mask, hair falling over the temple in a 45° photo can leak as a dark band; the experimental segmentation flag removes most of it.
- Expression from the photo is kept in the mesh (open mouth if the photo has one).
