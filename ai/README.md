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

Setup (as done on 2026-12-05):

```bash
uv python install 3.9 && uv venv --python 3.9 ~/workspace/rhino-ai/.venv
# RTX 50xx = Blackwell sm_120: torch 2.5.1 from upstream requirements has no sm_120 kernels
uv pip install --python ~/workspace/rhino-ai/.venv/bin/python torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python ~/workspace/rhino-ai/.venv/bin/python cython==3.0.11 opencv-python==4.10.0.84 Pillow==10.2.0 mediapipe==0.10.20 "numpy<2" trimesh
cd ~/workspace/rhino-ai/FaceVerse_v4/Sim3DR && ../../.venv/bin/python setup.py build_ext --inplace
```

Weights: the two FaceVerse files come from the OneDrive links in the upstream README (browser download; anonymous curl gets 403). SHA-256s are in `docs/licenses.md`. Never commit them.

## Run

```bash
PY=~/workspace/rhino-ai/.venv/bin/python
$PY -m ai.env_check                      # CUDA + sm_120 + real matmul check
$PY -m ai.inspect_faceverse_model        # model file structure / UV / MediaPipe mapping
$PY scripts/benchmark_inference.py --front F.jpg --right45 R.jpg --left45 L.jpg --output outputs/K1   # also runs backend validate_result
```

Backend entry point: inject `ai.reconstruct.FaceVerseAdapter()` into `services.api.main.create_app(adapter=...)`. Contract, injection and measured results: **`ai/HANDOFF.md`**. The model loads once per process (~4–9 s); keep the process warm.

## Modules

| File | Role |
|---|---|
| `faceverse_adapter.py` | Imports upstream FaceVerse directly (not `run.py`: its `type=bool` flags make `--smooth False` true). MediaPipe 478 landmarks → bbox/pupils → ResNet50 → 621 coeffs → mesh |
| `texture_projection.py` | Per-texel photo projection into FaceVerse's own UV atlas (z-buffer + view-angle weights, per-view colour balance, feathered fallback) |
| `mesh_export.py` | Single-primitive GLB (head + eyeballs, one 4096×2048 atlas), RH_Y_UP_Z_FORWARD, smooth normals |
| `nose_masks.py` | Five smooth tool masks, subnasale pivot, `width_pairs` from FaceVerse `symm`, centerline snap |
| `reconstruct.py` | `FaceVerseAdapter` / `reconstruct_subject` → `{'model','artifacts'}` per `docs/ai-backend-handoff.md` |
| `quality.py` | CPU turntable renders for visual QA |
| `env_check.py`, `inspect_faceverse_model.py` | Environment and model-file diagnostics |

## Output contract

See `ai/HANDOFF.md` (artifact mapping, vertex layout, masks/pairs/pivot, timings, open issues). The format is the one checked by `services/api/results.validate_result`.

## Current limitations

- Geometry is the **front-view fit only**; multi-view identity fusion is not implemented yet (metadata says `multiview_fusion: not_implemented`). Side views currently add texture only.
- No yaw/pose validation of the three views yet; MP4 ignored.
- Scalp/hair outside the photos fades to model skin colour; ears and neck below the jaw are intentionally not photo-textured (fit silhouette mismatch picks up background).
- Expression from the photo is kept in the mesh (open mouth if the photo has one).
