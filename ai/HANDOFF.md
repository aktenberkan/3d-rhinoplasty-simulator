# Person 3 → Team Lead handoff (AI adapter)

Date: 2026-12-05 · Answers `docs/ai-backend-handoff.md`.
Branch `feat/ai-reconstruction`, based on `integration` @ `204d83f`.

## Status in one line

`ai.reconstruct.FaceVerseAdapter` runs real FaceVerse V4 inference on the RTX 5070 (WSL2) and its output **passes the backend's own `services.api.results.validate_result`** (all six tools advertised). Not yet tested on real competition 3-view photos.

## 1. Injection

```python
# Team Lead-owned composition module, e.g. services/api/compose_ai.py (not created by Person 3)
from ai.reconstruct import FaceVerseAdapter
from services.api.main import create_app

adapter = FaceVerseAdapter()
adapter.warmup()            # loads FaceVerse + MediaPipe once (~4–9 s); optional
app = create_app(adapter=adapter)
```

```bash
~/workspace/rhino-ai/.venv/bin/python -m uvicorn <composition_module>:app --workers 1
```

- Method signature matches `ReconstructionAdapter` exactly (three views required, others optional, `output_dir` from the backend).
- `AdapterUnavailable` (from `services.api.adapter`) is raised for `cuda_unavailable` / `checkpoint_missing`. A required view that is unusable (not exactly one face, blurry, face too small, head yaw outside its role's range) raises `ai.view_validation.ViewValidationError` (subclass of `ValueError`, so today → redacted `reconstruction_failed`) with `.problems = {view: [reasons]}`; the backend could map it to a user-facing "retake photo" error later. Roles are never swapped automatically.
- Optional: `FaceVerseAdapter(policy=ViewPolicy(...))` or env `RHINO_VIEW_YAW_RANGES` to change yaw ranges/blur thresholds.
- Upstream code and weights live outside git: `~/workspace/rhino-ai/FaceVerse_v4` (override `FACEVERSE_V4_DIR`). The venv has the backend locks installed too (`requirements-api.txt`, `requirements-dev.txt`); `uv pip check` clean.

## 2. Return value / artifacts

```python
{"model": {...model.schema.json...},
 "artifacts": {"baseline_glb": "original.glb", "metadata": "reconstruction_metadata.json",
               "landmarks": "landmarks.json", "nose_regions": "nose_regions.json",
               "masks": "nose_regions.npz", "texture": "albedo.png"}}
```

Private QA files also written to the same dir but **not** in `artifacts`: `texture_generated_mask.png`, `timings.json`.

## 3. GLB

- One indexed primitive, one node, identity transform, self-contained (`load_editable_glb` passes). POSITION, NORMAL, TEXCOORD_0, embedded PNG.
- **Eyeballs merged into the single primitive** with one 4096×2048 atlas: head photo texture left half, FaceVerse template eye textures in top-right cells.
- Vertex layout (15529 vertices / 30836 faces), stored in `reconstruction_metadata.json → vertex_segments`:

| Range | Content |
|---|---|
| 0 … 13915 | FaceVerse head vertices, same order as FaceVerse |
| 13916 … 13944 | 29 head UV-seam copies (`seam_copies` → source vertex) |
| 13945 … 14736 | left eyeball (770 + 22 seam copies) |
| 14737 … 15528 | right eyeball (770 + 22 seam copies) |

- Frame RH_Y_UP_Z_FORWARD = FaceVerse `(x, −y, −z)` (rotation, winding preserved). **+X = subject's left** (checked: `alare_left.x > alare_right.x`).
- `vertex_order_hash` / `topology_id` = `geometry.nose_regions.mesh_identity` of the reloaded GLB buffers.

## 4. Masks, pivot, pairs

- `nose_regions.npz`: exactly the five `(N,)` float64 weights in [0,1], smooth (`smooth_falloff`), gated by FaceVerse `parsing['nose']`. Support sizes on the test subject: dorsal_hump 548, tip 190, alar_left 66, alar_right 66, bridge 297. Eyes and seam copies = 0.
- `width_pairs`: 294 pairs from FaceVerse's **topological mirror map `symm`** (exact involution), not nearest neighbours. +X first.
- `pivot` = exported subnasale vertex; `centerline_x` stored.
- **Centerline snap:** fitted centerline vertices do not share one x. The adapter snaps the nose-area centerline vertices (39 on the test subject, max shift 0.45 units) to `centerline_x` *before* export so `RegionMasks` coverage holds. This is a baked baseline change of < 0.5 FaceVerse units.
- The adapter runs `RegionMasks(...)` itself before returning, so a binding failure surfaces inside the adapter.

## 5. Landmarks

`landmarks.json → landmarks.<name> = {vertex_index, xyz, mediapipe_index}` for nasion 5478, pronasale 5430, subnasale 5656, alare_left 11860, alare_right 4874, columella 5659 (FaceVerse `keypoints_mediapipe`). `xyz` equals the reloaded vertex.

## 6. Metadata / provenance

New metadata fields (additive): `view_checks` (yaw, sharpness, face px per view), `view_policy`, `texture_stats` (per-view texels, samples rejected by the face mask, photo/fallback fraction), `multiview_fusion_info`. `skipped_views` now also lists the video as not used.

`model_name` FaceVerse V4 · `model_repo_commit` 19c67cc4d7234b1ea7d55a185a2cb55fd49bb877 · `weights_file` faceverse_resnet50.pth · `weights_sha256` 9d57cbe8…4c9d98 (all three model files in `model_files_sha256`) · `license_status` weights_license_requires_confirmation · `scale` = model scale (pending_calibration) · `timings` · `source_views` · honest stage fields: `geometry_source: front_view_fit`, `multiview_fusion: not_implemented`.

## 7. Timing and memory (RTX 5070 Laptop 8 GB, WSL2, upstream test image 1920×1080 used for all 3 views)

| | cold (first call) | warm |
|---|---|---|
| model load | 5.9 s | 0 |
| inference front / right / left | 1.6 s / 11 ms / 10 ms | ~50 ms each |
| texture bake (3 views) | 5.3 s | 5.7 s |
| GLB export + reload + mask bind | 0.6 s | 0.6 s |
| **total backend** | **13.8 s** | **6.8 s** |
| peak VRAM / RAM | 258 MB / 2.7 GB | 258 MB / 2.9 GB |

Real 3-view QA set (3024×4032 phone photos, 2026-12-05, with view checks + face mask): cold total 14.7 s (model load 3.9 s, texture 8.1 s, GLB 0.6 s), VRAM 258 MB, RAM 2.9 GB. Experimental `id_joint` fusion adds ~4.9 s.

## 8. Verification done

- `pytest` (whole repo, AI venv): **104 passed** (2026-12-05, after view checks + face mask), including `tests/test_ai_reconstruct_smoke.py` → `validate_result` OK, vertex order/anatomy signs, each tool deforms through `export_modified_glb`.
- Visual QA renders: textured turntable; per-tool before/after (hump −4, tip +4, rot +15, alar −4, tip width −1.3) look anatomically right.

## 9. Issues for the Team Lead

1. **Scale blocks 5 of 6 tools in the real API.** With `mm_to_world = null`, every `*_mm` parameter raises `ScaleUnavailable`; only `tip_rotation_deg` works. Needs a decision (e.g. `estimated_ipd_assumption` with notes, or FaceVerse units ≈ mm as `other`). Tests above used `mm_to_world = 1.0` locally only.
2. **Width narrowing flips faces** (`geometry/deform.py`): side displacement is a constant `0.5·width·weight`, so pair vertices close to the centerline cross it. Measured working ranges on the test subject: `tip_width_mm` −1.33…1 (limit −3), `bridge_width_mm` −0.67…2 (limit −2); `alar_width_mm` full range OK. Suggest scaling the lateral offset by distance from the centerline (or clamping), which is a deform.py change, not a mask change.
3. Should the contract carry an explicit centerline vertex list instead of requiring exact equal x? Then the adapter could drop the centerline snap.

## 10. Known AI limitations (not hidden in metadata)

- Geometry from the front fit only; side views contribute texture, not shape (AI-1).
- Views are validated (yaw per role, blur, face size, one face); MP4 is ignored.
- Photo texture is limited to the face inside each photo's MediaPipe landmark hull (fixes earring/hair/background leaks). Hair/scalp, ears and neck use gain-matched FaceVerse model colour, flagged in the private mask. On the 2026-12-05 QA set: 17.2 % of head texels from photos (was 36.7 %, the difference being mostly hair and leaked earring/background).
- Experimental skin segmentation for texture (`RHINO_TEXTURE_SEGMENTATION=selfie_multiclass`, default off, branch `experiment/texture-segmentation`): removes most of the temple hair band, mesh/masks/landmarks unchanged; metadata `texture_stats.segmentation` records model + SHA-256. Needs the local MediaPipe model file.
- Multi-view identity fusion exists only as an experiment (`RHINO_MULTIVIEW_FUSION`, default off); not shown to be more accurate.
- Expression of the front photo is kept in the baseline.
- Weights licence is not stated upstream (FFHQ CC BY-NC-SA in training provenance) → research/demo use until clarified. Details and SHA-256s in `docs/licenses.md`.
