# Person 3 → Team Lead handoff (AI adapter)

Date: 2026-12-05 · Answers `docs/ai-backend-handoff.md`.
Integration candidate: branch **`experiment/texture-segmentation`**, a linear 0-behind / N-ahead descendant of `integration` @ `204d83f` (contains every `feat/ai-reconstruction` commit plus the optional segmentation experiment). Both AI branches are kept until the Team Lead approves cleanup.

## Status in one line

`ai.reconstruct.FaceVerseAdapter` runs real FaceVerse V4 inference on the RTX 5070 (WSL2). Injected into the real `services.api.main.create_app` and driven through the HTTP routes with three consented real QA photos, the job reaches `ready`, the backend's own `validate_result` accepts it and every artifact URL returns 200. Defaults are truthful: front-view geometry, landmark-hull texture mask, segmentation off, fusion off, scale null.

## 1. Injection (composition module is Person 1's)

```python
from ai.reconstruct import FaceVerseAdapter
from services.api.main import create_app

adapter = FaceVerseAdapter()   # optional: FaceVerseAdapter(policy=ViewPolicy(...))
adapter.warmup()               # loads FaceVerse + MediaPipe once (~4–6 s); optional
app = create_app(adapter=adapter)
```

```bash
~/workspace/rhino-ai/.venv/bin/python -m uvicorn <composition_module>:app --workers 1
```

- Signature matches `ReconstructionAdapter`; the backend passes `front_path`, `right_45_path`, `left_45_path`, optional `right_profile_path`, `left_profile_path`, `video_path`, and `output_dir`.
- One process, one worker: the model is a process-wide singleton on the GPU.
- Upstream code and weights live outside git: `~/workspace/rhino-ai/FaceVerse_v4` (override `FACEVERSE_V4_DIR`). Setup: `ai/README.md`.

### Errors

| Situation | Adapter raises | Backend today (`services/api/main.py` `run_job`) |
|---|---|---|
| CUDA missing / FaceVerse files missing / segmentation flag on but model file missing | `AdapterUnavailable("cuda_unavailable" \| "checkpoint_missing")` | `adapter_unavailable`, "AI adaptörü henüz hazır değil." |
| Required view unusable: not exactly one face, too blurry, face too small, head yaw outside the role's range (incl. photos in the wrong slot) | `ai.view_validation.ViewValidationError` (a `ValueError`) with `.problems = {view: [reasons]}` | `reconstruction_failed`, generic "Model üretilemedi; tekrar deneyin." (redacted, no path or stack) |

Verified end-to-end: swapping the two 45° photos fails in 0.9 s with the redacted `reconstruction_failed`. Roles are never swapped automatically.

**Recommendation for Person 1 (later API change, not done here):** in `run_job`, map `isinstance(exc, ViewValidationError)` to a new code such as `invalid_view` with stage `validating`, and a fixed per-view message built only from `exc.problems.keys()` (e.g. "Sağ 45° fotoğrafı uygun değil; yeniden çekin."). Do not echo the reason strings verbatim if you prefer a fixed vocabulary; they contain only view names and numbers, no paths. Add the code to `docs/frontend-backend-handoff.md` for Person 2.

## 2. Return value / artifacts

```python
{"model": {...model.schema.json...},
 "artifacts": {"baseline_glb": "original.glb", "metadata": "reconstruction_metadata.json",
               "landmarks": "landmarks.json", "nose_regions": "nose_regions.json",
               "masks": "nose_regions.npz", "texture": "albedo.png"}}
```

Private QA files also written to the same dir but **not** in `artifacts`: `texture_generated_mask.png`, `timings.json`.

## 3. GLB

- One scene, one mesh instanced once (nodes `world` → `head`, no transforms), one indexed primitive, POSITION / NORMAL / TEXCOORD_0, the PNG atlas embedded in the binary buffer, no external URIs. `load_editable_glb` passes.
- Eyeballs are merged into the single primitive with one 4096×2048 atlas: head photo texture left half, FaceVerse template eye textures right half (always flagged as generated).
- Vertex layout (15529 vertices / 30836 faces), stored in `reconstruction_metadata.json → vertex_segments`:

| Range | Content |
|---|---|
| 0 … 13915 | FaceVerse head vertices, same order as FaceVerse |
| 13916 … 13944 | 29 head UV-seam copies (`seam_copies` → source vertex) |
| 13945 … 14736 | left eyeball (770 + 22 seam copies) |
| 14737 … 15528 | right eyeball (770 + 22 seam copies) |

- Frame RH_Y_UP_Z_FORWARD = FaceVerse `(x, −y, −z)` (rotation, winding preserved). **+X = subject's left**.
- `vertex_order_hash` / `topology_id` = `geometry.nose_regions.mesh_identity` of the reloaded GLB buffers. Nothing is reordered, welded or remeshed after masks and landmarks are computed; masks are computed on the reloaded buffers.

## 4. Masks, pivot, pairs

- `nose_regions.npz`: exactly the five `(N,)` float64 weights in [0,1], smooth, gated by FaceVerse `parsing['nose']`. Eyes and seam copies = 0.
- `width_pairs`: from FaceVerse's **topological mirror map `symm`** (exact involution; mean-shape mirror error 0.0), not nearest neighbours. +X first, −X second, one-to-one, paired weights equal to 1e-12. Count depends on the subject's active mask support (264 on the QA subject, 294 on the upstream test image). Residual y/z differences inside a pair are the person's real asymmetry (QA subject: median 0.17, max 1.42 units vs 43.9 nose width).
- `pivot` = exported subnasale vertex; `centerline_x` stored.
- **Centerline snap:** fitted centerline vertices do not share one x. The adapter snaps nose-area centerline vertices (39 on the QA subject, max shift 0.51 units) to `centerline_x` before export so `RegionMasks` coverage holds.
- The adapter runs `RegionMasks(...)` itself before returning.

## 5. Landmarks

`landmarks.json → landmarks.<name> = {vertex_index, xyz, mediapipe_index}` for nasion 5478, pronasale 5430, subnasale 5656, alare_left 11860, alare_right 4874, columella 5659 (FaceVerse `keypoints_mediapipe`). `xyz` equals the reloaded vertex exactly.

## 6. Metadata / provenance

`model_name` FaceVerse V4 · `model_repo_commit` 19c67cc4d7234b1ea7d55a185a2cb55fd49bb877 · `weights_file` faceverse_resnet50.pth · `weights_sha256` · `model_files_sha256` (all three files) · `license_status: weights_license_requires_confirmation` · `scale` (below) · `timings` · `source_views`.

Honest stage fields: `geometry_source: front_view_fit`, `multiview_fusion: off`, `geometry_views: ["front"]`, `texture_views` = the validated photos that gave colour. `skipped_views` lists unusable optional profiles and the video ("provided, not used by this pipeline version"). `view_checks` (yaw, sharpness, face px), `view_policy`, `texture_stats` (per-view texels, samples rejected by the face mask, photo/fallback fraction, segmentation mode), `multiview_fusion_info`.

**Scale (unchanged, Person 1 decision):** `{"unit": "mm_estimated", "mm_to_world": null, "source": "pending_calibration"}`. FaceVerse units are not calibrated millimetres; the five mm tools stay locked, `tip_rotation_deg` works.

## 7. Defaults and opt-in experiments

| Flag | Default | Opt-in | Status |
|---|---|---|---|
| `RHINO_TEXTURE_SEGMENTATION` | `off` → landmark-hull mask only | `selfie_multiclass` (local model file, `RHINO_SEGMENTER_MODEL`) | Experimental. Reduces the temple hair band on one subject; +1.4 s, RAM 2.9 → 4.3 GB; glasses untested. Not promoted. |
| `RHINO_MULTIVIEW_FUSION` | `off` → front-view geometry | `id_weighted`, `id_median`, `id_joint` | Experimental. Landmark NME only; `id_joint` looked less like the subject. Not promoted. |
| `RHINO_VIEW_YAW_RANGES` | front −15…15°, right_45 −70…−20°, left_45 20…70°, profiles ±60…120° | JSON override | QA observations were −2.1 / −45.9 / +48.4°. Profiles untested on real photos. |

## 8. Timing and memory (RTX 5070 Laptop 8 GB, WSL2, real 3024×4032 QA photos)

| | value |
|---|---|
| model load (once per process) | 3.9 s |
| inference per view (warm) | 15–30 ms (first call ~0.9 s) |
| view checks per view | ~0.2 s |
| texture bake, 3 views (hull default) | 7.4–8.1 s |
| GLB export + reload + mask bind | 0.6 s |
| **job wall time through the API, model warm** | **10.6 s** |
| peak VRAM / RAM | 258 MB / 3.1 GB |

## 9. Verification (2026-12-05, existing AI venv, not a clean install)

- `uv pip check`: all compatible. `python -m ai.env_check`: torch 2.7.1+cu128, RTX 5070 Laptop, sm_120 supported, matmul OK.
- `python -m pytest -q` (whole repo): see `PROJECT_LOG.md` for the count of this commit; includes the real-adapter smoke tests (`validate_result`, coefficient layout vs upstream, wrong-slot rejection, both experimental flags).
- Real adapter through `create_app` + TestClient with the QA photos: `ready`, capabilities `editable_mesh`, `photo_projected_texture`, six tools; all seven result URLs 200.
- `scripts/verify_ai_output.py <job_dir>`: 26/26 checks (GLB structure, hashes, masks, landmarks, width_pairs = FaceVerse `symm`, eye weights, texture-mask semantics, defaults, scale, licence).
- Forward check with Person 1's `fix/width-deformation-safety` (temporary local merge, not pushed): merges cleanly, whole suite passes, and on the real QA mesh `tip_width −3`, `bridge_width −2`, `alar_width −4` give 0 flipped faces and 0 crossing pairs (scale 1.0 used locally for that test only).

## 10. Open items for the Team Lead

1. **View errors are generic** (`reconstruction_failed`); see the recommendation in §1.
2. **Width flips**: fixed on `fix/width-deformation-safety` (verified above); closes once that branch is merged.
3. **Centerline list**: should the contract carry an explicit centerline vertex list instead of exact-equal x? Then the adapter could drop the centerline snap.
4. **Scale**: stays null until a measured reference and exported endpoint mapping exist (`docs/scale-calibration-decision.md` on Person 1's branch). The AI side exports no eye/pupil landmarks yet.
5. Frontend end-to-end (Person 2's `feat/web-viewer`) has not been run against a real adapter job yet.

## 11. Known AI limitations (also in metadata)

- Geometry from the front fit only; side views contribute texture, not shape.
- Hair/scalp, ears and neck use gain-matched FaceVerse model colour (bald look), flagged in the private mask. On the QA set 17.2 % of head texels are photo-derived; the unmasked 36.7 % was contaminated (earrings, hair, background) and is never a candidate.
- Video ignored; profile photos not validated on real data; no glasses in the QA set.
- Expression of the front photo is kept in the baseline.
- FaceVerse weights licence not stated upstream (FFHQ CC BY-NC-SA in training provenance) → research/demo use only. The MediaPipe segmenter (Apache 2.0 per its model card) is a separate, optional asset.
