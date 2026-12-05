# Project log

## Open technical debt

| id | topic | why deferred | impact |
|---|---|---|---|
| AI-1 | Multi-view identity fusion only experimental (`RHINO_MULTIVIEW_FUSION`, default off) | one QA subject; only metric is MediaPipe-landmark NME, which is confounded by MediaPipe's own face prior | geometry from front fit; side views add texture only |
| AI-2 | Hair/scalp not photo-textured | landmark-hull mask excludes hair to stop leaks; no hair/skin segmenter yet | bald look; photo fraction 17 % on QA set |
| AI-3 | Ears/neck not photo-textured | fit silhouette mismatch picks up background/jewellery | ears use model colour |
| AI-9 | Hair inside the landmark hull at the temples leaks (dark band, seen on left_45 QA photo) | needs a skin/hair segmentation model (download not yet approved) | dark patch at one temple |
| AI-4 | Expression kept from photo | neutral-expression option not decided | open-mouth photos give open-mouth baseline |
| AI-5 | Nose region masks are a geometric split of `parsing['nose']` | needs Person 1 review against deformation tools | region boundaries approximate |
| AI-7 | MP4 ignored | not in scope yet | listed in `skipped_views` |
| AI-10 | `ViewValidationError` is a plain `ValueError` to the backend | no input-rejection error code in the Team Lead contract | user sees generic `reconstruction_failed`, not "retake photo" |
| AI-8 | Centerline snap moves nose-area centerline verts (≤0.45 units on test) | validator needs exact equal x | tiny baked geometry change |

## Open decisions

- Weights licence for `faceverse_v4_2.npy` / `faceverse_resnet50.pth` is not stated upstream; organiser/author clarification needed before any commercial claim.
- Should the baseline mesh use the photo's expression or a zeroed (neutral) expression? (affects AI-4)
- (Team Lead) Scale: with `mm_to_world = null` the API rejects all five `*_mm` tools (`ScaleUnavailable`); only tip rotation works. Needs a scale source decision.
- (Team Lead) `geometry/deform.py` width narrowing flips faces near the centerline: tip_width works only down to −1.33, bridge_width to −0.67.
- (Team Lead) Accept an explicit centerline vertex list instead of exact-x equality? Would remove AI-8.
- Export units: keep FaceVerse units or rescale (e.g. metres) for the viewer? Currently FaceVerse units, `mm_to_world = null`.
- Download a MediaPipe skin/hair segmentation model (e.g. selfie multiclass) to fix AI-9 and re-enable photo hair? Needs approval (new third-party model file + licence row).
- (Team Lead) Map `ViewValidationError` to a user-facing input error code? (AI-10)

## 2026-12-05 — Texture contamination fix, view validation, fusion experiment, AI requirements

**Change:** `texture_projection.face_photo_mask`: per-view soft mask = convex hull of the 478 MediaPipe landmarks, 3 % feather; samples outside are rejected and counted (`texture_stats` in metadata). New `ai/view_validation.py` (one face, blur, face size, yaw per role with configurable ranges, `ViewValidationError`, coefficient layout derived from the model file instead of the hard-coded `YAW_INDEX`). New `ai/multiview.py` + `scripts/multiview_fusion_experiment.py`: identity fusion modes `id_weighted`, `id_median`, `id_joint` behind `RHINO_MULTIVIEW_FUSION` (default off; metadata unchanged when off). `requirements-ai.txt` (scipy explicit). Tests: `tests/test_ai_texture_and_views.py` (8, no weights) + 3 new smoke tests.
**Logic:** Root cause of the earring/jaw leak: the z-buffer only tests self-occlusion of the fitted mesh; `photo_region` is a 3D model-space mask, so mesh points behind the jaw and below the ear (allowed by it) project onto earrings/hair/neck shadow in the 45° photos. Diagnostic: 42 % (front), 62 % (right_45), 68 % (left_45) of used samples landed outside the face. Not caused by UV interpolation or blending. The projected MediaPipe FACE_OVAL contour was rejected as the mask: at ±45° it cuts through the nose and far cheek; the convex hull of all landmarks keeps them. Wider feathers (6 %, 10 %) did not remove the temple hair band and only lowered coverage, so 3 % kept. Coefficient layout verified against upstream `split_coeffs` (id, exp, tex, gamma 27, angles 3, trans 3, eyes 4) and `compute_rotation_matrix` (angles[1] = rotation about Y); old `YAW_INDEX` value 612 was numerically right. Fusion in coefficient space (not `vs_canonical` averaging) because the model is linear and the id/exp split must survive.
**Verification:** QA photos (3024×4032): before 36.7 % photo texels with earrings on jaw/neck and dark under-jaw spots; after 17.2 % photo, per-view texels front 315 879 / right_45 277 406 / left_45 280 807, rejected 224 925 / 346 545 / 347 016; earrings and jaw spots gone in front, both 45° and both profile renders (`outputs/qa-compare/`, not committed). Residual: dark hair band at one temple (AI-9), hair now model colour. View checks on QA set: yaw −2.1 / −45.9 / +48.4, sharpness 287 / 275 / 264, all pass; test.jpg in both 45° slots → `ViewValidationError` "looks like front". Fusion (refit of per-view expression/pose with identity frozen, NME = landmark error / outer-eye distance): weighted and median change the shape by < 0.01 units and NME by < 1 % (network ids already agree); `id_joint` lowers held-out NME by 13–15 % (right_45 0.0250→0.0217, left_45 0.0393→0.0335) but moves the nose ~0.06 units and the render looks heavier/less like the subject; the metric favours agreement with MediaPipe's own face prior, so this is not evidence of better anatomy. Default stays front-only. Both modes pass `validate_result`. `pytest` 104 passed; ruff clean; `uv pip install --dry-run` of api+dev+ai locks → no changes; `uv pip check` OK. Texture 8.1 s, cold total 14.7 s, VRAM 258 MB.
**Debt:** AI-1 (fusion unproven), AI-2/AI-9 (needs a segmenter), AI-10 (error code). Profiles untested (no profile photos available). Not pushed.

## 2026-12-05 — AI output made contract-compliant (single primitive, masks, pairs)

**Change:** `mesh_export.py` now writes ONE primitive (head + both eyeballs) with a 4096×2048 atlas (head photo texture + FaceVerse template eyes). New `nose_masks.py`: five smooth `(N,)` weights, subnasale pivot, `width_pairs` from FaceVerse `symm`, centerline snap. `reconstruct.py` returns `{'model','artifacts'}`, adds `FaceVerseAdapter`, metadata fields `weights_file/weights_sha256/timings`, hashes via `mesh_identity` on the reloaded GLB, raises `AdapterUnavailable`. Benchmark script runs the backend validator. New `ai/HANDOFF.md`.
**Logic:** User chose atlas-merge for the eyes (dropping them leaves empty sockets). Template UV convention verified by render before atlasing. Pairs come from FaceVerse's exact mirror map, not nearest neighbours, as the contract requires. Masks are computed on the reloaded float32 buffers so landmark xyz/pivot equal exported vertices. Centerline snap chosen because the contract file is Team Lead-owned; flagged as AI-8.
**Verification:** `scripts/benchmark_inference.py` (test.jpg ×3) → `validate_result` OK, 6 tools; repo `pytest` 93 passed; each tool applied through `export_modified_glb` (scale 1.0 locally) and rendered: hump/tip/rotation/alar correct over the full range; tip_width and bridge_width flip faces beyond −1.33 / −0.67 (deform.py issue, reported). Cold 13.8 s, warm 6.8 s, VRAM 258 MB, RAM 2.9 GB.
**Debt:** AI-1 multi-view geometry, AI-7 pose validation, AI-8 centerline snap; three Team Lead questions above. Pushed to `feat/ai-reconstruction`.

## 2026-12-05 — Compatibility check against integration (ai-backend-handoff)

**Change:** Branch fast-forwarded to `origin/integration` @204d83f (Team Lead API/geometry/contracts). My `docs/licenses.md` rows re-applied on top. API + dev locks installed into the AI venv.
**Logic:** Ran the backend's own rules (`geometry.export.load_editable_glb`, `mesh_identity`, `RegionMasks`, `validate_contract`) against `outputs/smoke` instead of reading the doc only.
**Verification:** combined env `uv pip check` OK; `pytest` 91 passed. Gaps found: return must be `{'model','artifacts'}`; GLB must be ONE primitive (we export head + 2 eyes); metadata needs `weights_file`, `weights_sha256`, `timings`; `source_views` must include all 3 views; masks must be five `(N,)` float weights (we ship index arrays + extra `nose`/`seam_source`); `nose_regions.json` needs `vertex_order_hash`, `topology_id`, `pivot`, `centerline_x`, `width_pairs`; hashes must be `mesh_identity` of reloaded buffers; `landmarks.json` needs `landmarks.<name>.vertex_index`; `right_45`/`left_45` required args. Passing: model.schema scale/mesh block, UV per vertex, embedded texture, provenance fields present. FaceVerse `symm` is an exact mirror involution (192 centerline verts, nose closed under mirror, no seam verts in nose); on the fitted test mesh 372 nose pairs have 0 ±X sign violations, but centerline verts spread over x 0.009–0.556 → validator needs them at exactly `centerline_x`.
**Debt:** AI-6. Decisions needed: eye flattening strategy; centerline snap vs contract tweak.

## 2026-12-05 — First real FaceVerse V4 mesh on RTX 5070 (WSL)

**Change:** Py 3.9 venv + torch 2.7.1/cu128 in `~/workspace/rhino-ai`; upstream FaceVerse V4 cloned, Sim3DR built with g++. Added `ai/` adapter, UV texture projection, GLB export, `reconstruct_subject`, QA renders, `scripts/benchmark_inference.py`, smoke test, licence register rows.
**Logic:** torch 2.5.1 (upstream pin) has no sm_120 kernels → 2.7.1+cu128. Upstream `run.py` skipped (`type=bool` flags, PLY vertex-colour only); modules imported directly. Model file has a real UV atlas (`uv`, `tri_uv`, 1025² templates), so texture is baked per texel from the photo instead of vertex colours or a new xatlas atlas. Head vertices keep FaceVerse order so masks/landmarks are plain vertex ids.
**Verification:** `ai.env_check`: sm_120 in arch list, 2048² matmul 1.37 ms (12.5 TFLOPS), max err vs CPU 2.3e-4. Upstream `example/input/test.jpg` (1920×1080): GLB reloads (head 13945 v / 27764 f, 2 eyes), POSITION/NORMAL/TEXCOORD_0 + 3 embedded PNGs; visual QA turntable checked (no mirroring, features aligned); nose regions rendered and anatomically placed. Timings: cold total 9.2 s (load 4.2 s, first inference 0.9–6 s warm-up), warm total 3.5 s (inference ~55 ms, texture ~2.9 s, GLB ~0.5 s); peak VRAM 258 MB, peak RAM 2.4 GB. `pytest tests/test_ai_reconstruct_smoke.py` → 1 passed.
**Debt:** AI-1…AI-5 above. Not tested on the competition's own 3-view photos (none available locally). GLB not yet opened in Person 2's Three.js viewer.
