# Project log

## Open technical debt

| id | topic | why deferred | impact |
|---|---|---|---|
| AI-1 | Multi-view identity fusion only experimental (`RHINO_MULTIVIEW_FUSION`, default off) | one QA subject; only metric is MediaPipe-landmark NME, which is confounded by MediaPipe's own face prior | geometry from front fit; side views add texture only |
| AI-2 | Hair/scalp not photo-textured | landmark-hull mask excludes hair to stop leaks; no hair/skin segmenter yet | bald look; photo fraction 17 % on QA set |
| AI-3 | Ears/neck not photo-textured | fit silhouette mismatch picks up background/jewellery | ears use model colour |
| AI-9 | Temple hair band with the default hull-only mask | fix exists only behind `RHINO_TEXTURE_SEGMENTATION=selfie_multiclass` (experiment, one subject) | dark patch at one temple in production default |
| AI-11 | Segmentation flag raises peak RAM (2.9 → 4.3 GB) and adds ~1.4 s | full-resolution 6-class float32 maps kept per view | fine on 8 GB GPU laptop; could keep only the face-skin channel |
| AI-4 | Expression kept from photo | neutral-expression option not decided | open-mouth photos give open-mouth baseline |
| AI-5 | Nose region masks are a geometric split of `parsing['nose']` | needs Person 1 review against deformation tools | region boundaries approximate |
| AI-7 | MP4 ignored | not in scope yet | listed in `skipped_views` |
| AI-10 | `ViewValidationError` is a plain `ValueError` to the backend | no input-rejection error code in the Team Lead contract | user sees generic `reconstruction_failed`, not "retake photo" |
| AI-12 | Head fit stops at the ear line: long hair, ponytail, neck not modelled | FaceVerse head ends just below the jaw; scalp displacement only | long hair cut at ear level in 360° views (`RHINO_HEAD_FIT` only) |
| AI-13 | Hard edge between photo hair and hair-colour fill at the nape | fill region is a geometric scalp mask, no blend yet | visible line on the back of the head (`RHINO_HEAD_FIT` only) |
| AI-14 | London metrics vs. real-photo look disagree for the landmark multiview identity fit | no ground-truth 3D scans; held-out landmark/profile metrics favour it, QA-photo renders show a heavier face | not used in production path; `MultiViewShapeFitter.fit` multi-view identity kept only for eval |
| AI-15 | `RHINO_HEAD_FIT` adds ~21 s (pose fit 10.9 s + head fit 10.6 s, RTX 5070) and RAM 2.9 → 5.1 GB | not optimised | slower dev runs |
| AI-16 | FLAME pipeline uses Pixel3DMM (CC BY-NC code+weights) | only open multi-view FLAME tracker found that fits the time; declared in metadata | non-commercial only; README flag needed before submission |
| AI-17 | Hair shell is a smooth layer over the scalp: no ponytails/long hair below the nape, no strands | shell = FLAME scalp patch + normal offsets | long hair looks short/cropped from behind |
| AI-18 | Export/download GLB contains the head only; hair.glb is shown in the viewer only (texture mode) | export contract is one editable primitive | downloaded model is bald |
| AI-19 | Under-eye/socket shading baked from photos shows as dark smudges in 45° renders | no relighting/delighting | slight darkness at outer eye corners |
| AI-20 | Profile photos in the FLAME fit help 4/8 London subjects but clearly hurt 2 (one doubles the nose gap) | Pixel3DMM's own tracking on profiles is unreliable; crop boxes checked and fine | opt-in only (`RHINO_FLAME_PROFILES=1`); profiles unused by default |
| AI-21 | Pixel3DMM worker holds ~2.8 GB GPU memory while the API runs | models kept loaded for speed | fine on the 8 GB RTX 5070; set `RHINO_P3DMM_WORKER=0` to fall back to per-step processes |
| AI-8 | Centerline snap moves nose-area centerline verts (≤0.45 units on test) | validator needs exact equal x | tiny baked geometry change |
| AI-22 | `tools/pixel3dmm/setup.sh` never run on a clean machine | written from the working install's commands and package versions; a full reinstall takes ~40 min | a teammate's first setup may need fixes; the patch was checked with `git apply --check -R` |
| AI-23 | FLAME mesh has no detail beyond FLAME's shape space | a per-vertex normal-map refine (`ai/detail_fit.py`) made the held-out nose gap worse | nose and face detail are only as good as FLAME's 300 shape parameters |
| AI-24 | Soft-tissue drag is a generic elastic membrane with hand-picked constants (decay 8 mm, coupling 0.7) | no clinical soft-tissue/bone ratios or dataset available here | surrounding skin moves ≤ ~1 mm (≈ 20–25 % of the nose edit); plausible look, not a surgical prediction; Python `geometry/deform.py` / server export do not include it |
| AI-25 | FLAME `mm_to_world = 1.0` is the FLAME model's metric size, not a measured calibration | no reference object in the photos | absolute mm values are estimates (head size from the shape fit); FaceVerse stays null |
| AI-26 | Profile metric still relies on uncalibrated 2D silhouette alignment | yaw now bounded ±8° in both search stages; before/after sampling and camera frozen, but true camera poses/scans unavailable | prior loose-yaw numbers are not comparable; some fits hit the new yaw bound |
| AI-27 | Hair shell has holes (skin patches above/behind the ear) on side views | alpha follows the hair probability seen in the 45° photos; unseen/mis-seen texels go transparent | visible on subject 125 at 90°; not fixed yet |
| AI-28 | Three-view-only nose shape remains inaccurate (seen on 125) | optional profile refinement improves held-out silhouette, but no new information exists without a profile; population-average calibration remains off | no-profile path unchanged; profile correction adjusts depth only, not full anatomy |
| AI-29 | Profile refinement generalisation beyond London unverified | 8 development / 12 untouched test subjects, same controlled dataset; no retraining or independent 3D scans | 10/12 test improvements, 2 regressions; right-only uploads and unusual lighting/occlusion need broader validation |

## Open decisions

- Weights licence for `faceverse_v4_2.npy` / `faceverse_resnet50.pth` is not stated upstream; organiser/author clarification needed before any commercial claim.
- Should the baseline mesh use the photo's expression or a zeroed (neutral) expression? (affects AI-4)
- (Team Lead) Scale: FaceVerse models still have `mm_to_world = null` (only tip rotation). FLAME models: decided 2026-12-06, `mm_to_world = 1.0` from FLAME's metric units (AI-25).
- (Team Lead) Width-narrowing flips: fixed on Person 1's `fix/width-deformation-safety` (verified on the real QA mesh: 0 flips at the full negative limits); closes when merged.
- (Team Lead) Accept an explicit centerline vertex list instead of exact-x equality? Would remove AI-8.
- Export units: keep FaceVerse units or rescale (e.g. metres) for the viewer? Currently FaceVerse units, `mm_to_world = null`.
- Promote `RHINO_TEXTURE_SEGMENTATION=selfie_multiclass` to default after more subjects (incl. glasses) are checked?
- (Team Lead) Map `ViewValidationError` to a user-facing input error code? (AI-10; concrete proposal in `ai/HANDOFF.md` §1)
- (Team) Switch the base shape from FaceVerse to FLAME (Pixel3DMM tracking)? Needs topology change for nose regions/masks (Person 1), texture baking on FLAME, and FLAME 2023 Open (CC-BY) instead of the NC FLAME 2023 used in the trial.

## 2026-12-06 — Nose tool ranges widened (contract) + heat map and preview boost

**Change:** Contract ranges widened in `shared/contracts/changes.schema.json`, `geometry/deform.py` LIMITS, `apps/web/src/three/deform.ts` LIMITS and `studio/tools.ts`: hump −6..4 (was −4..2), projection −5..6 (−4..4), rotation −25..15 (−15..15), tip width −6..2 (−3..1), alar −8..4 (−4..2), bridge −4..4 (−2..2). Studio: heat-map button (flame icon; yellow → red up to 2 mm of displacement) and a preview boost segment (Gerçek / Vurgu ×2 / ×3) that only scales the on-screen edit; export and labels keep real mm.
**Logic:** User: edits too weak to see. Measured: width tools move ≤1 mm per side at the old limits. New limits picked by a Python sweep on 8 FLAME jobs: hump −6 and projection −5 pass on all; −7/−6 fail on some; rotation +10 passes, +15 already failed (left at 15, web scales the whole edit down); −20 passes. Widths attenuate a little at the new extremes (tip −6 → 0.72–0.78), which the guard already reports.
**Verification:** pytest 218 passed / 1 skipped; parity (failures []), parity:b 163/163, check:head 10/10, check:soft-tissue, check:bonus-tools, tsc and vite build all pass. Browser (125, FLAME): new slider limits shown, heat map marks the nose (threshold 0.2 mm so soft-tissue drift stays clear), ×3 boost visibly lowers the dorsum in profile.
**Debt:** the contract change affects every consumer of changes.schema.json; teammates must pull it. Docs that quote the old ranges were not updated.

## 2026-12-06 — Studio: region tint no longer hides the edit

**Change:** `StudioPage.tsx` shows the focused tool's teal tint only until the shape changes (`tintOn` drops on every `afterPositions` change, comes back when another tool is focused).
**Logic:** User report "only the blue shadow changes, the model doesn't". Measured on the user's job 067b48d9 (tip +0.8, alar +1.1, bridge +2 mm): the deformation is applied with no attenuation, but it moves 38 vertices by at most 1.0 mm (width is split per side). The unlit 45 % tint flattened the shading over exactly those vertices, so a 1 mm change was invisible and only the tint seemed to move. Lower opacity was rejected: any unlit overlay hides shading.
**Verification:** tsc and vite build pass. Not re-checked in the browser (the page reset to the upload step).
**Debt:** width tools are small by contract (±2 mm total), so they stay subtle on a full-head front view; zoom on the nose to judge them.

## 2026-12-06 — Studio: all 12 sliders now change the model; no silent reset; 6-view sheet

**Change**
- `apps/web/src/three/bonusTools.ts` (new): the six bonus tools (radix, length, columella, nostril flare, deviation fix, supratip) are real preview deformations built from the contract's own nose masks (split by height along the nose; face midline from the head's mean x). Triangle guard (edge 0.25–4×, no flips) with bisection.
- `useEditedModel.ts`: an `UnsafeDeformation` no longer drops the whole edit (the "after" model used to snap back to the original): the six core values are scaled by the largest fraction the mesh guard accepts (bisection) and the panel says "tüm değişiklik: %X uygulandı" (`DeformNotes.tsx`). Bonus fields are added on top, then soft tissue.
- `HeadViewer.tsx`: zoom pressed during a camera-preset animation kept the half-way direction (e.g. "Sol Profil −90°" ended at ~60°); it now keeps the preset's end direction.
- Compare page: "6 Görünümlü Pafta" works (six small before/after canvases); applied-change lists (sidebar + summary) include bonus tools. Bonus-tab note updated.
- `scripts/bonus-tools/check.ts` + `npm run check:bonus-tools`.

**Logic**
- User report: "after a point the settings do not show on the model". Causes found: (1) the six bonus sliders never deformed anything (UI-only); (2) any value combination the triangle guard rejects (measured on a FLAME 125 model: tip rotation +15° alone, 135/729 extreme combos) replaced the whole "after" mesh with the original; (3) small changes on a full-head view are hard to see.
- Scaling the whole request keeps the direction of every edit and stays within the same safety guard as the contract; the contract code (`deform.ts`/`deform.py`) is unchanged, so parity holds. Bonus tools stay out of `changes.schema.json`.

**Verification**
- `tsc` clean; `npm run build` OK; `check:bonus-tools`, `check:soft-tissue`, `check:head` (10/10), `parity:b` (163/163), `parity` (0 failures, venv Python) passed.
- Browser (subject 125, real API job): all six core tools at their limits and all six bonus tools at their limits change the after model (profile + 45° zoom checked), clay/wireframe/bottom views clean, camera presets, zoom, centre, undo after a real drag, reset, undo-of-reset, compare side-by-side/curtain/6-view sheet, export dialog opens. Download buttons not clicked (files). The "+15°" case did not trigger the guard on this particular model, so the scaled-fallback note was not seen in the browser (logic covered by code review + Python sweep only).

**Debt**
- "Fotoğrafla Doğrula" still disabled (photos live in UploadPage state, Codex's area). OBJ export buttons disabled (GLB satisfies the requirement). Zoom centres on the head, not the nose.

## 2026-12-06 — Development servers restarted for user testing

**Change:** On explicit user request, restarted this worktree's API, Pixel3DMM worker and Vite; preserved process environments and `outputs/dev-api` storage. API PID 407336, Vite PID 407337; `RHINO_PROFILE_REFINEMENT=1` explicitly set.
**Logic:** Existing API had loaded the old Python code; restart activates the tested profile correction. No source changes.
**Verification:** `http://127.0.0.1:8000/health` returned HTTP 200, status ok, adapter_configured/available; `http://127.0.0.1:5173/` returned HTTP 200. Model warm-up completion and a fresh reconstruction were not checked in this restart step.
**Debt:** Existing geometry/generalisation limitations unchanged.

## 2026-12-06 — Codex: bounded profile refinement, 20-subject evaluation without test tuning

**Change:** Took over the paused Claude `feat/ai-quality` worktree with explicit user confirmation. Added `ai/profile_refinement.py`: five smooth depth bases, L2 prior, coefficients bounded to 3 mm, strength 0.5 and total displacement ≤1.5 mm; nose-local support, symmetric depth field, X/Y unchanged, triangle quality checks and fallback to baseline. `profile_fit.align` now bounds yaw to ±8° including refinement, returns fixed scoring rows/nose band; evaluator freezes baseline camera/height/rows. FLAME uses a supplied profile after tracking (left preferred, right fallback), default `RHINO_PROFILE_REFINEMENT=1`; absent/unusable profile preserves baseline. The old `RHINO_FLAME_PROFILES=1` tracker experiment remains separate. Profile input no longer accidentally enters joint tracking just because MediaPipe detects it when that flag is off. Texture correspondences stay attached; metadata separates geometry/texture views and reports chosen/unused/rejected profiles. Added batch evaluator and 7 tests (2 metric, 5 refinement/integration helper).

**Logic:** User explicitly allowed profile input and requested protection against overfitting. Network weights remain frozen; this is per-person geometry fitting, not network training. Deterministic subject split established before candidate evaluation: dev 001–008 (8); test 009,012,016,019,022,026,030,033,037,041,044,062 (12). Only left profiles fit the correction; right profiles never enter its parameters or acceptance checks. First dev-only variant excluded the nose from registration, causing misplaced faces (4 wins / 4 losses); rejected. Final registration uses the complete baseline outline and stays fixed after edits. Parameters/code hash locked before running the test split once; no geometry changes after seeing test results. Generic population-average nose shrinkage stays off. Default correction is conservative and reversible via env; limited generalisation is documented, not claimed solved.

**Verification:** Cached three-view fits reused for 20 distinct people and 40 real London profile photos (local dataset, not the template-only `assets/` directory). Final dev right-profile nose RMS 0.7623 → 0.6825 % face height (8/8 better); test 0.9660 → 0.8433 % (12.7 % relative improvement, 10 better / 2 worse; largest regression +0.1078 percentage points). Subject bootstrap 95 % mean-delta interval −0.2158…−0.0360 pp; this is 2D contour agreement, not 3D truth. Overlays visually inspected, including both test regressions. Private report/protocol/JSON/40 overlays/20 before-after geometric GLB pairs in `outputs/profile-refinement-20-final/`; development failures retained separately. Real photos + cached tracking replay through `reconstruct_subject`: profile applied (001, max 0.524 mm, ~0.8 s), texture/export/masks/backend `validate_result` passed; full textured GLB in `outputs/profile-refinement-replay/job001/`. Replay timing contains cached tracker timings, not a fresh tracking run. `pytest` outside sandbox: 211 passed, 1 skipped (opt-in FLAME GPU end-to-end), 40.96 s; initial sandbox run hung at API tests and was interrupted. Changed-file ruff clean. Synthetic tests check identity, absent edge, width/support, triangle safety and missing segmenter. No commit/push, no frontend edits, no server restart.

**Debt:** AI-26 updated, AI-28 remains for three-view-only/complete shape, AI-29 added. Same-dataset 12-person test is preliminary; arbitrary capture conditions, right-only refinement, true 3D anatomy and fresh full FLAME tracking were not validated. Subject 125 not part of these 20 cached models. Existing Claude changes preserved.

## 2026-12-06 — Nose projection calibration turned OFF by default (user review of 125)

**Change**
- `RHINO_NOSE_PROJ_ALPHA` default 0.5 → 0 (`ai/flame_reconstruct.py`, `ai/nose_projection.py`). Code kept; set the variable to turn it back on.

**Logic**
- The user compared subject 125 at 90° with the real profile photo: the model nose looks wrong. A side-by-side render at exactly 90° (private QA) shows the error is the nose *shape*, not its projection: the model's nasion sits deeper and lower, the dorsum is shorter, the tip points down and the columella runs steeply back (acute nasolabial angle); the real nose has a long straight dorsum, a rounded, up-rotated tip and an obtuse nasolabial angle. Pulling the tip back by 1.6 mm made this nose *smaller*, which goes the wrong way visually.
- The photo-side ratio is also less reliable than the previous entry assumed: on 125's left profile the segmentation edge was missing in a strict re-run, and the photo extremes depend on the row seed from the lenient `align`. So the 0.061 → 0.033 gain is not trusted.

**Verification**
- ruff/pytest not re-run for this default change only (the code paths are unchanged; the test passes alpha explicitly). The server I restarted was then replaced at 05:21 by the Codex restart (see that entry); its jobs report `nose_projection_calibration: off`, so the new default is active.

**Debt**
- AI-28 reworded: side-view nose shape (tip rotation / nasion depth) is wrong; no validated fix yet.

## 2026-12-06 — Side views: nose projection calibrated towards the photo average (now OFF by default, see above)

**Change**
- New `ai/nose_projection.py`: scale-free projection ratio P (tip distance from the nasion–subnasale line ÷ that line's length) on the true 90° profile line; `calibrate()` bisects the existing `tip_projection_mm` deformation so P moves `alpha` of the way to the photo average (`RHINO_NOSE_TARGET_P`, default 0.139).
- `ai/flame_reconstruct.py` step 4: runs it after `snap_centerline`, before export; `RHINO_NOSE_PROJ_ALPHA` (default 0.5, 0 = off). Final masks/landmarks are built on the corrected mesh as before. The info goes into `reconstruction_metadata.json` → `nose_projection_calibration` (not into the public `model.json`, whose schema is strict — the first try put it there and the API job failed validation; fixed).
- Test `test_nose_projection_calibration_moves_ratio_towards_target`.

**Logic**
- Measured on 24 London subjects against their real profile photos (never inputs): model mean P 0.192, photo mean 0.139; model–photo correlation 0.11 (the tracker barely follows the person); the two photos of one person agree to sd 0.039. So the earlier note "125 projects too little" was wrong — that came from extremes that picked the mouth or forehead.
- With no per-person signal, shrinking towards the mean is the best available move. Leave-one-subject-out: alpha 0.5 → mean |error| 0.061 → 0.033, 18/24 better, 1 worse; alpha 1.0 has lower mean error (0.019) but 5/24 worse, so 0.5 was chosen as the safe default.
- Rejected: MediaPipe 45° landmarks as a depth signal (correlation −0.05 over 102 subjects).

**Verification**
- ruff clean; pytest 204 passed, 1 skipped.
- Real API job on subject 125 (3 photos + hair): ready, 99 s (first job after restart, worker warm-up). Calibration: P 0.183 → 0.161 (tip −1.6 mm); photos 0.139 / 0.129. Calibration time is inside `glb_export_ms` (0.8 s).
- The lenient `align` overlay (AI-26) for 125 does not show it as better (nose gap 1.01/0.95 → 1.29/1.10 %) because it re-fits yaw up to its 28° bound; the strict 90° ratio is the measure used here.
- Not done: browser check of the 90° view after the change.

**Debt**
- AI-28 (new).

## 2026-12-06 — Texture on the GPU; no seam where the photos end; side-view findings

**Change**
- `ai/texture_projection.py`: the per-texel work of `bake_texture` now runs in torch on CUDA (`_bake_texture_torch`):
  - interpolation, z-buffer test, photo/mask sampling, colour balance and blending;
  - `RHINO_TEXTURE_GPU=0` keeps the NumPy path, which stays the reference;
  - shared helpers `_view_masks` and `_pad_islands`.
- New `extend_fill_px` (`_extend_fill`): unseen texels on the head island take the photo colours pushed outwards (push-pull pyramid over texels with conf > 0.9), fading into the flat skin fill over that many texels. Eyeballs and other small islands keep the flat fill.
  - `flame_reconstruct` uses it via `RHINO_EXTEND_FILL_PX=120`.
- Tests:
  - CPU↔GPU parity (± 1 level, equal stats);
  - extend fill (no seam, fades, small islands untouched).

**Logic**
- Profile showed `bake_texture` at 7.3 s of the 8 s texture stage, all in NumPy per-texel maths over ~2.5 M texels. The Sim3DR z-buffer (0.08 s) and cv2 steps stay on the CPU.
- The temple line in the user's screenshot was the jump from photo colour to the flat median skin fill. The smooth extension removes it without inventing detail.

**Verification**
- Subject 001 bake: 7.34 s → 1.04 s; the full texture stage is 8.0 s → 1.5 s, or 2.0 s with the fill.
- GPU vs NumPy:
  - 0.0073 % of texels differ (one texel by 11 levels, the rest ≤ 2);
  - 1 generated-mask texel differs.
- Real API jobs (london_001, hair on): texture 1.8–1.9 s; total 39–44 s (was ~45–51 s).
- Albedo before/after checked visually: the seam is gone and the eyeballs are clean.
- `pytest`: 203 passed, 1 skipped. `ruff` clean.
- Side views:
  - the user's screenshot is London 125;
  - rebuilt with hair on; 90° compared with the reference profile photos.

**Findings (not fixed)**
- AI-26: the profile metric is too lenient.
- AI-27: holes in the hair.
- (Corrected in the next entry: with a fixed landmark definition the FLAME nose projects too *far* on average, not too little.)
- Profile-tool grid fit: stopped after 1 of 16 fits (7.7 min per fit, held-out nose 0.60 → 0.80).
- MediaPipe nose-landmark tool fit, 8 subjects, held-out nose 0.89 → 1.15: rejected. MediaPipe and FLAME nose points also have fixed definition offsets (alare ≈ 8 %, subnasale ≈ 5 % of face height).

**Debt**
- AI-26, AI-27.
- Nothing committed (user: no git operations).

## 2026-12-06 — Nose edits live on real FLAME models; surrounding soft-tissue follow-through

**Change**
- `ai/flame_reconstruct.py`: the FLAME pipeline now writes `scale = {mm_to_world: 1.0, source: "other"}`, with notes saying it is the FLAME metric model and the size is not calibrated. User decision on 2026-12-06: FLAME only, FaceVerse stays null.
  - Before this, all five mm tools were blocked on real models (`ScaleUnavailable`); only tip rotation changed the mesh.
  - Now all six tools edit the textured model live in the single view ("Tek Görünüm", the default).
- New `apps/web/src/three/softTissue.ts`: skin around the nose follows the edit.
  - Model: an elastic membrane pinned to the nose core (summed mask weight ≥ 0.5), relaxed elsewhere with `(κI + L)s = 0`, using 1/|e|² weights and κ = 1/decay².
  - Output: `out = d + (1 − w)·coupling·(s − d)` outside the core.
  - UV-seam duplicates are welded, so seams stay closed. Disconnected parts (eyes) are untouched.
  - Solver: SOR sweeps, warm-started between slider moves.
- Wiring:
  - `useEditedModel` applies it after the contract deformation.
  - Store flag `softTissue` (default on), with a checkbox "Çevre doku etkisi (yaklaşık)" in `ToolPanel`.
  - The compare page and the GLB export use the same positions.
- `npm run check:soft-tissue` (`scripts/soft-tissue/check.ts`): synthetic surface checks.

**Logic**
- The nose masks fade to 0 at their edge, so the contract deformation never touches the lip or cheek.
- I rejected a screened-Poisson blur of the edit: the skin moved only 0.05 mm. Pinning to the core gives a smooth, gradual fade.
- `deform.ts` was left unchanged, so Python parity (`npm run parity`) is not affected; the drag is an optional layer on top.

**Verification**
- `npm run check:soft-tissue` passes:
  - no edit means no change;
  - the full-weight nose keeps the exact edit;
  - the drag fades with distance;
  - seam copies move together;
  - disconnected parts stay put;
  - mirror-symmetric to within 3 %;
  - converged to within 0.02 mm of a 3000-sweep solve.
- `tsc` clean.
- Real London 001 FLAME mesh (5118 vertices, Python-deformed, then the TS drag in node):

  | Measure | Result |
  |---|---|
  | Build | 16 ms |
  | Per slider move | 2–7 ms |
  | Nose core changed | 0.0000 mm |
  | Flipped faces | 0 |
  | Max skin move outside the nose, hump −4 mm | 0.57 mm |
  | tip projection +3 mm | 0.77 mm |
  | alar width −3 mm | 0.35 mm |
  | tip rotation +10° | 1.04 mm |

  The settings were chosen from a sweep of 6/0.5, 8/0.7 and 10/0.8.
- API job: `model.scale.mm_to_world = 1.0` passes the contract.
- Browser (studio):
  - all six tools enabled;
  - hump, projection, alar and rotation applied live in the single view;
  - no console errors.
  - The on/off difference is subtle at normal zoom.
- `pytest`: 201 passed, 1 skipped. `ruff` clean.

**Debt**
- AI-24, AI-25.
- Not done:
  - per-unit clinical ratios, for example upper lip vs tip rotation;
  - the same drag on the server-side export path.
- Nothing committed (user: no git operations).

## 2026-12-06 — Rejected normal-map detail fit; Pixel3DMM setup files; licence register

**Change**
- `ai/detail_fit.py` (not wired): offsets each face vertex along its normal to match Pixel3DMM's predicted normal maps (visible, front-facing samples), with Laplacian and size limits, at most 4 mm.
- `TrackingResult.crops` now keeps our square crop for each view.
- `tools/pixel3dmm/`: `setup.sh`, `env.sh`, `pixel3dmm-local.patch` (our 4 upstream edits) and a README, so the out-of-repo install can be repeated.
- README: "Third-party models and licences" section.
- `docs/licenses.md`: rows for Pixel3DMM (CC BY-NC 4.0, checkpoint SHA-256), FLAME 2023 Open (CC-BY-4.0, SHA-256) and the preprocessing weights.

**Logic**
- FLAME's shape space is coarse, so I tested detail from the normal maps.
- It was scored on the held-out profiles, which the fit never sees.

**Verification**
- Profile gap in % of face height, cached tracking of London subjects 001–004:

  | Setting | Whole line | Nose |
  |---|---|---|
  | Baseline | 1.135 | 0.912 |
  | lap 4000, mag 20 | 1.112 | 1.144 |
  | lap 1500, mag 50 | 1.145 | 1.152 |
  | lap 10000, mag 200 | 1.075 | 1.061 |

  The nose got worse in every setting (subject 004 right profile +0.73), so it is rejected and not added to the pipeline.
- The profile-silhouette term in the detail fit was skipped, since the refine itself did not help.
- `setup.sh` and `env.sh`: `bash -n` passes. The patch reverse-applies cleanly to the installed clone. Not run from scratch.
- `pytest`: 201 passed, 1 skipped. `ruff` clean. API server restarted (flame pipeline).

**Debt**
- AI-22, AI-23.
- Iris/sclera eye texture was not done (time).
- Nothing committed: the user asked for no git operations.

## 2026-12-06 — Speed: persistent Pixel3DMM worker (~150 s -> ~55 s); quality: held-out metric, front-priority texture

**Change**
- New `ai/pixel3dmm_worker.py`: runs in the Pixel3DMM venv and keeps its models loaded between jobs. It runs the same steps as the upstream scripts (crop, face parsing, normal net, UV net, tracking), without MICA (unused) and without the debug video.
- `ai/flame_tracking.WORKER`: starts the worker, then runs a warm-up on Pixel3DMM's own sample images with the real tracker settings (10 iterations), so torch.compile graphs are ready. A crashed worker is restarted once. `RHINO_P3DMM_WORKER=0` restores the old per-step subprocesses.
- `services/api/compose_ai.py` starts the worker in the background when `RHINO_PIPELINE=flame`.
- Tracking defaults are now 300 per-view + 600 joint iterations (was 1000 joint). Hair fit: 80 steps (was 200), with a precomputed smoothing matrix. Photos over 2048 px (phones) are downscaled at load.
- Texture: `bake_texture(front_priority=…)`; FLAME uses 0.85, so the 45° photos only fill where the front sees poorly.
- Experiment, off by default: profile photos join the fit (`RHINO_FLAME_PROFILES=1`), with the crop box from face-skin segmentation (`landmarks.profile_box`).
- New `scripts/eval_flame.py`: held-out profile gap in % of glabella–chin height, whole line and nose band, on the London set.
- Trial clone patches (outside the repo): a missing MICA folder means zero shape; `PIXEL3DMM_NO_VIDEO`. Listed in `~/workspace/pixel3dmm-trial/CLEANUP.md`.

**Logic**
- Most of the time went to process start-up and model loading. There were 6 Python processes per job, and about 47 s was loading or one-time set-up. A long-lived worker removes that without touching the method.
- The iteration cut was chosen on held-out numbers; cutting more was rejected.
- Profiles stay off because the result is mixed.

**Verification**
- Eval (8 London subjects, left/right profile held out). Repeat run noise is about 0.02–0.09 per subject.

  | setting | tracking | whole line L/R | nose L/R |
  |---|---|---|---|
  | baseline 300/1000 | 45.3 s | 1.11 / 1.02 | 0.81 / 0.83 |
  | repeat | 44.8 s | 1.10 / 1.02 | 0.81 / 0.85 |
  | 150/500 | 30.8 s | 1.17 / 1.05 | 0.98 / 0.87 (rejected) |
  | 300/600 (new default) | 34.3 s | 1.15 / 1.06 | 0.90 / 0.79 |
  | + right profile in fit | 50.6 s | 1.11 / – | 0.86 / – (median 0.64, but 004 and 008 worse) |

- Real API on the user's QA phone photos (12 MP), hair on:
  - first job after a warm start: 54.5 s (tracking 27.5, texture 9.3, hair 9.4);
  - later job: 50.8 s;
  - hair off: 39.3 s.
  - Before this work: ~150 s.
- Without the warm-up the first job took 82 s; with a warm-up using different tracker settings it was still 82 s, so the settings must match.
- `pytest tests`: 201 passed, 1 skipped (new: profile box, photo cap, front priority, hair_mesh API option). `ruff`: clean.
- Stopping the API stops the worker (GPU back to 49 MiB).
- Not verified: front priority beyond the 3-subject render sheet; texture resolution unchanged (2048 already matches the photo detail on the face).

**Debt**: AI-20, AI-21.

## 2026-12-06 — Hair mesh as a user option; wider hair patch; checked in the browser

**Change**
- New form field `hair_mesh` (default false) on `POST /api/v1/reconstruct`. It is passed to the adapter only when true, so existing adapters are unaffected.
- `FaceVerseAdapter` and `FlameAdapter` take a `hair_mesh` parameter. When it is off: no `hair.glb` and a bald head; the scalp keeps the skin colour.
- Web: a "Saçı ayrı 3D model olarak üret" checkbox on the upload page, checked by default; `client.uploadReconstruction(files, consent, hairMesh)`.
- `hair_shell.shell_region` now also covers the temples/sideburns (outside the eye width, above subnasale) and the nape (back half, down to about 3 cm below subnasale). The photo alpha now draws the hairline instead of the patch's triangle edge.

**Verification**
- `pytest tests`: 195 passed, 1 skipped; plus 3 new API parametrised cases (`test_hair_mesh_option_reaches_adapter_only_when_requested`), and `test_api.py` 26 passed.
- `tsc`: clean.
- Browser (localhost:5173, API mode, london_007 uploaded through the UI with hair on): ready in 148.7 s. The hair shows on the head in Doku mode, from the front, the right profile and the left 45°.
- Sheet render after the wider patch (004/007/025): hairline follows the photos at the temples, ears and nape.
- Not verified: the wider patch in the browser (verified with the sheet only); the hair-off path in the browser (the code path is the same as before the hair work).

## 2026-12-06 — FLAME pipeline: eyes from the front fit, skin-only head texture, hair as its own mesh

**Change**
- `ai/flame_tracking.py`: the export shape is now the front view's own fitted mesh (its eyelids and gaze), not the neutral canonical shape. Added a `ViewCamera` per view: a Kabsch fit over non-eye vertices, combined with the head pose, camera and crops.
- `ai/flame_reconstruct.py`: the head texture is skin only. Scalp hair masks and the hair-colour fill are gone; the 45° views take face-skin pixels only. With `RHINO_HAIR_SHELL=1` (default) it writes `hair.glb` and adds the `hair_glb` artifact.
- New `ai/hair_shell.py`: the FLAME scalp/forehead patch (nothing below the nose tip, no neck) is duplicated. It is pushed out along normals by a smooth (neighbour-averaged) offset so that its outline matches the Selfie Multiclass head+hair outline in all 3 photos. It is textured from hair pixels only. Alpha comes per texel from the photos' hair probability; unseen parts are hair if the person has hair. Export: RGBA, alphaMode MASK, double-sided.
- `services/api/results.py`: optional `hair_glb` (.glb) artifact.
- Web, `modelSource.ts`: fetches `hair_glb` if present; failure is a warning only.
- Web, `HeadViewer.tsx`: draws hair as a child of the before and after meshes, in texture mode only.

**Logic**
- The dark patches came from hair pixels and the hair median painted onto the FLAME scalp, which has no hair volume.
- A separate shell gives volume and a photo hairline, and leaves the editable head contract (one primitive) unchanged.
- Rejected: hair as part of the head GLB, because the web app requires exactly one mesh and the masks bind to vertex order.

**Verification**
- London 004/007/025 render sheet (private, `outputs/flame-dev2/sheet.jpg`): no hood over the neck; hair volume and colour follow the photos; eyes natural.
- `ruff`: clean. `pytest tests`: 194 passed, 1 skipped. `test_ai_flame`: 6 passed, 1 skipped (new hair-region test). `tsc --noEmit`: clean.
- Real API (`RHINO_PIPELINE=flame`, london_007): ready in 150.9 s, passes `validate_result`, `hair.glb` served (HTTP 200).
- Not verified: the hair actually shown in the browser viewer.

**Debt**: AI-16..19 (above).

## 2026-12-06 — TRIAL (outside repo): Pixel3DMM / FLAME on 3 London subjects
- **Change:** No repo code changed. Installed Pixel3DMM (CC BY-NC) in an isolated folder `~/workspace/pixel3dmm-trial/` (own venv, torch 2.7.1+cu128, CUDA 12.8 nvcc via micromamba, pytorch3d + nvdiffrast built for sm_120). Ran preprocessing → normals/UV nets → multi-image FLAME tracking (`track.py`, FLAME 2023 NC, `is_discontinuous=True`) on london_004/007/025 (5 views each). Removal steps in the trial's `CLEANUP.md`.
- **Logic:** FaceVerse regressor gives near-mean, round faces (identity norm ~1.1, w/h ≈ 1.0); fitting harder inside FaceVerse breaks the face. FLAME + Pixel3DMM normal/UV priors is the strongest open option found.
- **Verification:** All 3 runs completed (exit 0). Time without first-run downloads: preprocessing 33–34 s, normals 12–13 s, UV 13 s, tracking 193–201 s → ~4.3 min/subject (first run 411 s preprocessing incl. downloads). Visual grey-shape sheet (`outputs/visual10/flame_cmp3.jpg`, private): FLAME faces are oval/longer and differ per person; FaceVerse is round and near-identical. Visual judgement on 3 subjects only; no metric run; not integrated into the API.
- **Debt:** Not integrated (topology, texture, nose masks). Trial used NC FLAME 2023 and needs FLAME 2023 Open for the hackathon. `network_inference.py` patched in the trial clone to allowlist omegaconf classes for torch ≥ 2.6 `weights_only` loading.

## 2026-12-05 — EXPERIMENT (branch feat/ai-quality, local): profile-silhouette shape refinement + head/hair silhouette fit

**Change:** New `ai/profile_fit.py` (facial profile line from the Selfie Multiclass person mask, scaled-orthographic placement by grid search, differentiable `ProfileLoss`), `ai/multiview_fit.py` (`MultiViewShapeFitter`: landmark fit with optional extra loss, front-identity anchor `w_id_net`, `freeze_shape` pose-only mode), `ai/head_fit.py` (scalar normal displacement of non-face scalp vertices, low-pass + Laplacian prior, fitted to head+hair silhouettes; Sim3DR mask raster). Flags (default off): `RHINO_GEOMETRY_FIT=multiview` = shape from the FRONT network fit, refined by profile silhouettes when profile photos come with the request, anchored to the front identity (`geometry_source` `front_view_fit` / `front_view_fit_profile_refined`); `RHINO_HEAD_FIT=silhouette` (needs the geometry flag) = scalp fit to front/45/profile silhouettes, texture through each view's own network mesh + scalp displacement, head+hair (face-skin + hair classes, no neck) photo masks, profile photos as texture views, unseen scalp filled with median front hair colour. `bake_texture(extra_photo_masks=)`; silhouette-only views with no landmarks get an empty hull. Eval scripts `scripts/eval_geometry_fit.py`, `scripts/eval_head_fit.py`; tests `tests/test_ai_geometry_fit.py` + smoke tests.
**Logic:** First design fitted ONE identity to MediaPipe landmarks of all three photos. London held-out numbers favoured it (40 subjects: LOO NME 40/40 wins, right-profile RMS 1.48 → 1.29 %), but on the real QA photos it made the face heavier (jaw, lips, nose): MediaPipe landmarks on turned heads carry MediaPipe's own average-face prior, and the metric is the same landmark model, so it cannot see this (AI-14). Turning off oval landmarks, freezing expression and dropping nose weight did not fix it. Rejected; now the 45° photos contribute no shape. Profile silhouettes are real outline data with no learned prior, so they are the only shape refinement. Texture through a shared reprojected shape left a dark jaw seam in the 45° view (photo jaw shadow landing on the model cheek); a face-skin/hair segmentation gate did not remove it; using each photo's own network mesh (as production does) did, and needs no gate. Head mask for texture excludes body skin (neck), which removed dark chin patches.
**Verification:** `pytest -q` 189 passed, `ruff check .` clean. London Face Set (CC BY 4.0) held-out subjects 004–023, left profile as input, right profile never seen: right-profile RMS gap 1.61 → 0.93 % of glabella–chin height (20/20 better), nose band 1.46 → 0.83 % (19/20), +3.7 s. Head fit, 20 held-out subjects (004–025, right profile held out): IoU 0.749 → 0.856 (3 photos) → 0.871 (+ left profile), chamfer 10.19 → 5.71 → 4.95 %, wins 17/20 and 19/20 (measured before the texture changes in this entry; geometry path unchanged). QA photos (one real subject, front + 2×45°, no profiles), renders at 0/±40/90/180°: geometry flag alone is now identical to production (texture photo fraction 17.18 % both; same face); with head fit, hair shell follows the photo outlines in all three views (overlay checked), no jaw seam, photo fraction 34.1 %, total 19.5 s warm vs 7.8 s. Real API run through the dev server not repeated after the last change. Outputs with real faces stay in gitignored `outputs/`.
**Debt:** AI-12, AI-13, AI-14, AI-15. Profile refinement verified only on London (studio photos); QA set has no profile photos. Not committed, not pushed.

## 2026-12-05 — Integration readiness: one AI candidate branch, real API end-to-end, output verifier

**Change:** Selected `experiment/texture-segmentation` as the single AI integration candidate. Metadata `multiview_fusion` is now `off` instead of `not_implemented` (the experimental code exists, default is off), plus explicit `geometry_views: ["front"]` and `texture_views`. New `scripts/verify_ai_output.py` (26 checks on a real output dir). `ai/HANDOFF.md` rewritten for integration (error mapping table and API recommendation, flag table, real-photo timings, forward check). No change to `services/`, `geometry/`, `shared/`, `apps/`.
**Logic:** History is linear: `integration` 204d83f → ee8ad4d → cef930e (= `origin/feat/ai-reconstruction`) → 3126a14 (= `origin/experiment/texture-segmentation`); the experiment branch is 0 behind integration and a strict superset of the feature branch, so no cherry-pick, merge or new branch was needed. Both remote branches kept. Nobody else reads `multiview_fusion` (grepped integration, web-viewer and width-safety branches), so the value change is safe. Two first-draft verifier checks were wrong and were corrected, not loosened silently: the GLB has nodes `world`→`head` (one scene, one mesh instance, no transforms, which the backend loader accepts), and pair y/z differences are the subject's real asymmetry (pairs equal FaceVerse `symm`, mean-shape mirror error 0.0).
**Verification:** Existing venv (not a clean install): Python 3.9.25, `uv pip check` OK, `ai.env_check` RTX 5070 Laptop sm_120 OK. `pytest -q` 114 passed (AI files 24 passed); `ruff check` clean; `ruff format --check` clean except Team Lead's `docs/ai-backend-handoff.md` (untouched). Real adapter injected into `create_app`, QA photos posted through `/api/v1/reconstruct` with TestClient: job `ready` in 10.6 s (model warm), six tools, scale null, all 7 result URLs 200; swapped 45° photos → `reconstruction_failed` (redacted) in 0.9 s. `verify_ai_output.py` on that job: 26/26. Temporary local merge with `origin/fix/width-deformation-safety`: clean, 163 passed, real-mesh width tools at −3/−2/−4 → 0 flipped faces, 0 crossing pairs; temp worktree removed, nothing pushed from it.
**Debt:** AI-10 (needs Person 1), frontend E2E not run, profiles/glasses untested, scale null.

## 2026-12-05 — EXPERIMENT: Selfie Multiclass skin segmentation for texture (branch experiment/texture-segmentation)

**Change:** New `ai/segmentation.py` (local-file MediaPipe Selfie Multiclass, label order checked at load, soft face-skin weight). `view_samples`/`bake_texture` take an optional segmentation weight on top of the landmark hull; stats add `rejected_seg` and per-class sample counts. Flag `RHINO_TEXTURE_SEGMENTATION=off|selfie_multiclass` (default off); missing model with flag on → `AdapterUnavailable("checkpoint_missing")`. `scripts/texture_mask_comparison.py` runs modes A (no mask, QA only) / B (hull, production) / C (hull + segmentation) on the same fits. Licence row added. 10 new tests.
**Logic:** Class order verified twice: embedded `labels.txt` in the .tflite and the model card appendix (background, hair, body-skin, face-skin, clothes, others); licence Apache 2.0 stated on the card. Only face-skin is accepted: FaceVerse `parsing` has no scalp/hair region (ears, eyes, brows, lips, nose, skin only; `face_mask` complement is the whole rest of the head incl. neck/back), so projecting hair would need a hand-made geometric mask, which the brief forbids; body-skin stays out because ears/neck are excluded by `photo_region` (team decision). Soft smoothstep 0.3–0.7 instead of argmax so borders fade into fallback. On the QA photos, brows, eyes and lips are face-skin, earrings are "others", temple hair is "hair". Segmenter output is already at photo resolution (checked; probabilities sum to 1).
**Verification:** QA photos, same fits: A 36.7 % photo (earrings on jaw/neck), B 17.18 %, C 16.98 %; per-view texels B 315 879 / 277 406 / 280 807 → C 314 298 / 269 081 / 266 961; extra samples rejected by segmentation 1 581 / 8 325 / 13 846 (front / right_45 / left_45); visible in-region sample classes left_45: face-skin 300 282, hair 270 348, body-skin 40 915, background 13 425, others 2 853. Renders: temple band strongly reduced, no earring/jaw/background leak, face texture intact; hair still model colour. No glasses in the QA set → glasses policy (rejected as "others") untested on real data. Real adapter with flag: `validate_result` OK, `vertex_order_hash`, topology, masks, landmarks, `width_pairs`, pivot identical to the default run. Timing: segmentation 1.4 s for 3 views, texture 9.6 s, total 16.1 s cold, VRAM 258 MB, RAM 4.3 GB (was 2.9). `pytest` 114 passed; `ruff check` clean; format clean except Team Lead's `docs/ai-backend-handoff.md` (not touched).
**Debt:** AI-9 (default still hull-only), AI-11 (RAM). One subject, no glasses, no profile photos. Not merged anywhere.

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
