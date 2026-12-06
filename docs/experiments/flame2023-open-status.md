# FLAME 2023 Open migration status

## WP0: baseline, SHA and privacy

Isolated branch `experiment/flame2023-open-pipeline`, checkout
`/Users/berkan/.codex/worktrees/flame2023-open-pipeline/3d-rhinoplasty-simulator`.
Fetched origin on 5 December 2026. `origin/integration-ai-combined` remains
`4ff360a5125ae4e402dcae5ec51a8b99bcb8f820`; `origin/integration` is
`204d83f9538d6004cf48b40da6d4aca2917f245f`, an ancestor of the selected integration.
No integration/main merge or modifications to other worktrees. The original
frontend-deformation worktree was dirty and is preserved.

Reviewed Stage A at `0e479e450b7252a11cd1954d8d25ea342703756a` read-only.
Ported strategies, not FaceVerse topology/code: shared identity, separate nuisance,
robust normalized residuals, face budget rollback and scoring-only holdout.
Legacy FaceVerse is preserved separately; no silent production fallback is allowed.

Architecture map: `ai/reconstruct.py` is the legacy front-geometry FaceVerse route;
`services/api/compose_ai.py` owns lazy composition; `geometry/` binds masks to exact
reloaded buffers; `shared/contracts/` validates indexed textured output; `apps/web/`
already contains six views, immutable deformation, undo/reset, split/wipe and exports.
New code lives in `ai/flame2023/`, retaining the API return contract.

Official local asset is read in place at `~/Models/FLAME2023/flame2023_Open.pkl`:
SHA-256 `e75a0990728ba038c7da2a420ae4396f7ddd7781366c13026066c5b24f127623`.
The supplied filename, matching package README and embedded SUPR expression metadata
support the Open version. The official site names the same filename and Open license;
no independently published publisher checksum was found. The hash pins these exact
local bytes; it is not a claim of cryptographic publisher attestation.

Official model license: https://flame.is.tue.mpg.de/modellicense.html (Open section),
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. Academic versions have different
terms. No upstream landmark embeddings, masks, UVs or texture assets were imported.
London dataset inventory and citation are in `docs/data/london-face-set.md`.

The user-supplied master prompt is the execution specification. A 13-page local
`~/Downloads/Hackathon_3D_Burun_Yarisma_Raporu.pdf` was read; the exact `(3)` filename
was not present. Its F1–F19, 40/30/20/10 scoring, six tools and 6 December 12:30 freeze
match the master prompt. It remains outside Git. This filename difference is recorded,
not silently represented as a verified identical PDF version.

## WP1: real asset decoder

Actual arrays: template 5023×3, faces 9976×3, combined basis 5023×3×400,
pose basis 5023×3×36, regressor 5×5023, skinning 5023×5, joint tree 2×5.
Embedded `supr_expression_metadata` says `expr_components=last_100`, `n_expr=100`:
300 identity + 100 Open expression components. Five joints, parent order checked.
UV absent. Coordinate units not proven; `mm_to_world=null`.

Independent differentiable blend-shape/pose-corrective/LBS implementation; no MICA,
DECA, EMOCA or FaceVerse decoder code copied. Restricted numerical pickle reader,
exact filename/hash gate, schema/finite/weights/tree checks. Real forward at zero
pose reproduces the template, gradients are finite. Known synthetic perturbations
change geometry while preserving indices.

Initial test command (separate Python 3.11.18 / Torch 2.7.1 environment):
`FLAME_MODEL_PATH=... /tmp/rhino-flame-venv/bin/python -m pytest tests/test_flame2023.py -q`
Result: **7 passed, 0 failed, 0 skipped** (5.53 s). One test uses the actual asset;
remaining tests are explicitly synthetic. This is not real-photo fitting evidence.

Private template QA: `/tmp/flame2023-private/template/` contains six standard views,
identity/expression perturbation sheet and offline `surface_picker.html`. Actual
template has zero collapsed triangles; minimum area 3.67e-8 in unverified model units.
CPU QA run 6.13 s including 12 renders; not inference latency. No VRAM/RTX measurement.
No true 3D accuracy or A/B/C real-subject result exists yet.

## Remaining acceptance gates

WP2: approve surface correspondences and 2D visibility after overlay review; calibrate
yaw sign from the dataset. WP3: run real A/B/C with a held-out view and fixed nuisance
policy. WP4: supply reviewed FLAME ROI/mirror pairs and six anatomical vertex references;
no guessed vertex IDs. WP5: inspect real-photo UV charts/coverage and seams. WP6–7:
real API→GLB→editable viewer gate requires all reviewed assets; never publish template
as a reconstructed participant. WP8: RTX 5070 cold/warm and upload-to-editable timing
requires access to the actual NVIDIA host. Residual remains off without independent
registered 3D evidence. Optional video is not implemented.

Do not declare the end-to-end goal complete until all these gates pass.

## WP2–WP7 initial local evidence (MediaPipe 0.10.20, 6 December 2026)

The earlier remaining-gate list describes acceptance, not missing implementation:
code is now present for local MediaPipe observation/quality/pose checks, reviewed
barycentric mapping, shared-identity staged optimization, bounded optional residual,
reviewed ROI import, CPU z-buffer visibility, generated UV charts, own-photo blending,
embedded-texture GLB roundtrip, final-buffer region binding and lazy FLAME API composition.
The frontend change only replaces fake API percentages with stage numbers; existing
six-tool/camera/compare/export code is preserved and regression-tested.

All 510 images were preprocessed in 8.24 s on Apple M4. One face in all 306 required
front/oblique images; 26 of 204 profiles yielded detections; 178 profiles had no face.
After calibrating yaw polarity from all 102 triplets, five additional profiles fail
angle checks: 183 total rejected images, all optional profiles. Raw yaw medians:
front −0.344°, right45 +36.121°, left45 −35.510°. These are detector estimates, not
calibrated photo angles; nominal labels remain priors. Twelve development contact
sheets and a manual 16-point 2D panel support review. Profile coverage is insufficient
for a claimed five-view acceptance benchmark.

Berkan explicitly owns correspondence/ROI approval. Private candidates for all six
nasal points, face anchors and colored geodesic ROIs are generated on the actual
model surface. All remain `unverified`. Mirror hypotheses are geometric candidates,
not established topology pairs. CLI diagnostics accept an explicit unverified flag;
production never does. Surface/2D panels were exercised in local Chrome: 13 points,
six views, unverified draft export, hidden manual points default invisible, zero JS
errors, external requests blocked. No point/ROI annotations or generated artifacts
are committed.

### Real London diagnostic, not acceptance evidence

Three development identities, fixed seed/config, 160 total steps per A/B/C. Left45
is excluded from optimization. A uses front; B/C use front+right45. Fixed holdout
nuisance is initialized from detector/template alignment before fitting, identical
across candidates. It confounds pose/camera and geometry error. These numbers use
unreviewed correspondence and self-occlusion weights, and are not reliable anatomical
nose metrics or true 3D accuracy. No locked-test tuning or scan supervision occurred.

| Diagnostic | Mean holdout face NME/IOD | Mean holdout nose NME/IOD |
|---|---:|---:|
| A front only | 0.179457 | 0.098784 |
| B shared identity | 0.172289 | 0.082012 |
| C nose weighted | 0.171360 | 0.083580 |

C does not improve nasal error over B in this small diagnostic. Production therefore
uses generic shared-identity fitting by default; `FLAME_ENABLE_NOSE_AWARE=1` additionally
requires reviewed holdout evidence in the mapping. `FLAME_FIT_CONFIG` controls stages,
weights/priors/budget and is recorded. No residual is enabled or trained.

Separately refitted all three required views per person produced person-conditioned
FLAME geometry and photo-textured GLBs. Per-subject coefficients/descriptors differ;
this is not a template-only export. Current UV bake has 62.42%, 63.61%, 63.14% photo
coverage of occupied texels; remaining texels are explicitly gray/unobserved. Inspect
hair/ear/back-head boundaries, nostrils and neck/shirt projection. It is not complete
texture or independently approved likeness.

Latest CPU run: 48.13 s total for three A/B/C evaluations, three additional full-view
fits/textures/exports and QA renders; peak process RAM 974.4 MiB. A fits 0.29–0.71 s,
B 0.54–0.60 s, C 0.55–0.59 s at this 160-step workload; texture/export ~7 s/person.
These exclude upload-to-editable viewer timing and cannot establish the speed bonus.
One-person MPS A/B/C plus full-view output: 31.50 s, peak process RAM 1237.6 MiB;
A/B/C fitting 5.50/5.26/3.41 s. MPS model forward/backward smoke: finite output and
all parameter gradients, shape 3×5023×3, 3.65 s including initialization, 26.0 MiB
current MPS allocation (not peak VRAM). CUDA/RTX 5070: **not measured**; Berkan will
run C's handoff later. CPU is the recommended local small-fit device.

Private artifacts:
- `/tmp/flame2023-private/inventory.json`, `manifest.json`, `environment.json`.
- `/tmp/flame2023-private/london-qa/index.html` (12×5 contact sheet QA).
- `/tmp/flame2023-private/nose-review/index.html`, `surface_picker.html`, six point sheets,
  `manual_2d_subject_037b30ed455e.html`.
- `/tmp/flame2023-private/benchmark-cpu-v2-unverified/report.json`, per-subject A/B/C
  reprojection overlays, geometry sheets, fullview_UNVERIFIED.glb and photo atlas.
- `/tmp/flame2023-private/benchmark-mps-unverified/` and `mps-smoke.json`.

### Local verification

Full Python suite: **188 passed, 2 skipped**, zero failures (the two unavailable legacy
assets: FaceVerse checkpoint and selfie multiclass segmentation model). Real Open
asset test is included, not skipped. One expected synthetic width-attenuation warning.
Explicit lint covers new AI modules even though the older root config excludes `ai/`.
Frontend build passes; deformation parity **346/346**, zero failures. Local Chrome
suite passes **31 exports**, invalid-GLB rejection, undo/reset, immutable baseline,
null-scale guard, stale masks, API retry/no-demo-fallback and nine responsive screen
checks. These browser acceptance artifacts are synthetic, not real FLAME six-tool proof.

Mac wheel packaging caveat: `uv pip check` flags MediaPipe 0.10.20 as built for a
different platform: its installed WHEEL metadata says x86_64, while the official
universal2 wheel's actual extension contains both arm64 and x86_64. Actual native
arm64 preprocessing/tests work; no wheel metadata was patched. The snapshot is not
a claim that this packaging diagnostic passed. New clean-environment production
acceptance and C's Linux/CUDA wheel check remain required.

See `docs/flame2023-open-runbook.md` for reproduction, review file formats, GPU handoff
and remaining acceptance gates; `docs/flame2023-open-licenses.md` records model/data,
auxiliary weights/code and QA-only PDF license boundaries. No overall completion is
claimed while reviewer, scale, real product and RTX acceptance gates remain open.


## Native ARM64 runtime and provenance follow-up

Code commit `16440a7` follows `198c09c` (asset audit), `c5b4d38` (decoder/fitter),
`0e41c87` (texture/API) and `32e5158` (QA/benchmark). Branch remains
`experiment/flame2023-open-pipeline` in the same isolated worktree. No other worktree
was changed; original frontend-deformation dirty state and both original asset hashes
were checked again and preserved.

The earlier wheel packaging caveat is resolved for current development: a new
`/tmp/rhino-flame-native` Python 3.11.18 environment uses MediaPipe **0.10.32** with
the official native ARM64 wheel, absl-py 2.3.1 and flatbuffers 25.9.23. It contains
58 compatible packages: **uv pip check passes**. JAX, protobuf and PDF tools are not
needed in the new snapshot. The old environment is preserved, not mutated into C's
runtime. The current `requirements-flame-macos.txt` records the new native stack;
`requirements-flame.in` is aligned with existing API pins. C's CUDA stack remains
separate and unmeasured.

Native preprocessing of all 510 images took **8.74 s**: 332 single-face detections,
178 no-face profiles, seven further profile angle rejections (185 total rejected
images). All 306 required front/oblique images detect successfully. Detector yaw
medians: front −0.371°, right45 +36.037°, left45 −35.467°. Twelve private QA sheets are
at `/tmp/flame2023-private/london-qa-native32/index.html`. The change in profile counts
is runtime sensitivity, not a geometric improvement.

A separate three-subject diagnostic uses **front + right45 + left45 for B/C** and
holds out **right_profile**. Subjects were selected only for development split and
valid detector/view observations, not by error. It took 49.19 s including separate
full-view textures and QA; peak process RAM 958.1 MiB. Unverified mean profile NME:

| Candidate | Face NME / apparent profile IOD | Nose NME / apparent profile IOD |
|---|---:|---:|
| A front only | 0.466544 | 0.238559 |
| B three-view shared identity | 0.463796 | 0.179039 |
| C nose weighted | 0.465667 | 0.180845 |

These large errors **do not pass likeness acceptance**. Profile pose initialization,
foreshortened IOD, inferred visibility and unreviewed landmark correspondence confound
them. They must not be compared directly with the earlier oblique-holdout table.
The private report is `/tmp/flame2023-private/benchmark-native32-profile-unverified/report.json`.
C again does not show an average nasal gain over B; production nose weighting stays off
pending reviewed evidence. No five-view acceptance is claimed.

The actual model topology now also reports three index-connected components, 62
boundary edges, zero nonmanifold edges, zero inconsistent internal-edge winding,
zero unreferenced vertices and zero invalid vertex normals. FLAME is not relabelled
as a watertight solid; no arbitrary caps/remeshing were added. Global self-intersection
remains unmeasured. A private global mirror hypothesis matches 9812/9976 faces;
all 624 faces incident to the candidate nasal ROI match, but this does not establish
anatomical review or a production-ready width mapping.

Current full Python suite: **192 passed, 2 skipped**, one expected synthetic width
attenuation warning. Explicit AI/script lint passes. New checks reject stale archive
hashes, invalid profile roles, split leakage, missing identity optimization and absent
holdout observations masquerading as zero error. API and benchmark metadata now
include source-content hash, exact commit/branch/dirty state, runtime versions and
auxiliary model hash/license. New private parameter checkpoints include nuisance
parameters as well as identity.

Actual localhost Uvicorn HTTP smoke on `services.api.compose_ai:app`: health 200,
synthetic upload 202, actual missing-review job fails as `adapter_unavailable`, result
409, no generic ready output, no paths in errors, private input/output dirs cleaned.
Evidence: `/tmp/flame2023-private/http-smoke/report.json`. This is a **synthetic HTTP
failure-path test**, not a real person reconstruction or product-ready acceptance.
The server was stopped after the test. Native environment report:
`/tmp/flame2023-private/environment-native32.json`.

Next required decisions remain Berkan's point/ROI/frame/visibility review, a justified
scale, corrected profile/camera evaluation, real six-tool/API acceptance and C's RTX
cold/warm/end-to-end measurements. The overall goal remains incomplete.

## Manual observation integration and geometry safety follow-up

Commits `44f6888` and `a9af844` add the manual observation consumer, centered camera
initialization and identity geometry constraints. They do not approve any real
anatomical correspondence or enable the production mapping.

The manual panel now exports protocol `london-nose-face-2d-v2`: 16 nasal candidates
plus seven face anchors, original-image dimensions/hash, explicit visibility and
reviewer/version state. Untouched views are omitted. Editing a point invalidates a
previous UI checkbox; a document-level approval never overrides explicitly unverified
rows. The benchmark can consume these private files using `--manual-annotations`.
Both visible eye corners are required for per-view IOD. `--normalizer front_iod`
explicitly uses the front image's apparent IOD in normalized image coordinates for
all views, allowing a manually marked profile with one hidden eye. This is a 2D
normalizer, not physical calibration. Different denominator policies are not directly
comparable. Unmapped dense contour points remain annotation-only, not fitting targets.

Five-view shared-identity integration passed on a **synthetic** manual-observation
fixture. It is not a real five-view acceptance result. No real manual annotations
were approved or fabricated. Current v2 panel:
`/tmp/flame2023-private/nose-review/manual_2d_subject_037b30ed455e.v2.html`.
Reproducible local Chrome test: `apps/web/scripts/flame-qa/check-panels.mjs`. Its export
is explicitly `UI_TEST_NOT_ANATOMY`, never a fit input or reviewer approval.

A genuine camera bug was corrected: flattened XY standard deviation coupled image
translation to the weak-perspective scale. The new positive isotropic least-squares
initializer centers each axis independently and is tested for translation invariance
and exclusion of hidden outliers. Training and fixed holdout initialization use the
same versioned helper. The new initializer changes inferred self-visibility; old
numbers are historical and are not a controlled geometry-only improvement claim.
A face or nose score with fewer than three visible points is now null, with the actual
point count recorded. Optional profiles without at least three face anchors are
rejected from training/full-view export rather than silently used.

Real fitted meshes revealed 1–9 template-relative inverted triangles in the earlier
unconstrained results. Production export already refused these. The optimizer now
adds an identity-basis projected-area barrier and backtracks unsafe coefficient
updates to a valid nonzero identity step. The positive projected reference-area ratio
must remain at least 0.05. No vertices are remeshed/reordered, no learned residual is
enabled, and there is no silent fallback to the mean template. The constraint guards
neutral exported geometry; it is not a global self-intersection certificate.

On the same three real development identities, all nine guarded A/B/C geometries had
**zero collapsed faces, zero inverted faces and zero invalid vertex normals**. Identity
norms stayed 7.424–9.862, and minimum projected-area ratios were 0.095–0.355. Two runs
used an actual backtracked step; the barrier prevented other unsafe proposals.
The CPU run took 28.61 s including QA (no texture), peak process RAM 519.9 MiB.
Private evidence: `/tmp/flame2023-private/benchmark-geometry-guarded-profile-unverified/report.json`.
The right-profile holdout remains unverified; two subjects have insufficient visible
face anchors for a face NME. There is no accepted whole-face/clinical accuracy result.

The optional `D_profiles` candidate actually includes accepted profile observations
in the shared identity geometry. In one separate real-subject diagnostic, D fitted
front + right45 + right_profile, with left45 held out. A separate full-view output
then fit all **four** accepted views and embedded own-photo texture (65.17% occupied
texels). This is not falsely labelled a five-view fit. Reloaded GLB: 29928 UV-seam
vertices / 9976 faces, zero collapsed/inverted faces and invalid normals. The 9976
index-connected components are the explicit per-triangle UV charts, not a claim that
the original FLAME topology has that component count. Original topology remains
5023 vertices and three components. The 21.08 s run includes A/B/C/D, full-view texture
and QA, not upload-to-editable latency.
Private evidence: `/tmp/flame2023-private/benchmark-guarded-D-photo-unverified/`,
including `glb_integrity.json` and `subject_e50f9ace999f/textured_six_views.unverified.png`.
D's heldout nose NME was 0.03061 versus B 0.03036 under **front-IOD / left45 holdout**;
this does not establish a nasal gain or justify enabling the production nasal stage.

MPS smoke on the real Open asset passed the new neutral decoder, orientation gradient,
backtracking and camera helper; finite gradients, minimum ratio 0.6074, 1.21 s. This
is explicitly official-template device smoke, not person reconstruction timing.
Evidence: `/tmp/flame2023-private/mps-geometry-guard-smoke.json`.

Latest local full suite: **210 passed, 2 skipped**, one expected synthetic width warning;
explicit AI/script lint passes. Browser v2 panel regression passes with 23 points,
photo binding, untouched-view omission, coordinate scaling, edit-invalidated approval
and zero JS errors. No new private model/photo/annotation/mesh files were committed.
Berkan review, real five-view/likeness and six-tool/scale acceptance, texture seam QA,
real API-ready flow and RTX 5070 end-to-end timing are still open.


## Curved-midline ROI candidate compilation and six-tool engineering QA

FLAME template midline vertices are not all exactly X=0. Added optional
`width_fixed_vertices` throughout Python binding, final UV expansion, API JSON and
TypeScript binding so width tools preserve baseline asymmetry. Existing inputs without
this field retain their behavior. Explicit fixed anchors cannot overlap pairs; invalid,
duplicate, floating or nested indices are rejected. API six-tool readiness now checks
actual paired lateral influence, preventing an all-fixed mask from advertising a tool.
Candidate ROI documents with `production_allowed=false` are rejected even if their
review status alone is changed.

New `ai/flame2023/region_compiler.py` and private-output CLI compile geometric candidates
from separately stored surface picks and geodesic weights. Nearest-self reflection is
only a midline hypothesis; Hungarian reflected assignment supplies lateral candidates.
All **540** faces incident to the resulting active support have winding-reversed mirror
counterparts. This local combinatorial check is not full-head symmetry or anatomical
correspondence approval. Smooth axis/lateral gates separate tip, bridge and alar support;
pairwise weights agree while original coordinates remain untouched. Result supports:
hump125, tip95, bridge48, left/right alar31 each. Actual indices/coordinates/arrays remain
private. Every emitted candidate is `unverified`, reviewer null, production false.

Private `/tmp/flame2023-private/nose-review/tools-v2/index.html` contains compiled ROI,
baseline and all six tool contact sheets (front, right/left45, right/left profile,
underside). The official template GLB is exported/reloaded before binding. All six
positive test edits have nonzero influence, exact UV seam coincidence, unchanged
outside-support vertices and deterministic baseline replay. At these tested values,
zero inverted/collapsed faces and invalid vertex normals. Width edits preserve fixed
midline X and give equal opposite paired displacements within float32 tolerance.
This uses **test-only engineering scale** and small values (nominal1; rotation2°), not
calibrated mm, full-range acceptance or a person-conditioned reconstruction. No API
ready result was emitted. No self-intersection measurement or RTX timing is claimed.

Validation: actual-model Python suite **226 passed, 2 skipped** (unavailable legacy
FaceVerse weights and optional selfie segmentation asset), one expected width safety
warning. Synthetic Python/TypeScript parity **352/352**, maximum position difference
2.78e-17. Frontend production build passed (existing bundle-size warning). Local Chrome
158 test exported 31 synthetic GLBs and passed null-scale, rotation, reset/undo,
comparison/export, model-switch/stale-mask and four API failure scenarios. Chrome
synthetic throughput remains distinct from FLAME reconstruction timing. New tests
cover asymmetric anchors, UV expansion, malformed anchors, local oriented topology,
disjoint ROI, mandatory human review and all-fixed API rejection.

The original anatomical six-point panel remains
`/tmp/flame2023-private/nose-review/surface_picker.html`; Berkan's approval is pending.
Production review, real five-view person fitting, likeness/texture acceptance, absolute
scale and C's RTX5070 cold/warm upload-to-editable measurement remain open. The feature
branch is not ready to merge as a completed MVP.


## Real photo GLB browser integration and zero-edit shading fix

The earlier guarded four-view London fit was loaded through the product's real
`parseGlb`, `HeadViewer` and `exportModifiedGlb` in local Chrome 158. Source GLB SHA256
`1292267426624ebd92d6ed4daf8a64c6004626190a8a1f4466bd18be3596fff0`;
29928 UV-seam vertices, 9976 faces, embedded 1600² photo atlas. No synthetic API ready
result, third-party request or anatomy approval was introduced. Twelve texture/clay
standard-view screenshots and two unchanged-baseline comparison screenshots are private.
The source remains a **four-view, unverified London 2D-only fit**, not a five-view or
hackathon participant acceptance. Eye alignment/texture ghosting is visibly unresolved.

This test found a real product bug: exporting zero edits recomputed every vertex normal,
with maximum component difference 1.06386 from the source. The viewer also recomputed
normals whenever a nonnull position buffer was supplied, including zero slider values.
Shared `updateEditedGeometry` now preserves authored normals for identical coordinates
and reset; genuinely changed geometry still recomputes seam-aware normals. Both viewer
and exporter use it. No positions/topology/UV were changed by this fix.

Regression evidence: synthetic authored-normal zero/edit/reset and seam checks passed;
actual photo GLB zero-edit and reset viewer screenshots were **pixel identical**; no-edit
export normals were identical after GLB reload. The exporter independently checks exact
positions/faces/UV, material/texture signature and nonflipped faces after roundtrip.
Existing Chrome QA still exports 31 synthetic modified GLBs and passes UI/failure paths.
Frontend build/typecheck passed (existing bundle-size warning). New private harness is
included in TypeScript checks; `npm run check:normals` is reproducible without assets.
No Python change was made; prior 226/2 result belongs to the preceding code phase.

Private final browser report/index:
`/tmp/flame2023-private/browser-photo-fit-normal-fix-v1/`.
Raw precommit exploration runs v2–v5 retain their execution metadata. The normal fix
removes a comparison/export artifact; it does not resolve likeness, approved mappings,
absolute scale, true five-view fitting or RTX5070 end-to-end measurement.


## UV sampling and per-chart filtering repair

Analytic synthetic photo gradient exposed a glTF mismatch: old UV positions divided
by `size-1` gave a LINEAR sample error **3.01515 RGB levels**; texel-center UVs reduce
this to **0.18182**, within 8-bit quantization. The prior GLB omitted sampler settings,
which allowed atlas-wide mip filtering across independent triangle charts. Current
exports explicitly use LINEAR min/mag and clamp wrapping. Same-chart nearest-texel
padding fills each reserved tile without increasing occupied/photo texel coverage.
No UV asset or texture was imported from another project.

A private texture-only rebake reads the existing guarded London checkpoint and proves
all positions and faces exactly reproduce the previous GLB before changing UV/texture.
It retains the original four fitted views and coefficients. Preliminary measured
texture/export time: **3.62 s CPU**, excluding model/data loading, fitting and browser;
not an RTX or upload-to-editable measurement. Photo-sourced occupied texels:
507680/778128 (**65.2438%**); unobserved remainder is gray. Small coverage changes reflect
raster-coordinate rounding, not newly observed anatomy or improved fitting.

Visual inspection in product HeadViewer shows substantially reduced triangular texture
seams. Eye registration/ghosting remains visible. Model geometry was not changed to
hide this error. New synthetic tests check analytic gradient samples, chart isolation,
padding/coverage separation, explicit GLB samplers and API mesh-schema compatibility.
Python actual-model regression: **229 passed, 2 skipped**, one expected width warning;
skips remain legacy weights and optional segmentation asset. Typecheck passed. Existing
Chrome modified-GLB regressions also verify filter/wrap signatures after export.

Final private texture report: `/tmp/flame2023-private/texture-texel-centers-v2/report.json`.
Final private six-view browser index:
`/tmp/flame2023-private/browser-texel-centers-v2/index.html`.
All remain unverified, production false, `mm_to_world=null`. No five-view person,
anatomical mapping, likeness, absolute scale or RTX acceptance gate is promoted by
this sampling repair. Atlas-wide mip antialiasing is intentionally unavailable until
a future unwrap/filtering design can preserve chart isolation.


## Per-view eye diagnosis and source-bound detector caches

Replayed the same four-view development checkpoint without optimization or geometry
changes. Per-photo canonical textures show a clear frontal iris contribution and
inconsistent oblique/profile iris positions; the weighted all-view texture blends them.
The current correspondence file has four eye corners but no direct iris or eyelid
contour observations. Per-view eye parameters therefore lack direct gaze constraints.
Candidate corner mean errors (original1350px images): front7.998, right45 4.831,
left45 7.838, right-profile28.069. Profile candidates include hidden/unreviewed points;
these values are diagnostics, not accepted anatomical NME. Increasing angular normal
power2→8 preserved photo coverage and reduced some mixing but did **not** resolve the
iris mismatch. Default production blending remains power2. No likeness gate passed.

New private CLI `diagnose_flame_texture` emits per-photo detector/projected overlays,
individual source-texture renders, aspect-preserving eye crops, combined texture and
hash-bound JSON evidence. Checkpoint replay is shared with texture rebake and still
requires exact source GLB geometry reproduction. All outputs remain unverified and
outside Git. Final package: `/tmp/flame2023-private/eye-registration-review-v2/`;
angular-weight experiment: `/tmp/flame2023-private/eye-registration-angle8-v2/`.

The diagnosis exposed missing automatic-cache image provenance. Added a v2 binding
for exact image/archive SHA, subject/view, dimensions and official task SHA/version.
The benchmark refuses missing/mismatched cache binding before using detector targets,
records the reason privately, and emits no fitted subject/GLB on that failure. Reviewed
manual observations remain independently image-bound and can be supplied without an
automatic cache for their view. Preprocessing refuses overwriting a completed summary.

All510 images were processed into a new private directory (8.37s CPU initial run):
332 one-face,178 no-face;185 optional-profile issues in total, unchanged from earlier
results. No mandatory triplet failures. New bound-cache A/B/C/D run (160-step budget,
front-IOD, left45 scoring-only holdout) exactly reproduces **all parameter arrays** from
the old cache run, not merely similar metrics; all four guarded meshes remain free of
inverted/collapsed faces. B holdout face0.027600/nose0.030363; C0.028629/0.032085;
D0.025591/0.030610. These unverified scores do not justify enabling nose-aware fitting.
Elapsed12.58s includes fitting/QA for the four candidates, excludes texture/upload/browser;
not an RTX speed claim. No new participant or five-view acceptance is claimed.

New tests cover cache photo/view/task substitution, legacy rejection, dimensions,
mutation isolation and analytic angular weighting/unchanged coverage. Full actual-asset
Python suite **248 passed,2 skipped**, one expected width warning. Private actual CLI
legacy rejection emitted no GLB and stored its failure. Surface/ROI approval, reviewed
profile/iris observations, likeness, calibrated scale and RTX5070 acceptance remain open.


## Gaze experiment closure, isolated local real-photo preview, and review pack

Resumed from `6bb6e3a` after preserving the interrupted gaze-refinement files in a
private local checkpoint (`/tmp/flame2023-private/resume-checkpoint-20261206/`).

### P1: Gaze registration experiment closed as diagnostic-only

`ai/flame2023/gaze.py`, `scripts/flame_gaze_mapping_qa.py`, and
`scripts/refine_flame_gaze_checkpoint.py` separate static skin-component landmarks from
rigid eyeball components (`eye_outer_right` moved from eyeball component 2 to skin
component 0, displacement `0.000744` model units) and fit yaw/pitch-only gaze angles
toward MediaPipe iris centers (`468`, `473`). `tests/test_flame_gaze.py` now includes an
actual `flame2023_Open.pkl` asset test verifying the three connected components, `+Z`
component ray intersections, and bit-identical preservation of `identity`, `expression`,
`log_scale`, `translation`, non-gaze joints, eye roll, and hidden eye slots (`11 passed`
in `tests/test_flame_gaze.py`).

Private checkpoint replay `/tmp/flame2023-private/gaze-fit-v2/report.json` reduced
training-view iris distances from `5.86–13.90 px` to `<0.025 px` across visible
front/oblique eyes while keeping the hidden left eye in `right_profile` unchanged
(`16.41 px`). Because eyeball rotation alone does not correct eyelid/socket geometry or
unreviewed correspondence, gaze refinement remains strictly diagnostic (`production_allowed=false`)
and is not enabled in the production or preview fitting path.

### P0/P5: Isolated local real-photo preview and E2E browser verification

Added an isolated local-only preview path without weakening any production guard in
`services/api/compose_ai.py`, `services/api/results.py`, or `ai/flame2023/adapter.py`:

- Backend: `ai/flame2023/preview_adapter.py`, `services/api/preview_app.py`,
  `services/api/compose_flame_preview.py`, `scripts/cleanup_flame_preview.py`, and
  `scripts/start_flame_preview.sh` (with minimal opt-in hooks in `services/api/main.py`).
  Requires `FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW=1`, binds loopback only (`127.0.0.1`),
  rejects wildcard/non-loopback CORS, enforces duplicate/brightness/yaw/aspect-ratio-preserving
  validation, keeps `nose_aware=False`, returns read-only GLBs (`editable_mesh=false`,
  `nose_tools=[]`, `mm_to_world=null`, `production_allowed=false`, `ground_truth_3d=false`),
  and labels everything `EXPERIMENTAL — UNVERIFIED ANATOMICAL MAPPING`.
- Frontend: `FLAME Deneysel Önizleme` UI integration in `apps/web/src/` showing the
  experimental warning banner, local privacy note, optional ±90° pick buttons, real-stage
  progress, read-only studio metadata panel, and disabled mm/degree sliders.
- E2E browser verification (`apps/web/scripts/flame-qa/check-preview-e2e.mjs`) on
  consented development subject `subject_e50f9ace999f` (`front`, `right_45`, `left_45`,
  `right_profile`, Apple M4 `FLAME_DEVICE=cpu`):
  - `upload_to_ready_ms`: **8364 ms**; `upload_to_viewer_ms`: **8583 ms**.
  - `total_backend_ms`: **6729.07 ms** (`model_init_ms`: 336.90 ms,
    `multiview_fit_ms`: 1553.22 ms, `texture_ms`: 2899.59 ms, `export_ms`: 763.78 ms).
  - `shape_norm`: `11.49` (person-conditioned; `0` collapsed/inverted faces, `0` invalid normals).
  - `photo_fraction`: **65.19%** (`507225 / 778128` occupied texels; `34.81%` neutral gray unobserved).
  - `0` page/console errors, `0` external requests, `0` leftover input files.
  - Visual inspection of rendered captures confirms recognizable face silhouette and nasal
    shape, while expected limitations remain visible (oblique iris blending ghosting and gray
    unseen regions behind ears/back of head).
- Negative production check confirmed `services.api.compose_ai:app` still fails with
  `adapter_unavailable` (HTTP 409) even when `FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW=1` is set.

### P2: Berkan's human review pack

Added `scripts/build_flame_review_pack.py` and generated the offline review hub at
`/tmp/flame2023-private/nose-review/review_pack.html` linking all six nasal landmark
sheets, surface picker, compiled ROI/six-tool sheets, gaze/eye diagnostics, manual 2D
panel, and real-photo E2E browser captures alongside candidate vertex/face/barycentric
coordinates and the human approval checklist. All correspondences, visibility weights,
ROI masks, and `mm_to_world` remain `unverified` and `production_allowed=false`.

