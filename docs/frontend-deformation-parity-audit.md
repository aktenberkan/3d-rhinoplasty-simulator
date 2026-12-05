# Python ↔ TypeScript deformation parity audit

## Comparison before implementation

Backend reference: `fix/width-deformation-safety` at `9f3a625a1814000b2526602cc399b0dde6c3a0ac` (safety code published in `2b8aadd5b57e35153e61e2699fbe731c2a0ebeb9`). Frontend candidate: `feat/web-viewer` at `e970796` (exact candidate SHA recorded with final results). Their common base is `204d83f9538d6004cf48b40da6d4aca2917f245f`. The frontend candidate has no modifications under geometry/tests/docs relative to that base; it therefore still contains the original Python implementation as well as its original TypeScript port. This audit was written before modifying the frontend implementation.

| Concern | Current Python reference | Original TypeScript candidate | Required integration change |
|---|---|---|---|
| Parameters / baseline | Six official keys/ranges; full state; independent baseline copy | Same six keys; baseline-relative calculation | Preserve existing behavior, add complete deterministic fixtures |
| Mesh validation | Finite floating positions, integer indexed triangles, exact baseline/face fingerprints each call | Binder checks dimensions; application checks only vertex count; deformation has no faces input | Bind immutable baseline and ordered triangles; reject changed buffers and invalid faces |
| Explicit pairs | Stores +X/−X anatomical pairs; validates coverage, side, uniqueness and equal weights | Validates pair entries, then discards the pairs and retains only a boolean | Retain copied pairs for the lateral field; no nearest-neighbour matching |
| Width field | Shared pair weights, combined requests, centerline-distance budget and tanh contraction | Constant signed displacement independent of available pair radius | Port pair-aware field and exact evaluation/rounding stages |
| Triangle safety | Full-segment projected area, edge-length and shape bounds; common deterministic line search | No triangle safety in deformation | Port affine-normal/quadratic-edge path bounds, 32 bisections and dtype backoff |
| Rounding | Float64 work; float32 anchor conversion before lateral path when input is float32; final dtype recheck | One final float32 conversion after all original deltas | Mirror the Python stages and compare both float32/float64 fixtures |
| Failures | ScaleUnavailable, SymmetryUnavailable, UnsafeDeformation; validation ValueError | Generic DeformError with scale/symmetry/invalid codes; no unsafe class | Keep code-compatible base error plus explicit matching class names/codes |
| Diagnostics | Requested widths, pair_min_fraction, triangle_fraction, attenuated; compatibility warning | Array only; no applied/requested distinction | Add companion API and pass diagnostics through bridge/UI |
| Scale UI / stale state | Null coefficient rejects every nonzero mm operation | Actual local bridge blocks mm; result setter resets parameters, but pending bridge allows controls and stale async bridge can survive a render | Keep degree rotation usable when bound; block pending/unavailable controls; invalidate bridges on model identity changes and prevent blocked stale state/export |
| Export | Indexed geometry, flip/collapse gate, normal recompute, GLB reload/UV checks | Has flip gate and position/index/UV reload checks; picks first reopened mesh, does not verify texture pixels/material | Validate shape/index/finite inputs and one identity-transform mesh; preserve texture/material and test real browser roundtrip |
| Existing parity tests | Current safety suite includes endpoints, combinations, degeneracy and dtype cases | Small old-reference grid compares positions only and two error codes | Compare positions, all diagnostics, error classes/codes and mutation behavior with explicit synthetic fixtures |

No claim is made that Person 2 already completed the safety port: the fetched candidate still contains the old formula. Existing UI work is retained. No model calibration, schema change, AI implementation, branch merge or public/private asset upload is part of this task.

## Branch strategy

Use a dedicated `codex/frontend-deformation-parity` branch from the fetched frontend candidate. The authoritative backend safety/reference test and documentation files were copied into the local worktree for verification only; no backend algorithm redesign and no Git merge. The original frontend branch remains untouched, as do the existing user import note and ignored private QA assets. Tests run on this combined local worktree. The subsequent publication task authorizes a frontend-only commit/push on the dedicated branch: the seven backend reference files stay outside that commit and must be integrated separately from `fix/width-deformation-safety`.

## Results

Verified on macOS arm64, Python 3.9.25 / NumPy 1.26.4, Node 24.22.3, Chrome 158.0.8127.108. Working branch: `codex/frontend-deformation-parity`; its starting HEAD is `e97079619a1f7dd9a037c1e181087b32225dc729`. The results below use the local backend reference overlay, not an isolated checkout of the frontend-only publication commit. The frontend candidate and published safety branches were preserved. `README-IMPORT.txt` was present before this work and remains untouched/untracked. Publication intentionally leaves the seven backend reference files uncommitted in the worktree; it does not imply a clean worktree or completed integration.

### Algorithm mapping after implementation

| Python reference | TypeScript counterpart | Numerical / validation contract |
|---|---|---|
| `RegionMasks` / mesh fingerprints | `bindRegionMasks` + `meshIdentity` in async artifact bridge | Five finite [0,1] arrays, immutable private binding, exact ordered baseline/faces, copied one-to-one +X/−X pairs, full coverage and paired-weight tolerance 1e-12 |
| Input validation and exception classes | `checkInputs`, `validateMesh`, named `DeformError` subclasses | Same six complete keys/ranges; null scale blocks every nonzero mm request; matching class names and codes for scale/symmetry/unsafe/validation |
| Non-width anchor | Float64 work then input-dtype conversion before safety | Hump/projection Z offsets and pivoted YZ rotation; all active values recomputed from original baseline |
| Pair-aware width field | Copied pairs, minimum shared weights, summed half-width deltas | Equal opposite movement preserves baseline asymmetry; centerline vertices fixed |
| Soft contraction | `-budget * tanh(-request / budget)` | Budget = 0.8 × minimum available pair radius; positive width remains unsaturated before global guard |
| NumPy float32 pair radius/budget | Explicit `Math.fround` in radius subtraction and budget multiplication | NumPy 1.26 retains float32 at these scalar/array operations; merely calculating everything in Float64 caused diagnostic mismatches and was corrected without widening tolerances |
| `_WidthPath` safety | `WidthPath` | Affine projected normal and quadratic edge bounds over full [0,factor]; projected-area floor .20, edge ratios .25–4, shape floor .20 |
| Adaptive safety | `safeWidthResult` | One factor for combined width field; unsafe non-width anchor rejected; 32 bisections then dtype recheck, up to nine attempts with factor × (1−1e-6) |
| `apply_nose_modifications_with_report` | `applyNoseModificationsWithReport` | Positions plus requested widths, pair minimum fraction, triangle fraction, attenuation flag; array compatibility API emits warning |
| `export_modified_glb` protection | Independent `exportModifiedGlb` gate | Finite indexed geometry, no flips/collapse, normal recompute, one identity-transform mesh, exact reloaded positions/indices/UV, decoded texture pixel hash and material comparison |

### Executed checks

All commands below ran from repository root. Tolerances were fixed before comparing: float32 positions 1e-6, float64 positions 1e-9, pair fraction 1e-12, triangle fraction 1e-8. No safety threshold was loosened.

| Command | Actual result |
|---|---|
| `.venv/bin/python -m pytest -q` | 139 passed, one intentional `WidthAttenuationWarning` in existing compatibility-API test |
| `.venv/bin/ruff check .` | Passed |
| `.venv/bin/ruff check apps/web/scripts/deform-parity/make_fixture.py` | Passed after removing unused import |
| `.venv/bin/ruff format --check geometry services tests scripts` | 29 files already formatted |
| `.venv/bin/ruff format --check apps/web/scripts/deform-parity/make_fixture.py` | Passed |
| `npm run typecheck --prefix apps/web` | Passed, including browser harness |
| `npm run build --prefix apps/web` | Passed; existing >500 kB bundle warning remains (main bundle about 1.16 MB before gzip) |
| `npm run parity --prefix apps/web` | **346/346**, seven synthetic geometries, float32/float64. Maximum position error 2.7755575615628914e-17, pair error 1.1102230246251565e-16, triangle-fraction error **0** |
| `npm run parity:real --prefix apps/web` | **78/78**, two dtypes, maximum position/report errors **0**; six accepted calls (baseline and ±15° for each dtype), **72 expected ScaleUnavailable errors**; also three Python GLB export/reloads |
| `npm run test:browser --prefix apps/web -- --real` | **31 synthetic exports and three real exports** reopened successfully; seven malformed/unsafe export or input categories rejected; UI/async bridge checks passed; no reconstruction requests during editing |
| `git diff --check` | Passed |
| `npm audit --json --prefix apps/web --cache /tmp/rhinoplasty-npm-cache` | Exit 1: four existing dependency vulnerabilities (one high Vite, three moderate Vite/esbuild and drei/uuid chains); no automatic dependency upgrades |

Synthetic comparison includes six controls' endpoints, accepted ±15° rotation fixtures, 27 width min/zero/max combinations per main geometry/dtype, mixed six-parameter cases, near-centerline/asymmetric and same-side adversarial triangles, tiny world coordinates, null scale, missing/invalid pairs, invalid inputs, baseline/topology mutation, immutable masks and deterministic replay. Of successful cases, 111 reported attenuation and 105 required global adaptive attenuation. Expected failures matched **both class and code**: 20 UnsafeDeformation, 112 ValueError, four SymmetryUnavailable, 40 ScaleUnavailable. These counts include both dtypes and repeated scenarios; they are not numbers of independently reconstructed subjects.

Browser checks use actual React controls/state and the async artifact bridge. They verify five disabled core mm controls under null scale, available degree rotation, rejection of a programmatic stale mm edit, calibrated-synthetic → uncalibrated state/history reset, undo/reset, visible requested-versus-attenuated explanation, no old bridge during loading, and the newly loaded model's pivot. Export checks preserve baseline positions and original byte hash. Flipped/collapsed/NaN/Inf/wrong-length positions, multiple meshes and external-resource GLBs are rejected. The 31 synthetic exports comprise 27 width combinations plus rotation identity, both rotation endpoints and a six-control combination. Tests run with a fresh installed Chrome context, loopback-only server and external requests blocked; no real images or mesh are uploaded.

### Real FaceVerse evidence and limitations

Existing local artifacts were actually loaded: one 15,529-vertex / 30,836-triangle GLB, embedded 4096×2048 texture, five NPZ masks, 294 explicit pairs and six vertex-referenced landmarks. Fingerprints and NPZ values match in Python and TypeScript. The generator uses `load_editable_glb`, verifies baseline landmark coordinates, keeps metadata null and performs Python baseline/±15° export/reload with face order, UV, texture pixel and PBR material checks. No flipped/collapsed faces were found; largest landmark export error was 3.6899590867278675e-6 mesh units. Chrome independently passed exact Float32 positions and three export/reloads, including texture/material verification. No attenuation occurs for those three accepted cases.

For each dtype the remaining 36 cases are **expected rejections**: ten individual nonzero mm endpoints plus 26 nonzero combined-width requests. The all-zero combination is represented by baseline identity. This verifies scale policy, **not millimetre deformation**. No real mm coefficient was supplied, and no physical 27-combination test was performed. Previous dimensionless lower-level stress results are documented separately in `width-deformation-safety.md`; they do not establish public mm API success. Anatomical correspondence, physical calibration, clinical outcome and global self-intersection remain outside these checks.

Generated synthetic fixture/report files are Git-ignored. Real fixtures, exported GLBs and aggregate reports stay only in ignored `outputs/frontend-parity-real-qa/` and `outputs/frontend-parity-browser-qa/`. No private vertex data, personal asset or raw QA report is included in source changes.

### Changed files

The following seven files are **byte-identical to the published backend safety branch** and copied solely to make the frontend candidate use the correct Python reference: `geometry/deform.py`, `geometry/README.md`, `tests/test_width_safety.py`, `docs/width-deformation-safety.md`, `docs/scale-calibration-decision.md`, `docs/architecture.md`, `docs/frontend-backend-handoff.md`. They are explicitly **excluded from the frontend publication commit**. No new Python geometry algorithm is introduced here.

| Files under `apps/web/` | Change |
|---|---|
| `src/three/deform.ts` | Full safety port, immutable bound pairs/faces and diagnostic API |
| `src/three/DeformationBridge.ts`, `useDeformationBridge.ts`, `useEditedModel.ts` | Report propagation, pending blocks and model-bound async state |
| `src/three/exportGlb.ts`, `glbContainer.ts`, `modelSource.ts` | Self-contained GLB check and independent export/reload validation |
| `src/state/simulationStore.tsx` | Null-scale edit/undo enforcement; existing model-reset behavior retained |
| `src/pages/studio/ToolPanel.tsx`, `ExportModal.tsx`, `StudioPage.tsx`, `src/pages/compare/ComparePage.tsx`, `src/studio/tools.ts` | Diagnostics, accurate request labels, separate diagnostic download, keyboard undo snapshots; removed unsupported subject-specific width limits |
| `scripts/deform-parity/make_fixture.py`, `check.ts`, `run.mjs` | Deterministic Python reference generation, strict Node checks, opt-in private real roundtrip |
| `scripts/browser-qa/index.html`, `harness.tsx`, `run.mjs` | Reproducible browser controls/bridge/export QA |
| `package.json`, `package-lock.json` | Test commands and pinned `playwright-core` 1.65.2 dev dependency; no downloaded browser |
| `.gitignore`, `tsconfig.json`, `README.md` | Ignore numeric reports, typecheck harness, runnable instructions and limits |

This audit is the only new integration document beyond the copied backend documentation. AI code, shared schemas and unrelated design files remain unchanged.

### Remaining gates before integration

Person 2 must review this dedicated frontend candidate and its behavior/report wiring. Team Lead must integrate the separate backend safety branch before treating Python parity commands as runnable from a clean integrated checkout; the frontend-only commit does not contain `tests/test_width_safety.py` or the updated Python diagnostic API. Merge only after explicit Team Lead authorization; publication performs no merge or PR creation. Resolve the existing dependency audit findings in a separate reviewed upgrade before exposing a development server. The bundle warning remains a performance follow-up; this task does not establish frame rate or clinical safety. Tests were run on macOS/Chrome; Windows and other browser engines have not been verified. Person 3's live inference/texture service acceptance remains a separate gate. Physical mm features stay disabled pending genuine reference calibration and verified correspondence, as specified in `scale-calibration-decision.md` on the safety branch.

## Combined-branch follow-up

The later `integration/frontend-combined` task merges both frontend sibling histories and the authoritative Python safety branch. Its clean-checkout reference, conflict decisions, preserved B suite, polling/layout checks and measured performance are documented in [frontend-combination-report.md](frontend-combination-report.md). The earlier frontend-only publication exclusions above describe that earlier commit, not the combined branch.
