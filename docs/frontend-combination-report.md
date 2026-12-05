# Frontend combination verification

Date: 5 December 2026. Scope: frontend UI + Python deformation safety; no AI integration or live reconstruction E2E claim.

## Sources and history

Target: `integration/frontend-combined`, created in a separate worktree from verified B HEAD `d9076a819b309fc0b9111a80c8b7300c3973d426`. The original worktree, its seven uncommitted backend reference files and `README-IMPORT.txt` were preserved; their original status and file hashes were checked again.

| Source | Exact SHA | Integration |
|---|---|---|
| `feat/web-viewer` | `d9076a819b309fc0b9111a80c8b7300c3973d426` | Target starting point |
| `fix/width-deformation-safety` | `9f3a625a1814000b2526602cc399b0dde6c3a0ac` | Normal merge first; `35cb95b24d980c4c44ac16830ddb1cba10a07bcb` |
| `codex/frontend-deformation-parity` | `85ae9afe2293c8a19745255596f9da6ac52b0fc4` | Normal three-way merge second; merge commit recorded by Git history |
| `integration` | `204d83f9538d6004cf48b40da6d4aca2917f245f` | Unchanged; none of the three source tips was already an ancestor |

The frontend siblings' common base was `e97079619a1f7dd9a037c1e181087b32225dc729`. Both AI context branches resolved to `9e5575e835d211a2f804ec7414f6a2e3a97c4efa`; neither was merged. `main`, `integration` and all source branches are outside the push scope. No squash, rebase, force push or PR creation.

The seven safety files are byte-identical to the authoritative safety branch, including `geometry/deform.py`, its reference tests and safety/calibration/handoff documentation. This combined branch therefore contains the Python reference needed for clean-checkout parity, unlike the earlier frontend-only publication.

## Conflict resolution

Eleven files conflicted. No blanket ours/theirs strategy was used.

| Conflicting files | Resolution |
|---|---|
| `apps/web/src/three/deform.ts` | Keep P1's dtype-general solver, private immutable binding, exact pair validation, full-segment triangle bounds, 32 bisections, Float32 budget rounding/backoff and named exceptions. Add only a `DeformReport` type alias for B UI; no numerical threshold change. |
| `DeformationBridge.ts`, `useDeformationBridge.ts`, `useEditedModel.ts` (same directory) | Keep P1's bound-face/report API and immediate async model-identity gate. Expose B's `mmToWorld` UI property; standardize UI callers on `safetyReport`. |
| `apps/web/src/pages/studio/ToolPanel.tsx` | Keep P1's nominal caption, keyboard undo snapshots and report propagation; use B's shared Turkish attenuation/error components. |
| `StudioPage.tsx`, `ExportModal.tsx` (same directory), `apps/web/src/pages/compare/ComparePage.tsx` | Keep B page layout, scale text, compare nominal badges and attenuation notices; adapt report naming and retain P1's separate diagnostic download and blocked-export/request controls. |
| `apps/web/scripts/deform-parity/check.ts`, `make_fixture.py` | Keep P1's comprehensive float32/float64 suite. Preserve every B fixture/check separately under `scripts/deform-parity-b/`, adapting only the engine API/constants and defaulting to the integrated worktree reference. |
| `apps/web/README.md` | Combine B API/upload/polling/scale/usage explanations with P1's strict tests and private real-QA instructions; distinguish historical performance claims from new measurements. |

B's `UploadPage.tsx`, Sidebar and all four changed CSS files match the exact B source bytes. Per-row pick/drop, angle swap, filename hint warning, optional “eklendi” labels and responsive layout survived. `DeformNotes.tsx` retains B's Turkish explanations; its report alias matches the final engine, and wording avoids reporting safety fractions as achieved mm measurements.

Two integration corrections strengthen the requested behavior: polling recognizes **all 5xx** (the B source skipped 500/501) and stops after **four total attempts** (the B source allowed five). Upload POST remains a single call. `useModelSource` now also gates its GLB source by result identity before effects complete, complementing the bridge gate and preventing stale model export/display.

No AI/FastAPI/schema source changed. Runtime dependency versions match B exactly; only P1's already-pinned `playwright-core` 1.65.2 dev dependency is retained. The lockfile was reconciled with `npm install --package-lock-only --ignore-scripts --offline --no-audit`; no unrelated upgrade or audit fix.

## Executed checks

Run from the target worktree. `ORIGINAL_ROOT` is the original repository root. Python uses its existing environment, **while cwd remains this worktree**. Export `PYTHON="$ORIGINAL_ROOT/.venv/bin/python"` for npm fixture runners. Node 24.22.3, Python 3.9.25, NumPy 1.26.4, macOS arm64, Chrome 158.0.8127.108.

| Actual command | Result |
|---|---|
| `"$ORIGINAL_ROOT/.venv/bin/python" -m pytest -q` | PASS: 139 passed, one expected WidthAttenuationWarning |
| `"$ORIGINAL_ROOT/.venv/bin/ruff" check .` | PASS |
| `"$ORIGINAL_ROOT/.venv/bin/ruff" format --check geometry services tests scripts` | PASS: 29 files |
| `npm ci --prefix apps/web --ignore-scripts --cache /tmp/rhinoplasty-npm-cache` | PASS: 148 packages; existing deprecated dependency and audit notices retained |
| `npm run typecheck --prefix apps/web` | PASS |
| `npm run build --prefix apps/web` | PASS: 2875 modules, main JS about 1.167 MB / 331 kB gzip; >500 kB bundle warning remains |
| `npm run parity --prefix apps/web` | PASS: 346/346; max position error 2.7755575615628914e-17, pair error 1.1102230246251565e-16, triangle-fraction error 0 |
| `npm run parity:b --prefix apps/web` | PASS: all 163 B checks; four meshes, 47 cases, four error cases |
| `npm run parity:real --prefix apps/web` | PASS: 78/78 across two dtypes; 72 expected ScaleUnavailable errors, position/report differences 0; Python baseline/±15° GLB roundtrip passed |
| `npm run test:browser --prefix apps/web -- --real` | PASS: 31 synthetic + three real GLB export/reloads, seven unsafe/malformed categories rejected; controls/state/model/bridge, upload/polling and nine viewport checks passed |
| `git diff --check`, `git diff --cached --check` | PASS after conflict resolution |
| `npm audit --json --prefix apps/web --cache /tmp/rhinoplasty-npm-cache` | Exit 1: **one high + three moderate**, Vite/esbuild and drei/uuid chains; not fixed |

Both parity suites additionally compare the recorded Python source SHA256 to the current reference. B's suite keeps its reference commit/NumPy record and checks worktree commit identity. No tolerance was widened; P1 thresholds remain float32 positions 1e-6, float64 positions 1e-9, pair fraction 1e-12, triangle fraction 1e-8. B's original assertions remain as a separate suite, not replacements for the stricter suite.

Browser controls verify five null-scale mm sliders disabled, degree rotation available, programmatic stale mm input blocked, calibrated-synthetic → uncalibrated parameter/history reset, undo/reset, separate attenuation explanation and zero reconstruction requests during editing. Delayed model and mask requests verify no previous GLB source or bridge is exposed during a model switch.

Synthetic API scenarios use local Playwright interception; they do **not** run AI:

| Scenario | POSTs | Job GETs | Result GETs | Maximum simultaneous GETs |
|---|---:|---:|---:|---:|
| Network failure → 409 → 500 → ready; result 503 → ready | 1 | 4 | 2 | 1 |
| Upload 503 | 1 | 0 | 0 | 0 |
| Persistent job 503 | 1 | 4 | 0 | 1 |
| Ready response but missing GLB (404) | 1 | 1 | 1 | 1 |

Failure scenarios show errors without demo fallback. API mode hides mock helpers. Per-row file picker, drag/drop, angle swapping, no-angle warning and optional profile/video labels passed. Upload, studio and compare were each checked at **1440, 1080 and 606 px**, height 1000: no document horizontal overflow or measured topbar/heading, HUD/control/editor or sidebar/main overlap. These are layout assertions, not an accessibility certification or cross-browser visual guarantee.

## Benchmark

Same fresh headless Chrome session on **Apple M4 / macOS arm64**. Code-generated synthetic demo: **62,195 vertices, 122,880 triangles**. Five warmups then 20 synchronous recomputations per engine; no render/export/download time included. Parameters: rotation 2°, tip width −2, alar width +1, bridge width −1, other values zero. Demo-only coefficient 0.001 follows its explicitly constructed metre/mm units and never calibrates a real model. B reference source was read from exact commit `d9076a8…` for measurement only, not copied into the production engine.

| Engine | Median | Minimum | p95 | Mean |
|---|---:|---:|---:|---:|
| Combined strict P1 solver | 74.75 ms | 73.50 ms | 79.80 ms | 76.18 ms |
| Original B allocation-conscious solver | 9.35 ms | 9.10 ms | 9.70 ms | 9.36 ms |

Positions matched exactly for this benchmark request. That single request does not establish Float64, validation, report or adversarial parity for the B implementation. Its optimization was therefore not substituted into the verified solver. The combined result is below the earlier approximate P1 100 ms observation, but slower than B's historical 15–25 ms claim and current measured reference. Hardware/JIT/request differences prevent a universal speed claim. Frame rate and UI responsiveness under continuous drag remain performance follow-ups; correctness thresholds were not relaxed.

## Private assets and limits

Only the five already-existing ignored QA artifacts were copied from the confirmed original local project to this worktree's ignored `outputs/manual-qa/`. They were never staged or uploaded. Real fixtures/reports/GLBs remain under ignored outputs; generated synthetic fixture files are ignored too. No photo, personal screenshot/HTML, GLB/NPZ, checkpoint, environment, dist, node_modules or README-IMPORT file is part of these commits.

Real scale remains `mm_to_world: null`, `unit: mm_estimated`, `source: pending_calibration`. Real baseline and ±15° rotation/export passed; expected rejection of nonzero mm requests is **not** physical mm validation. The 27 real physical mm combinations were not run. No global self-intersection, clinical/anatomical accuracy or surgical result guarantee. The live FaceVerse adapter + FastAPI reconstruction E2E remains a later integration stage.

Recommended next action: Person 2 / Team Lead review this combined branch and the measured performance tradeoff, address existing dependency vulnerabilities in a separate reviewed upgrade, then explicitly authorize any integration/main merge. Windows and non-Chrome engines remain unverified. No feature is blocked by missing private assets in this run; calibration and live AI E2E remain separate product gates.
