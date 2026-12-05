# Frontend — Person 2

Owner: Person 2. Build the React + Three.js viewer, upload screen, standard camera views, six controls, comparison and export UI here.

Read `docs/hackathon-plan/TASK_PACKAGE_B_FRONTEND_3D_TR.md` and use `shared/contracts/` as the cross-module source of truth. Start with clearly labelled mock fixtures and a clean demo GLB; never label fixtures as real reconstruction output. Do not edit `services/`, `ai/`, or `geometry/`.

## Running locally

```bash
nvm use            # Node 22 (see /.nvmrc)
cd apps/web
npm install
cp .env.example .env.local   # VITE_API_MODE=mock | api
npm run dev                  # http://localhost:5173
```

- `VITE_API_MODE=mock` runs every screen without the backend; results are labelled "Mock" in the UI.
- `VITE_API_MODE=api` uses `VITE_API_BASE` (default `http://localhost:8000`). Port 5173 matches the API's default `NOSE_ALLOWED_ORIGINS`.

## Design source

Screens are ported from the PRO SICHT HTML designs: `01c-yukleme.html` → `src/pages/upload/`, `02-studyo.html` → `src/pages/studio/`, `03-karsilastirma.html` → `src/pages/compare/` (side-by-side + curtain), shared tokens and shell → `src/styles/theme.css`.

## Testing against the local API (no AI)

Run the backend from the repo root, allowing both dev ports:

```bash
NOSE_ALLOWED_ORIGINS=http://localhost:5173,http://localhost:5174 python -m uvicorn services.api.main:app --host 127.0.0.1 --port 8000
```

Then start the frontend in API mode, either with `VITE_API_MODE=api` in `.env.local`, or side by side with the mock build using a local `apps/web/.env.api` (gitignored; same two variables) and `npm run dev -- --mode api --port 5174`.

Without an injected adapter `/health` reports `adapter_available: false` and jobs fail with `adapter_unavailable`, which the UI shows as such. API mode never falls back to the demo model. Use only consented or synthetic photos; uploads stay on this machine, and the frontend keeps them in memory only (object URLs are revoked, nothing goes to local/session storage).

Polling: `GET /jobs/{id}` every 800 ms, one request at a time. Network drops, 409 and 5xx use at most four total attempts (initial call plus up to three retries) with a growing pause; other errors (404, 4xx contract errors) end the job with the server's message. The upload `POST` is never retried, so it cannot create a second job.

Optional profile photos and the video are sent when present. The result contract does not report whether the reconstruction used them, so the UI only says "eklendi" and never claims they improved the model.

## Scale policy

The five mm tools need `model.scale.mm_to_world` (world units per millimetre).

- API mode with `mm_to_world: null` (the current backend): the five mm sliders are disabled with a Turkish explanation, and the deformation refuses nonzero mm values with `scale_unavailable`. `tip_rotation_deg` is unit-free and stays usable. The frontend never invents a coefficient and never assumes FaceVerse units are millimetres.
- Mock mode: the synthetic demo head is built in mm and stored in metres, so `DEMO_MM_TO_WORLD = 0.001`. The UI labels it "demo ölçeği".
- `TEST_SCALE = 0.1` in the parity fixture is test-only and never production calibration.

## Deformation and width safety

`src/three/deform.ts` is a TypeScript port of `geometry/deform.py` (current reference: `origin/fix/width-deformation-safety @ 9f3a625`). Every change is recomputed from the immutable baseline with all six values; vertex order, faces and UVs never change.

Width tools (`tip_width_mm`, `alar_width_mm`, `bridge_width_mm`) are nominal requests. Two safety stages can reduce them, and the result carries a report (`applyNoseModificationsWithReport`):

- `pair_min_fraction`: each left/right pair narrows by at most 80 % of its distance to the centerline (`CENTERLINE_RESERVE = 0.2`), approached smoothly with `tanh`.
- `triangle_fraction`: one common factor, found by bisection, keeps every triangle within the quality floors (projected area ≥ 0.2 of the baseline, edges within 0.25–4×, shape ratio ≥ 0.2).
- `attenuated`: true when either stage reduced the request.

When `attenuated` is true, the studio, the compare summary and the export dialog show "Mesh güvenliği için istenen değişiklik azaltıldı" with the ratios, and mark width values as "istenen". `modifications.json` keeps the nominal values (the shared contract has no field for the report). The UI never claims the exact millimetres were applied.

Errors use the Python codes:

- `scale_unavailable`: nonzero mm values while `mm_to_world` is null.
- `symmetry_unavailable`: width values without verified `width_pairs`.
- `unsafe_deformation`: a degenerate baseline, or non-width changes (hump, projection, rotation) that would break triangles. Width attenuation cannot repair those.

On any error the "after" mesh equals the original, and the UI says so in Turkish.

The pre-combination B port reported 15–25 ms on the synthetic demo head. The combined dtype-general engine is benchmarked separately; see docs/frontend-combination-report.md.

## Deformation parity

```bash
npm run parity
```

`make_fixture.py` loads `geometry/{__init__,nose_regions,deform}.py` from `DEFORM_REF` (default `origin/fix/width-deformation-safety`; `DEFORM_REF=worktree` uses the checkout), records the commit SHA, and writes a synthetic fixture (`fixture.json`, gitignored) on four meshes:

- a grid: each tool at its limits, rotation ±15 with a null scale, a mixed case, and the scale and symmetry errors;
- the Python test width mesh: all 27 width-limit combinations at `TEST_SCALE`, width with hump, and an unsafe rotation;
- an adversarial mesh where triangle safety must attenuate;
- a degenerate mesh.

`check.ts` compares the TypeScript positions (≤ 1e-6) and reports with Python. It also checks mesh hashes, triangle quality, exact identity at zero, error codes and tampered-mask rejection. It fails if the fixture stops exercising either attenuation path. Rerun it whenever `deform.py` changes.

## Head template (mock mode)

Mock mode loads a generic head TEMPLATE instead of the synthetic demo head when both files exist:

- `public/models/head_template.glb`: one indexed primitive, metres, RH_Y_UP_Z_FORWARD; meshopt compression is supported (decoder ships with three).
- `public/models/head_template.meta.json`: read by `src/three/headTemplate.ts`, with these fields:
  - `units`, `mm_to_world`, `axis`, `vertex_count`;
  - `quad_edges` (flat vertex-index pairs);
  - `symmetry_map` (mirror vertex per vertex);
  - `landmarks` (20 named points, index + position);
  - `regions`: the five `deform.ts` masks (`dorsal_hump`, `tip`, `alar_left`, `alar_right`, `bridge`), sparse `{index, weight}`.

Missing files keep the demo head. The badge reads "Şablon model • kişiye özgü değil".

The sidecar's `mm_to_world` applies to the template only. `modifications.json` then carries it with `source: "other"` and a note. API mode is unchanged: it never falls back to a local model, and a null scale keeps the mm tools locked.

The asset is built from ICT-FaceKit's `generic_neutral_mesh.obj` (MIT) with numpy only:

```bash
.venv/bin/python -I apps/web/scripts/head-template/build_head_template.py /path/to/generic_neutral_mesh.obj
```

Result: 17,203 vertices, 98.9 % quads, 1.03 MB GLB (uncompressed). Source, hash, license and deviations (no Blender, vertex colours instead of a UV texture) are in `assets/head-template/`. The landmarks and nose masks are a first, temporary frontend version; anatomy and masks are Person 3's area, so review them there. The tip mask covers the lobule and the columella as one unit, and fades to zero at the subnasale pivot.

Viewer:

- The wireframe draws the template's own quad edges as fat lines (`LineSegments2`). Other models get quads rebuilt from triangle pairs.
- Texture mode uses a `MeshPhysicalMaterial` skin with local studio light (no network HDRI).
- The focused tool's region is tinted teal.
- Framing uses the head box (1.5 head widths below the crown), so the neck cut does not dominate.

`npm run check:head` runs these checks on the demo head, and on the template once installed (uncompressed GLB):

- zero sliders give bit-identical vertices;
- left and right displacement mirror each other (< 1e-6 m);
- vertices outside the masks do not move;
- dorsal hump −1.8 mm moves the rhinion 1.8 ± 0.1 mm;
- tip rotation +6° changes the nasolabial angle 6 ± 0.5°. The angle uses stomion in place of labrale superius, which is not in the landmark set.

## Limitations

- Private real FaceVerse baseline/rotation/export QA is available locally; live reconstruction through the AI backend remains unverified.
- With the current null scale, real models offer only tip rotation until Person 1/3 publish a calibrated `mm_to_world`.
- The six bonus tools are UI-only: they are exported separately (`bonus_tools.json`) and do not deform the mesh.
- The simulation is an aesthetic preview, not a surgical outcome guarantee.

## Combined safety verification

## Deformation parity

`src/three/deform.ts` follows the pair-aware and triangle-aware safety implementation in `geometry/deform.py`, including dtype conversion/backoff and diagnostic/error semantics. See `docs/frontend-deformation-parity-audit.md` for the comparison and executed results.

From the repository root, after installing the existing Python development dependencies in `.venv` and frontend dependencies with `npm ci --prefix apps/web`:

Python parity and browser fixture generation also require the separately delivered `fix/width-deformation-safety` reference, including its diagnostic API and `tests/test_width_safety.py`. The combined branch merges that safety reference as ordinary history; it no longer depends on uncommitted backend files.

```bash
npm run typecheck --prefix apps/web
npm run build --prefix apps/web
npm run parity --prefix apps/web
npm run test:browser --prefix apps/web
```

The parity runner needs Node 22.6+ for TypeScript type stripping (verified with Node 24.22.3). It selects the repository `.venv` interpreter, or `PYTHON`, or `python3`. Fixtures are explicitly **synthetic**, regenerated from the current Python source, and ignored by Git. Both float32 and float64 positions, all report fields, errors, fingerprints, NPZ decoding, immutable inputs and replay are checked. Synthetic fixture coefficients define test coordinates; they never calibrate a real model.

Browser QA uses the pinned `playwright-core` development dependency and an **already installed Google Chrome** (`CHROME_CHANNEL` can select another installed Playwright channel). It does not download a browser. It starts a temporary loopback Vite server and a fresh browser context, blocks external requests, tests the actual controls/state/bridge and export/reload gate, then closes both. Reports stay in ignored `outputs/frontend-parity-browser-qa/`. The harness is a test entrypoint, excluded from the production application entry.

Optional private real-asset checks, only when the consented FaceVerse artifacts already exist in `outputs/manual-qa/`:

```bash
npm run parity:real --prefix apps/web
npm run test:browser --prefix apps/web -- --real
```

These require `original.glb`, `nose_regions.json`, `nose_regions.npz`, `landmarks.json` and `reconstruction_metadata.json`. Missing files fail the command; no synthetic fallback occurs. Private fixtures, Python GLBs and numeric reports remain under ignored `outputs/frontend-parity-real-qa/`. Production scale must remain null. Baseline and ±15° rotation are exercised; nonzero mm calls must raise `ScaleUnavailable`. The 27 physical mm combinations remain unvalidated until real calibration. Never add these assets or generated fixtures/reports to Git.

While scale is null all five core mm controls are disabled; degree rotation remains available after mask binding. Model changes clear edits and undo history, pending bridges block controls, and old masks are not exposed during asynchronous loading. Attenuation is shown as requested widths plus safety fractions, not an achieved physical measurement. `modifications.json` keeps the shared request schema; optional `deformation_safety.json` carries separate diagnostics.

The preserved B-specific suite runs with `npm run parity:b --prefix apps/web`; it records the Python Git reference and NumPy version.
