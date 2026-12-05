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

Run the backend from the repo root (`python -m uvicorn services.api.main:app --host 127.0.0.1 --port 8000`), then `npm run dev` with `VITE_API_MODE=api`. Without an injected adapter `/health` reports `adapter_available: false` and jobs fail with `adapter_unavailable`, which the UI shows as such (it never falls back to the demo model). Use only consented or synthetic photos; uploads stay on this machine.

## Deformation parity

`src/three/deform.ts` follows the pair-aware and triangle-aware safety implementation in `geometry/deform.py`, including dtype conversion/backoff and diagnostic/error semantics. See `docs/frontend-deformation-parity-audit.md` for the comparison and executed results.

From the repository root, after installing the existing Python development dependencies in `.venv` and frontend dependencies with `npm ci --prefix apps/web`:

Python parity and browser fixture generation also require the separately delivered `fix/width-deformation-safety` reference, including its diagnostic API and `tests/test_width_safety.py`. Those backend files are excluded from the frontend-only publication commit. The recorded verification used a local copy of that reference; Team Lead must integrate the safety branch separately before running these commands from a clean integrated checkout.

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
