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

`src/three/deform.ts` is a TypeScript port of `geometry/deform.py`. `npm run parity` builds a synthetic fixture with the Python code and checks the port against it; rerun it whenever `deform.py` changes.
