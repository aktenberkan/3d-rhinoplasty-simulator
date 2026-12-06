# 3D Rhinoplasty Simulator

Photo-based, editable 3D head reconstruction and nose-shape simulation MVP for the Marmara Region AI Hackathon (5–6 December 2026).

> **Scope warning:** This is a visualisation prototype, not a medical device, diagnosis, surgical plan, or guarantee of a real surgical outcome. Never present estimated geometry or scale as clinically accurate.

## Approved local hackathon demo

**GDG Diriliş · Berkan Akten.** The current working real-photo demo uses the
isolated FLAME preview API and React/Three.js UI. After installing the isolated
FLAME requirements and supplying the verified local assets listed in the
[local preview guide](docs/flame-local-preview.md), start it from the repository root:

```bash
./scripts/start_flame_preview.sh
```

Open `http://localhost:5173`. Three required photos produce a connected-UV,
2048×2048 textured head with observed/completed texture views, six experimental
nose controls, Undo/Reset, before/after comparison, and GLB/JSON export. Preview
controls use normalized units; physical millimetre calibration and anatomical
mapping review remain pending. `production_allowed=false` remains enforced.
Photos, model weights and generated personal artifacts are local-only and are
not included in this repository. The launcher binds the API and UI to loopback.

## Project objective

Build a working pipeline that:

1. Accepts the three required views: `front`, `right_45`, and `left_45` (optional profiles/video are additional inputs).
2. Produces a person-specific, textured, editable 3D head mesh.
3. Exposes six baseline nose controls with smooth, deterministic deformation.
4. Supports six standard views and before/after comparison.
5. Exports the textured baseline/modified GLB and a JSON modification record.

The competition specification and team execution documents are in [`docs/hackathon-plan/`](docs/hackathon-plan/).

## Repository map

```text
apps/web/                 React + Three.js frontend (Person 2)
services/api/             FastAPI application and job API (Person 1)
ai/                       Reconstruction, landmarks and texture pipeline (Person 3)
geometry/                 Nose regions, scale calibration and mesh deformation (Person 1)
shared/contracts/         Versioned JSON contracts shared by all developers
scripts/                  Validation, benchmark and hidden-test helpers
tests/                    Automated tests
models/                   Local model weights/checkpoints (not committed)
outputs/                  Local generated meshes and private test artifacts (not committed)
docs/hackathon-plan/      Original six team planning/task documents
```

## Team ownership

- **Person 1 / Team Lead:** `services/api/`, `geometry/`, `shared/contracts/`, integration, QA and architecture docs.
- **Person 2 / Frontend:** `apps/web/`.
- **Person 3 / AI/CV:** `ai/` and local model setup under `models/`.

Do not edit another person's owned directory without coordination and a reviewed PR.

## Branch workflow

- `main`: stable/release only.
- `integration`: Team Lead's integration branch.
- Person 1: `feat/api-contract`, `feat/nose-deformation`.
- Person 2: `feat/web-viewer`, `feat/web-compare-export`.
- Person 3: `feat/ai-reconstruction`, `feat/texture-projection`.

Open small PRs into `integration`. Promote a tested release from `integration` to `main` only after Team Lead review. Do not force-push shared branches.

## Shared conventions

- Canonical coordinate system: `RH_Y_UP_Z_FORWARD` (Y up, Z toward the front of the face, X lateral), as defined in the team task documents.
- Keep the vertex order and mesh topology stable between reconstruction, region masks, deformation and export.
- Never apply slider changes cumulatively to an already-deformed mesh. Recompute from immutable baseline vertices and the full parameter set.
- Physical scale is not known from ordinary uncalibrated phone photos. Keep `scale.unit = "mm_estimated"`; leave `mm_to_world` null until an explicit calibration strategy is validated and recorded.
- Do not invent model APIs, checkpoint URLs, licences, or inference results. Distinguish mock fixtures from genuine reconstruction outputs.

## Local development

**FLAME migration:** the dedicated API now defaults to the independent FLAME 2023 Open
shared-identity fitting pipeline. Real-photo CPU/MPS diagnostics and textured GLBs run;
reviewed anatomical mappings/ROIs, calibrated scale, real API-to-viewer acceptance and
RTX 5070 measurements remain pending. Unverified mappings never produce a production
ready result. Start with the [FLAME runbook](docs/flame2023-open-runbook.md),
[measured status](docs/experiments/flame2023-open-status.md) and
[license inventory](docs/flame2023-open-licenses.md). FaceVerse is explicit legacy only.

The Team Lead foundation is implemented: shared schema validation, six pure NumPy deformation controls, upload validation, in-memory jobs and registered output serving. The generic `services.api.main:app` is intentionally unavailable; the dedicated `services.api.compose_ai:app` composes FLAME and requires reviewed assets before a result can be ready. Frontend remains owned by Person 2.

Use Python 3.9.25 and the exact locks. Inspect an existing environment before installing; do not sync these locks into Person 3's established AI environment. For a new backend environment:

```bash
uv python install 3.9.25
uv venv --python 3.9.25 .venv
uv pip sync --python .venv/bin/python requirements-dev.txt
source .venv/bin/activate
python -m pytest -q
ruff check .
python scripts/smoke_api.py
python -m uvicorn services.api.main:app --host 127.0.0.1 --port 8000
```

`GET /health` returns service health and honest model readiness. Multipart `POST /api/v1/reconstruct` requires `front`, `right_45`, `left_45` and `consent=true`; optional profiles/video remain supported. Poll `/api/v1/jobs/{job_id}` and fetch `/api/v1/jobs/{job_id}/result` only on ready. Inputs are private and deleted after completion/failure; output URLs are registered separately. Default: JPEG/PNG, 128–8192 px per axis, 10 MiB per file, 80 MiB total. No raw input static mount exists.

- [Setup, exact versions and Windows commands](docs/development-setup.md)
- [Frontend handoff and slider formulas](docs/frontend-backend-handoff.md)
- [AI adapter, artifacts and masks handoff](docs/ai-backend-handoff.md)
- [Architecture and limitations](docs/architecture.md)
- [Integration / hidden-test QA gates](docs/integration-qa.md)
- [Measured milestone report](docs/team-lead-milestone-report.md)

Geometry uses `RegionMasks` bound to exact exported baseline buffers. All six parameters are supplied each update; mm edits require a justified scale, while zero identity and degree-only rotation work without it. GLB export has a tested single-primitive Python helper. A browser deformation bridge and real model integration are still pending.

Python 3.9 is EOL and retained for verified upstream compatibility in this temporary private-network prototype. SciPy, PyTorch, CUDA and checkpoints are not part of the Team Lead installation.

## Data handling

Do not commit participant photos, videos, face crops, generated face meshes, embeddings, or private test outputs. Use only the competition-approved development/test data. Follow [`docs/hackathon-plan/MASTER_ARCHITECTURE_EXECUTION_PLAN_TR.md`](docs/hackathon-plan/MASTER_ARCHITECTURE_EXECUTION_PLAN_TR.md), [`docs/hackathon-plan/TASK_PACKAGE_A_TEAM_LEAD_TR.md`](docs/hackathon-plan/TASK_PACKAGE_A_TEAM_LEAD_TR.md), and [`docs/hackathon-plan/TASK_PACKAGE_C_AI_CV_TR.md`](docs/hackathon-plan/TASK_PACKAGE_C_AI_CV_TR.md) for the competition-specific handling constraints.
