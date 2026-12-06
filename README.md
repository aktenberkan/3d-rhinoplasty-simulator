# 3D Rhinoplasty Simulator

Photo-based, editable 3D head reconstruction and nose-shape simulation MVP for the Marmara Region AI Hackathon (5–6 December 2026).

> **Scope warning:** This is a visualisation prototype, not a medical device, diagnosis, surgical plan, or guarantee of a real surgical outcome. Never present estimated geometry or scale as clinically accurate.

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

The Team Lead foundation is implemented: shared schema validation, six pure NumPy deformation controls, upload validation, in-memory jobs and registered output serving. **The AI adapter is not connected**: normal reconstruction requests end in `adapter_unavailable`; no face is synthesized by the API. Frontend remains owned by Person 2.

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

## Third-party models and licences (experimental FLAME pipeline)

With `RHINO_PIPELINE=flame`, a supplied profile now refines nose depth after the three-view fit
(`RHINO_PROFILE_REFINEMENT=1`, default; `0` disables it). Left profile is preferred; the right is
tried if the left is absent or unusable. Movement is capped at 1.5 mm, with regularisation and
triangle-quality checks. No profile means no correction. `RHINO_FLAME_PROFILES=1` instead keeps
the older experimental joint tracker path and does not apply this separate correction.
Metadata records the selected/unused profile, rejected inputs and applied displacement.

Evaluation: `PYTHONPATH=. ~/workspace/rhino-ai/.venv/bin/python scripts/eval_profile_batch.py --split dev`,
then the same command with `--split test`. Requires the local London photos and 20 trusted tracking
caches under `outputs/detail-dev`; paths can be overridden. The protocol locks code/parameters and
an 8/12 subject split. On the 12 held-out subjects, right-profile nose RMS fell 0.966 → 0.843 percent
of face height (10 improved, 2 worsened). This is silhouette agreement on one controlled dataset,
not validated 3D anatomy or evidence of generalisation to arbitrary photos; network weights are unchanged.

`RHINO_PIPELINE=flame` uses components that are **not** in this repo and keep their own licences. Setup: [`tools/pixel3dmm/README.md`](tools/pixel3dmm/README.md).

| Component | Licence | Use here |
|---|---|---|
| Pixel3DMM (code + weights) | CC BY-NC 4.0 | Normal/UV prediction and FLAME tracking; non-commercial only |
| FLAME 2023 Open | CC-BY-4.0 | Head model; the exported mesh is a FLAME derivative and needs attribution |
| MediaPipe Face Landmarker / Selfie Multiclass | Apache-2.0 | Landmarks, face/hair segmentation |
| ICT-FaceKit head template | MIT | Web head template |

Because Pixel3DMM is non-commercial, this pipeline fits the hackathon prototype only; a product would need a commercially licensed tracker.
