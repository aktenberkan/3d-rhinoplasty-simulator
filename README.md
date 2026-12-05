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

The repository is initially a scaffold. Follow [`CODEX_BOOTSTRAP_PROMPT_TR.md`](CODEX_BOOTSTRAP_PROMPT_TR.md) to implement Team Lead Milestone 1. Backend commands and dependencies should be updated by the implementation PR once the API exists.

## Data handling

Do not commit participant photos, videos, face crops, generated face meshes, embeddings, or private test outputs. Use only the competition-approved development/test data. Follow [`docs/hackathon-plan/MASTER_ARCHITECTURE_EXECUTION_PLAN_TR.md`](docs/hackathon-plan/MASTER_ARCHITECTURE_EXECUTION_PLAN_TR.md), [`docs/hackathon-plan/TASK_PACKAGE_A_TEAM_LEAD_TR.md`](docs/hackathon-plan/TASK_PACKAGE_A_TEAM_LEAD_TR.md), and [`docs/hackathon-plan/TASK_PACKAGE_C_AI_CV_TR.md`](docs/hackathon-plan/TASK_PACKAGE_C_AI_CV_TR.md) for the competition-specific handling constraints.
