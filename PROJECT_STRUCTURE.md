# Repository structure and ownership

```text
3d-rhinoplasty-simulator/
├── apps/
│   └── web/                       # Person 2 — React / Three.js
├── services/
│   └── api/                       # Person 1 — FastAPI
├── ai/                            # Person 3 — face reconstruction and texture
├── geometry/                      # Person 1 — landmarks, masks, calibration, deformation
├── shared/
│   └── contracts/                 # Shared JSON Schemas
├── scripts/                       # validation / benchmark / hidden-test scripts
├── tests/                         # automated tests
├── models/                        # local weights only; never commit checkpoints
├── outputs/                       # generated/private artifacts; never commit
├── docs/
│   ├── architecture.md
│   ├── licenses.md
│   ├── privacy.md
│   └── hackathon-plan/            # six original planning/task documents
├── .github/
│   └── pull_request_template.md
├── .gitignore
├── README.md
└── CODEX_BOOTSTRAP_PROMPT_TR.md
```

Team Lead implementation now lives in `services/api/` (main, adapter, jobs, storage, uploads, results, schemas) and `geometry/` (nose_regions, deform, export). Tests cover contracts, geometry, API and GLB roundtrip with synthetic fixtures. Scripts provide environment checks, loopback smoke, mesh validation and geometry benchmarks. `apps/web/` and `ai/` remain ownership scaffolds; no real AI/frontend integration is claimed. Read the handoff and setup documents in `docs/`.
