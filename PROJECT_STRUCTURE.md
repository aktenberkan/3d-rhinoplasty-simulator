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

Empty implementation folders intentionally contain only ownership/readme markers. Codex should implement the Team Lead-owned files after reading all planning documents.
