# Architecture overview

## Runtime topology

A single FastAPI process is the canonical backend host on the RTX 5070 Windows machine. It owns request validation, in-memory job state, safe artifact delivery, and calls the AI adapter and geometry module. The web client on the M1 Mac communicates with it over the team's private LAN.

```text
React + Three.js (Person 2)
        │ HTTP / REST
        ▼
FastAPI (Person 1) ─────► AI adapter / reconstruction (Person 3)
        │                              │
        └──────────────► geometry ◄────┘
                              │
                              ▼
                     textured GLB + JSON
```

## Required pipeline

1. Validate the three required images and any optional views/video.
2. Run face/landmark and reconstruction pipeline through an explicit AI adapter.
3. Produce a person-specific editable mesh and photo-derived texture.
4. Build nose-region masks against the exact mesh vertex order.
5. Apply the complete modification parameter set to immutable baseline vertices.
6. Export baseline and modified GLB artifacts plus metadata and modification JSON.

## API surface

- `GET /health`
- `POST /api/v1/reconstruct`
- `GET /api/v1/jobs/{job_id}`
- `GET /api/v1/jobs/{job_id}/result`
- `GET /files/{path}` — whitelist only files under the configured outputs root.

Use a simple in-memory job registry for the hackathon MVP. Do not add Redis, Celery, a database, cloud storage, or microservices unless the Team Lead explicitly revises the plan.

## Coordination rules

The JSON Schemas under `shared/contracts/` are the source of truth for cross-module data. Any schema change must be reviewed by all three owners before implementation diverges.
