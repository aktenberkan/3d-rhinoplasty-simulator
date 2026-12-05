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

## Implemented Team Lead foundation

`create_app(adapter=None, runtime_root=..., outputs_root=..., max_file_bytes=..., max_request_bytes=..., min_dimension=..., allowed_origins=...)` composes one app. The default `services.api.main:app` uses `UnavailableAdapter` and reports `not_ready`. The dedicated `services.api.compose_ai:app` uses the same factory and lazily delegates to Person 3's FaceVerse adapter. Multiple requests share one worker lock; FastAPI runs synchronous background adapter work in a thread so status/health remain readable. Do not run multiple Uvicorn workers: registries are local memory, not cross-process.

On the private RTX 5070 / WSL2 host, use Python 3.9.25, the existing API/dev pins plus the optional AI layer, and the external FaceVerse checkout and weights from [AI setup](../ai/README.md). Set explicit `NOSE_ALLOWED_ORIGINS` and run:

```bash
python -m uvicorn services.api.compose_ai:app --host 0.0.0.0 --port 8000 --workers 1
```

Composition health reports `adapter_configured` before any job runs. RTX 5070 end-to-end acceptance of the dedicated app is pending. The default FaceVerse pipeline uses front-view geometry and accepted side views for texture. Fusion and segmentation default off, video is recorded as unused, and scale stays null pending calibration.

Inputs are fully body-size bounded before multipart parsing and then validated by MIME, actual image format/readability, dimensions and file size. Body buffering has a maximum of 80 MiB plus parser overhead; this is a local single-user MVP rather than a general internet upload service. JPEG/PNG validation uses Pillow. Video support checks MP4 header only; actual decoding/quality remains adapter work. Filenames are generated from known slots inside UUID directories, never from uploaded names. `consent=true` is required. Inputs and outputs must be separate nonnested roots.

A job starts `validating`, then `queued` after successful validation. The worker transitions to `reconstructing`, calls the adapter, enters `texturing` to validate its returned textured artifacts and finally `ready`; failure can occur in any nonterminal state. The adapter currently performs inference plus texture as a single call, so this does not provide live texture-progress telemetry. Timestamps are UTC RFC3339; elapsed uses a monotonic clock and freezes in terminal states. Backend timing starts on HTTP body receipt; the frontend owns total upload-start-to-edit-ready measurement.

The output gate checks the model Draft 2020-12 schema with date-time formats, one canonical identity-transform mesh/instance, finite indexed geometry, nondegenerate normals, per-vertex UV, embedded texture, exported counts/hashes, landmark references, masks and provenance presence. It cannot prove personal likeness, actual source-photo contribution, licence rights or global absence of self-intersection. Metadata labels are not evidence of these properties.

Artifact URLs are assigned by the backend and served only from its explicit publication registry. Traversal, backslashes, symlinks, unregistered files and missing files return safe errors. Inputs have no static mount. Registrations disappear on restart even though output files may remain. Normal completed/failed jobs delete their generated input directories; failed jobs also remove unpublished outputs. Event-end/crash cleanup remains an explicit operator procedure.

## Deterministic geometry and export

The pure `apply_nose_modifications(base_vertices, faces, region_masks, parameters, mm_to_world)` validates all six names/ranges, finite arrays, integer triangles, exact baseline/ordered-face fingerprints and bound `RegionMasks`. It returns a fresh array and never edits inputs, face indices or UVs. All requested deltas start from baseline coordinates; zero returns an exact copy for valid geometry. Width fields then pass a coupled safety stage, rather than accumulating on prior edits. Positive tip rotation is a negative X-axis angle so anterior Z vertices rise along +Y. Width values target total nominal width, half per side of the declared centerline. Explicit pairs now receive distance-aware tanh contraction and one common triangle-safety scale; attenuation is reported/warned instead of claiming exact achieved mm. See [width deformation safety](width-deformation-safety.md) for the method, quality bounds, companion API and endpoint/export evidence. The pivot and anatomical mask values come from Person 3, never inferred from a generic face.

Mask names match Task C: `dorsal_hump`, `tip`, `alar_left`, `alar_right`, `bridge`. Five `(N,)` finite `[0,1]` arrays bind to `vertex_order_hash` (ordered baseline position content hash) and `topology_id` (ordered faces content hash). Alar side support, tip/bridge separation and alar/subnasale tip anchors are validated. Smooth falloff is supplied; anatomical correctness and equal correspondence weights on a real asymmetric face still require mapper review.

Null `mm_to_world` accepts zero and degree-only rotation; nonzero mm operations raise `ScaleUnavailable`. Nonnull conversion must be finite positive; its physical validity is an upstream provenance responsibility. Shared scale JSON additionally requires a nonpending source and calibration/estimation notes. No assumed human scale is invented.

`export_modified_glb` handles one indexed GLB primitive, recomputes normals, rejects local face collapse/flips and reopens bytes to verify positions/index/UV preservation. Materials and embedded texture are preserved in synthetic tests and the separately recorded real baseline/±15° rotation roundtrips. Real-mm deformation remains unavailable with null scale; mesh-unit stress QA does not establish metric calibration. It does not fix remeshing, disconnected regions, anatomical defects or general self-intersections. There is no HTTP deformation endpoint or TypeScript bridge yet; the frontend handoff documents the Python reference formulas for Person 2.

## Contract review notes

The existing remote commit already makes `app_version` optional. This milestone retains that compatibility. Both schemas now reject empty optional URL/fingerprint strings and contradictory scale metadata; null coefficient requires `pending_calibration`, while a positive coefficient requires another permitted source and nonempty `notes`. `changes.scale.notes` is a new optional field for preserving the same calibration provenance as the model. Existing default null-scale payloads remain valid. Existing calibrated payloads without method notes must be updated. This change and the narrow exported-mesh/mask requirements must be reviewed by Persons 2/3 at handoff; no copies of their implementation types were edited.

See `frontend-backend-handoff.md`, `ai-backend-handoff.md`, `development-setup.md` and `integration-qa.md` for executable interfaces and remaining gates.

## Scale decision and real QA scope

The [real FaceVerse validation](width-deformation-safety.md#real-faceverse-validation) separates actual identity/degree-rotation/export checks from null-scale mm guards and low-level mesh-unit stress. The [scale decision](scale-calibration-decision.md) recommends measured-reference calibration only after matching the physical endpoint definition to verified exported vertices; that handoff is not yet complete. Upstream coordinate normalization and approximately human-sized model values are not a calibration. No geometry, scale function, schema or production metadata is changed by this documentation phase; five mm controls stay locked, and degree rotation remains separately available under geometry guards.
