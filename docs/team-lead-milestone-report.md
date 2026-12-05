# Team Lead milestone report — 5 December 2026

## 1. Repository and branch state

Working branch: `feat/api-contract`. HEAD and fetched `origin/feat/api-contract`: `67dc2497cafd2f62726b34061372c319cf18aa46` (ahead/behind 0/0). `main` remains `c546c2f2ca53917a43077fd16fa97db3f8a6f3a0`. Origin is `https://github.com/aktenberkan/3d-rhinoplasty-simulator.git`. The working tree was clean at the start. All deliverables below are local, uncommitted review changes. No push, merge, force operation, deletion, release tag or remote branch change was performed. The latest goal requires this feature branch only; integration branch establishment is reserved for reviewed integration.

All six hackathon source documents, root README/structure/bootstrap prompt, architecture/licence/privacy documents and both schemas were read. The only remote change from the earlier audit was the approved optional `app_version` commit. No Person 2/3 implementation files were modified.

## 2. Development environment

MacBook Air M4, 16 GB RAM, macOS 27.2.1, approximately 352 GiB free. uv 0.13.10 was already installed. Existing `.venv` was inspected and retained; it uses uv-managed CPython 3.9.25. System Python remains 3.9.6; Node 24.22.3/npm 11.19.1 remain unchanged. No GPU inference was attempted. Installed exact direct and transitive versions are recorded in both requirements locks and `development-setup.md`/`licenses.md`.

## 3. Python compatibility decisions

Python 3.9.25 is the latest 3.9 CPython build advertised by the installed uv. Actual upstream FaceVerse V4 README/requirements/LICENSE were read through GitHub. Its Python 3.9 and Pillow 10.2.0 requirements are retained. SciPy is unnecessary and omitted; the plan's SciPy 1.14.1 pin is incompatible with Python 3.9. NumPy implements the geometry. All direct dependency `Requires-Python` metadata/import checks passed; pip reported no broken requirements. Python 3.9 is EOL and retained only for the temporary private-network prototype. Windows AI/binary compatibility remains unproven until tested there.

## 4. Created and modified files

| Files | Implemented change |
|---|---|
| `.python-version` | Pin CPython 3.9.25 |
| `requirements-api.in`, `requirements-dev.in` | Exact direct dependency declarations |
| `requirements-api.txt`, `requirements-dev.txt` | Full exact dependency locks with Windows markers |
| `pyproject.toml` | Python 3.9 lint settings, pytest discovery/import path; excludes teammate implementations from Ruff |
| `.gitignore` | Ignore common private face media and all local models except the README marker |
| `shared/contracts/model.schema.json` | Draft 2020-12 metadata validation, nonempty optional URLs/hashes, consistent scale/provenance |
| `shared/contracts/changes.schema.json` | Preserve optional app_version and all six limits; scale notes/consistency |
| `geometry/nose_regions.py` | Validated mesh arrays, exact fingerprints, bound masks/anchors and smooth falloff |
| `geometry/deform.py` | Six pure baseline-relative controls, scale/input validation, normal recomputation |
| `geometry/export.py` | Self-contained indexed GLB validation and modified export/reimport checks |
| `services/api/main.py` | One app factory, endpoints, bounded body, configurable CORS, upload/job orchestration, redacted errors |
| `services/api/adapter.py` | Narrow Protocol and honest unavailable default; no inference implementation |
| `services/api/jobs.py` | In-memory records, transition validation, monotonic timing, serialized adapter lock |
| `services/api/uploads.py` | Safe internal filenames, MIME/content/size/readability/dimension validation |
| `services/api/storage.py` | Output-root containment, symlink/traversal checks and explicit publication registry |
| `services/api/results.py` | Validate GLB, model, masks, landmarks/provenance and publish standardized URLs |
| `services/api/schemas.py` | Shared schema loader, Draft202012Validator, FormatChecker and finite JSON numbers |
| `tests/__init__.py`, `tests/conftest.py` | Importable test helpers, generated synthetic photos/mesh/masks |
| `tests/test_contracts.py` | Draft/schema, required fields, ranges, optional version, scale/date/extra properties |
| `tests/test_geometry.py` | Identity, all six effects, symmetry, ROI, immutable inputs, topology/order, finite/input/scale/mask validation |
| `tests/test_api.py` | Validation, consent, lifecycle/polling, real-unavailable behavior, synthetic ready, redaction, safe serving/CORS/cleanup |
| `tests/test_export.py` | Textured GLB roundtrip, indexed positions/faces/UV/normals, multi-mesh and external-resource rejection |
| `tests/fixtures/model.valid.json`, `model.invalid.json`, `changes.valid.json`, `changes.invalid.json` | Explicitly synthetic valid/invalid JSON fixtures; no face data |
| `scripts/check_environment.py` | Import/version/Python compatibility and NumPy verification |
| `scripts/benchmark.py` | Repeatable synthetic sliders and textured GLB roundtrip measurements |
| `scripts/smoke_api.py` | Actual loopback HTTP startup/upload/job/failure/cleanup test; subprocess stops automatically |
| `scripts/validate_mesh.py` | Read-only structural mesh validation/count/hash report |
| `README.md`, `PROJECT_STRUCTURE.md` | Current executable usage and honest implementation status |
| `docs/architecture.md` | Runtime, state/clock semantics, geometry, contracts and limits |
| `docs/development-setup.md` | Versions, environment decisions, Mac/Linux and Windows commands |
| `docs/ai-backend-handoff.md` | Person 3 callable, output, mask/landmark/provenance expectations |
| `docs/frontend-backend-handoff.md` | Person 2 API/error/job/result contract, slider formulas, scale and export |
| `docs/integration-qa.md` | Local gates, pending real/Windows/frontend gates, hidden rehearsal and deletion checklist |
| `docs/privacy.md`, `docs/licenses.md` | Implemented data protections, dependency licence metadata and unresolved model rights |
| `docs/team-lead-milestone-report.md` | This review report |

## 5. Shared contracts

Both schemas validate as Draft 2020-12 and are tested with explicit format checking. Existing names, canonical coordinates and six official ranges are preserved. `app_version` remains optional and nonempty when present. Default scale remains `unit: mm_estimated`, null coefficient, `pending_calibration`. A positive coefficient requires nonpending permitted source and nonempty method/reference notes; `changes.scale.notes` preserves the model's provenance. Existing default null-scale payloads still validate; old calibrated payloads without notes need updating. Optional URLs/hashes cannot be empty strings. The changes are documented for cross-team review; no frontend/AI contract copies were edited.

## 6. API endpoints and behavior

- `GET /health`: actual service health; default model `not_ready`, `adapter_unavailable`.
- `POST /api/v1/reconstruct`: three required photos, optional profiles/video, `consent=true`; 202 queued after validation. Bad input 400, oversize 413.
- `GET /api/v1/jobs/{job_id}`: status, stage, timestamps, elapsed, error fields, output and history; unknown 404.
- `GET /api/v1/jobs/{job_id}/result`: validated ready artifacts/model; pending/failed 409, unknown 404.
- `GET /files/{path}`: registered output artifacts only, safe 404 otherwise; no raw input serving.

JPEG/PNG, 128–8192 pixels per axis, nonempty and <=10 MiB/file; whole body <=80 MiB. MP4 container-header validation is supported; real decode/duration/face/pose checks are adapter work. UUID slot filenames ignore uploaded filenames. Only explicit trusted origins are allowed. Jobs pass validating→queued→reconstructing→texturing→ready or fail from a nonterminal state. Current texturing label verifies completed adapter output, not live inference progress. One process/one adapter lock; no DB/queue service. All HTTP errors have code/stage/message without traces/private paths.

## 7. Geometry algorithms and limitations

`apply_nose_modifications(base_vertices, faces, region_masks, parameters, mm_to_world)` returns a fresh indexed position array. Dorsal/tip projection add weighted +Z deltas; widths add signed X deltas relative to declared centerline, half the total width per side; positive rotation raises the tip using a negative X rotation about an explicit subnasale/base pivot. All active deltas are computed independently from the immutable baseline. All-zero identity is exact. Null scale allows zero and degree-only rotation; nonzero mm raises `scale_unavailable`.

Masks use Task C's five names, finite `(N,)` weights and baseline/face fingerprints. Alar side support, tip/bridge and anchor separation are checked. Width edits require explicit one-to-one +X/−X `width_pairs`, full active lateral coverage and equal paired weights within 1e-12. Missing pairs raise `symmetry_unavailable`; unequal weights or invalid pair indices are rejected. Pre-existing asymmetric baseline geometry is retained. The API rejects empty tool masks before advertising six controls. The anatomical meaning of a supplied pair still requires Person 3 review. Smooth weights are supplied rather than guessed anatomical masks. GLB helper preserves ordered geometry/UV/texture, recalculates normals, rejects local collapse/flips and external resource references. It is limited to one editable primitive/instance with baked identity transform; it is not a global self-intersection or clinical validator.

## 8. Automated test results

Final full suite: **90 passed** in the project environment and the second clean locked environment. Commands executed from repository root:

```bash
.venv/bin/python -m pytest -q
/tmp/rhinoplasty-clean-20261205/bin/python -m pytest -q
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check geometry services/api tests scripts
.venv/bin/python -m pip check
.venv/bin/python -m jsonschema --help
.venv/bin/python scripts/check_environment.py
.venv/bin/python scripts/smoke_api.py
.venv/bin/python scripts/benchmark.py --case sliders --iterations 30
.venv/bin/python scripts/benchmark.py --case glb --iterations 30
git diff --check
```

The synthetic `scripts/validate_mesh.py` run reported 42 vertices, 80 faces, valid normals/fingerprints and watertight structure. That untextured sphere intentionally reported `uv_available: false`; it was a validator test, not a ready reconstruction. The separate textured export test verifies UV and texture preservation. The jsonschema CLI emits its upstream deprecation warning; its help command succeeds. Ruff and pip checks pass. Windows x64/Python3.9 dependency metadata resolution also succeeds with the exact locks; this is not a Windows execution result.

The actual loopback smoke starts Uvicorn, posts generated PNGs over HTTP, polls expected adapter failure, checks 409 result and input deletion, then terminates the server. Successful ready/artifact tests use a labelled synthetic sphere adapter available only in tests; the application default never selects it.

## 9. Actual performance measurements

M4 / CPython3.9.25, synthetic mesh, 30 iterations. Pure slider path includes array validation and exact correspondence hashing, excludes normals/rendering/AI:

| Control | Median ms | p95 ms |
|---|---:|---:|
| dorsal_hump_mm | 4.634 | 5.635 |
| tip_projection_mm | 2.987 | 5.397 |
| tip_rotation_deg | 2.510 | 2.984 |
| tip_width_mm | 2.498 | 2.668 |
| alar_width_mm | 2.513 | 2.669 |
| bridge_width_mm | 2.558 | 2.666 |
| all combined | 2.537 | 2.619 |

Mesh: 32,768 vertices / 64,770 faces. All measured update maxima were <8 ms, below the 100ms pure-geometry target on this machine only.

Textured synthetic GLB: 2,562 vertices / 5,120 faces, 144,980 bytes; median 4.447ms, p95 10.975ms. Includes baseline load, validation, deformation, normals, export and reimport. Loopback upload response: 6.929ms; failed-job backend elapsed: 7ms. These are separate synthetic local measurements, not reconstruction time, browser edit-ready time, M1 FPS, Windows GPU performance or a contest benchmark.

## 10. AI integration status

**Interface only.** Person 3 must now also supply `width_pairs` in `nose_regions.json`; the shared model/changes schemas and all six parameter IDs remain unchanged. No real adapter/model/checkpoint was installed, run or connected. No genuine personal GLB was supplied. Real Milestone 4 is not complete. Structural validation and injection are implemented/tested with synthetic artifacts only. Person 3 must provide actual output/provenance, including real source-view contribution, photo-projected texture, mask mapping and licence evidence.

## 11. Frontend handoff status

**Documented; waiting for Person 2.** Handoff includes every endpoint/field/state/error/result, exact six parameters/formulas, null-scale behavior, baseline/reset/undo/export rules, CORS and timing. No TypeScript deformation bridge, screen, build or browser E2E was implemented/tested by Team Lead. A Python function is not described as an executable browser bridge.

## 12. Privacy and licensing

No personal face data, model weights, training, external storage or public service was used. Private inputs are ignored, unserved and removed after normal job completion/failure. Crash/event-end cleanup remains an operator checklist. Outputs require validation/registration and no-store responses. The private-LAN API has no authentication and must not be publicly exposed. Distribution licence metadata is recorded for installed dependencies; full notices need review on redistribution. FaceVerse source LICENSE is verified MIT; weights/dataset rights and actual file hashes remain unresolved. No commercial checkpoint permission is claimed.

## 13. Exact local startup

After inspecting/creating the environment as documented:

```bash
source .venv/bin/activate
python -m uvicorn services.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

This starts the tested backend with the unavailable adapter. It is not an AI demo. `GET /health` identifies that state honestly.

## 14. Exact Windows host commands

Run on a new reviewed backend environment, not blindly on an established AI environment:

```powershell
uv python install 3.9.25
uv venv --python 3.9.25 .venv
uv pip sync --python .venv\Scripts\python.exe requirements-dev.txt
.\.venv\Scripts\python.exe scripts\check_environment.py
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe scripts\smoke_api.py
$env:NOSE_ALLOWED_ORIGINS = "http://<M1-private-LAN-IP>:5173"
.\.venv\Scripts\python.exe -m uvicorn services.api.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Use only private-network firewall rules and the actual private IP in the browser. Real AI composition requires the agreed Person 3 wrapper; no unverified callable/import is invented. Full instructions, combined-environment warning and hardware gates are in `development-setup.md`.

## 15. Remaining blockers and scope status

| Work | Status |
|---|---|
| Milestones 0–3: environment, contracts, geometry, API | Implemented and tested locally |
| Handoff and release/QA preparation | Implemented documents/workflow |
| Successful ready/result/export route | Tested with synthetic fixtures only |
| AI adapter and real photo pipeline | Interface only; waiting for Person 3 |
| Real baseline masks and real modified GLB | Waiting for Person 3; no real integration claim |
| Frontend bridge/viewer/export/build | Waiting for Person 2 |
| Windows RTX5070 runtime, GPU, inference/VRAM | Instructions/metadata compatibility only; actual host test pending |
| End-to-end personal reconstruction, FPS and hidden rehearsal | Not run; dependent on Persons 2/3 and Windows |
| Publication/release | Not performed; approval required |

The user confirmed the real adapter/output/Windows access are not yet ready and requested completion of independent Team Lead work. Those external gates remain explicit; no substitute face or fabricated success was used. No network/optional dependency failure remains blocking local Team Lead development.

## 16. Next three priorities

1. Person 3 supplies verified adapter branch/commit plus genuine canonical textured GLB, masks, landmarks, scale and provenance; review the one-primitive/side/fingerprint contract early.
2. Person 2 implements/tests the local deformation bridge and API integration against the documented contracts, including disabled uncalibrated mm controls and export reimport.
3. On the Windows RTX5070 host, validate combined dependencies and real inference, then run K1 upload-to-edit-ready rehearsal with actual clock/timing/licence/privacy gates before release.

## 17. Diff and local commit recommendation

Final review set: 8 modified tracked files and 35 new files (43 files total). All code changes stay in Team Lead-owned areas plus shared configuration/documentation. `apps/web/` and `ai/` are unchanged; main/remote branches are unchanged. Existing ownership markers and user files were retained. `git diff` shows tracked edits only; new source/tests/docs/locks are still untracked until deliberately staged. Review both sets, not just `git diff --stat`. No private runtime/checkpoint files should be staged; `.gitignore` checks cover runtime, outputs, models, common face images and `.venv`.

Suggested reviewable local commit grouping (recommendations only; no commits made):

1. `feat(contracts): validate scale provenance and export compatibility` — schemas, contract fixtures/tests and runtime locks/config.
2. `feat(geometry): add deterministic baseline nose deformation and GLB export` — geometry, synthetic geometry/export tests and benchmark/validator scripts.
3. `feat(api): add private upload jobs and validated artifact delivery` — API, API tests, loopback/environment checks and handoff/setup/QA/privacy/licence docs.

Review the schema notes requirement, explicit width-pair correspondence and narrow mask/GLB handoff with both owners before publishing. Publishing, merging, release tagging and remote branch changes still require explicit approval. The independent Team Lead milestone is ready for review; full real competition readiness remains unverified.

## Follow-up invariant audit

A requirement audit found that initial side-sign validation alone did not ensure equal opposing width weights, and the ready gate could advertise tools with empty masks. Explicit caller-supplied width pairs, pair coverage/equality checks and nonempty ready-mask gates now close these gaps. Eleven additional tests cover missing/duplicate/reversed/out-of-range/noninteger pairs, incomplete coverage, unequal weights, preservation of existing geometric asymmetry and refusal to publish incomplete six-tool results. Project and clean-lock environments pass the full 90-test suite. Real AI and Windows gates remain deferred as confirmed by the user.
