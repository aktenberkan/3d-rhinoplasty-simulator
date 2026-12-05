# Person 2 → FastAPI / geometry integration

Status: backend tested; frontend implementation belongs to Person 2 under `apps/web/`. No frontend files were edited. No FaceVerse internals are needed in the viewer.

## Address and CORS

Development: `http://127.0.0.1:8000`. Windows host: `http://<Windows-private-LAN-IP>:8000`. The backend `NOSE_ALLOWED_ORIGINS` variable accepts comma-separated exact origins, default `http://localhost:5173`. Use the M1's actual origin for LAN. No wildcard CORS or public exposure. Set the frontend's API base configuration in your own code. Use one API worker; job state and artifact registrations are in memory and disappear on restart.

## Endpoints

| Method / URL | Behavior |
|---|---|
| `GET /health` | 200 service health; default `model_status: not_ready`, `adapter_available: false`, `code: adapter_unavailable` |
| `POST /api/v1/reconstruct` | Multipart; 202 with `job_id`, `status: queued` after input validation |
| `GET /api/v1/jobs/{job_id}` | 200 job snapshot; unknown job 404 |
| `GET /api/v1/jobs/{job_id}/result` | 200 only for validated ready output; pending or failed 409; unknown 404 |
| `GET /files/{path}` | Only registered validated output artifacts, 404 otherwise; no raw inputs |

Multipart fields: required `front`, `right_45`, `left_45`; optional `right_profile`, `left_profile`, `video`; **`consent=true` required**. Images must be readable JPEG (`image/jpeg`) or PNG (`image/png`), dimensions 128–8192 on each axis, nonempty, at most 10 MiB each. Filename is ignored for storage. MP4 (`video/mp4`) is optional, same per-file limit; the API checks its container header and the current FaceVerse adapter records it as unused. Total multipart body including overhead must be at most 80 MiB, including chunked uploads. Bad/missing inputs return 400, oversized uploads 413. Size/dimension settings are explicit `create_app` arguments if Team Lead revises them.

## Job and errors

Example job shape:

```json
{
  "job_id": "opaque_generated_id",
  "status": "failed",
  "stage": "reconstructing",
  "created_at": "2026-12-05T12:00:00+00:00",
  "updated_at": "2026-12-05T12:00:01+00:00",
  "elapsed_ms": 1000,
  "error_code": "adapter_unavailable",
  "error_message": "AI adaptörü henüz hazır değil.",
  "error": {"code":"adapter_unavailable","stage":"reconstructing","message":"AI adaptörü henüz hazır değil."},
  "output_metadata": null,
  "history": ["validating", "queued", "reconstructing", "failed"]
}
```

States: `validating` validates upload contents; `queued` waits for the single adapter lock; `reconstructing` runs the real adapter (including its texture work); `texturing` verifies completed textured artifacts returned by that adapter; `ready` means validated files are published; `failed` is terminal. The current synchronous adapter seam cannot report live texture progress: do not present the backend `texturing` label as measured AI texture progress. For live stage reporting coordinate a callback extension later. State transitions may occur between polls; poll every 700–1000ms and stop on ready/failed.

HTTP errors use `{"error":{"code":"...","stage":"...","message":"..."}}`. Show `message`, handle `code`, never expect stack traces. Failed result requests return the original redacted job error with 409. Known codes include `missing_photos`, `consent_required`, `empty_file`, `unsupported_format`, `mime_mismatch`, `invalid_image`, `invalid_dimensions`, `invalid_video`, `file_too_large`, `request_too_large`, `adapter_unavailable`, `invalid_view`, `reconstruction_failed`, `not_ready`, `job_not_found`, `artifact_not_found`. Malformed form types use `invalid_input`.

`invalid_view` means a required photo failed FaceVerse's angle or quality checks. Render the API's fixed Turkish message and let the user replace the photo. The job is `failed` with semantic stage `validating`, and its history still includes `queued` and `reconstructing`. Failed result requests remain HTTP 409. The existing string error code and upload panel support this response. Invalid optional profiles are skipped. API mode loads backend artifacts only. The ICT head template and its metadata are for mock mode.

## Ready result

The response contains `job_id`, `status: ready`, `elapsed_ms`, `artifacts`, `model`, `capabilities`. Artifact keys are `baseline_glb`, `metadata`, `landmarks`, `nose_regions`, `masks`, `model` and optional `texture`; values are relative URLs `/files/<job_id>/<filename>`. Resolve them against API base. `model` conforms to `shared/contracts/model.schema.json`; `artifacts.model` downloads that same standardized model JSON. `artifacts.metadata` points to AI provenance/timing metadata. These are separate documents.

`capabilities` contains `editable_mesh`, `photo_projected_texture` and the six tools (`dorsal_hump`, `tip_projection`, `tip_rotation`, `tip_width`, `alar_width`, `bridge_width`). Structural acceptance cannot prove visual likeness or real photo provenance; real integration needs inspection.

The default backend adapter remains unavailable in this branch; successful API integration with Person 3 is not claimed. Separately supplied real FaceVerse artifacts have passed local identity/rotation/export QA, documented in [Real FaceVerse validation](width-deformation-safety.md#real-faceverse-validation). `tests/test_api.py` exercises the ready route using a visibly named **SYNTHETIC-TEST** sphere adapter only; that adapter is never selected by the runtime. Mock UI data must be labelled as mock and must never be submitted as hidden-test reconstruction.

## Slider contract and bridge

| JSON/Python identifier | Min | Max | Unit |
|---|---:|---:|---|
| `dorsal_hump_mm` | -4 | 2 | estimated mm |
| `tip_projection_mm` | -4 | 4 | estimated mm |
| `tip_rotation_deg` | -15 | 15 | degrees |
| `tip_width_mm` | -3 | 1 | estimated mm |
| `alar_width_mm` | -4 | 2 | estimated mm |
| `bridge_width_mm` | -2 | 2 | estimated mm |

Canonical `RH_Y_UP_Z_FORWARD`: +Y up, +Z anterior, X lateral; +X declared left, −X right. Preserve GLB positions, index order, UV/materials, and baseline scale. Do not recenter/scale mesh buffers after masks bind. Camera framing may change without modifying those buffers.

The Python engine is `geometry.deform.apply_nose_modifications(base_vertices, faces, region_masks, parameters, mm_to_world) -> ndarray`. All six keys are required each time. RegionMasks requires the exported baseline fingerprints, five named weight arrays, centerline, explicit pivot and `width_pairs` documented in the AI handoff. It is **not executable TypeScript** and no local Three.js bridge has been implemented. There is no HTTP deformation endpoint in this milestone. Person 2 must port the documented formulas into `DeformationBridge` (owned frontend code) and compare its outputs against Python fixtures before claiming interactive geometry integration. Do not call reconstruction per drag event.

Formulas: add independent deltas from baseline. Dorsal hump adds `p*scale*dorsal_hump_weight` to Z. Tip projection adds `p*scale*tip_weight` to Z. Width values target **total** change, half per side. The nominal `p*scale*0.5*weight` field is now combined across tools, smoothly limited using explicit pair distance and attenuated by a common triangle-quality line search. Port the [complete safety method](width-deformation-safety.md), not the previous constant signed displacement. `apply_nose_modifications_with_report` returns requested widths plus pair/global attenuation diagnostics; the array-only API warns on attenuation. Do not display an attenuated target as an exact achieved mm measurement. Positive tip rotation raises anterior vertices: rotate baseline-relative `(vertex-pivot)` around X by `-degrees`, then add `(rotated-local)*tip_weight`. Do not rotate already-projected/width-modified vertices. Recompute normals after updating positions. Faces/UV never change.

Keep immutable baseline positions. Reset all six values to zero; zero reproduces baseline exactly. Undo stores full parameter snapshots (target at least 20 per master plan), not deformed positions. Recompute from baseline after each undo/reset. Use the supplied `width_pairs` (one-to-one +X/−X index pairs covering all active lateral influence). Paired tip/bridge/combined-alar weights must agree within 1e-12. Reject nonzero width edits without verified pairs (`symmetry_unavailable`); do not infer anatomy from nearest vertices. Mirror displacement preserves an asymmetric baseline; biological correspondence still needs Person 3 review.

Default scale: `{"unit":"mm_estimated","mm_to_world":null,"source":"pending_calibration"}`. Disable nonzero mm edits when coefficient is null; Python raises `ScaleUnavailable.code = scale_unavailable`. Degree-only rotation can work without metric calibration. A positive coefficient requires nonpending source and method/reference/assumption in `notes`; carry these unchanged. Label values “mm (tahmini)”; no clinical precision or surgery-result guarantee.

## Null-scale UI and safety requirements

- When `mm_to_world` is null, the five nonzero `*_mm` controls must be disabled or clearly blocked with “calibration required”; changing a displayed number must not look like an active geometric operation. A restored nonzero mm state must not be shown/exported as an applied edit. The Python guard remains `ScaleUnavailable`, not an automatic fallback coefficient.
- `tip_rotation_deg` is an independent degree-based control. Local real-mesh −15°/+15° rotation and export/reload passed; this does not validate the mm tools. Geometry rejection still needs an understandable error state.
- `apply_nose_modifications_with_report` is the reference diagnostic API. If `WidthAttenuationWarning`, `attenuated`, `pair_min_fraction` or `triangle_fraction` indicates a reduced field, show the nominal request separately from the applied result. There is no single measured achieved-mm value after spatial saturation.
- Do not port the former constant signed displacement shortcut to TypeScript. The bridge must reproduce the complete explicit-pair, smooth distance-aware and triangle-safety behavior, including rejection and diagnostics. This documentation change implements no frontend code.
- A future reference-input flow needs an actual matched physical measurement or an explicitly chosen, sourced uncertainty-labelled estimate; do not prefill an assumed IPD or infer metric scale from the model size. See [the calibration decision and missing correspondence evidence](scale-calibration-decision.md).

## Export and timing

Original export uses unchanged baseline GLB. Modified export uses current baseline-relative positions and recalculated normals, preserving texture/material/UV/topology. Reopen exported GLB to check them. `geometry.export.export_modified_glb` provides a tested Python reference helper, not a browser export implementation.

JSON uses `shared/contracts/changes.schema.json`: `schema_version: 1.0`, pseudonymous `subject_id`, `model_id`, canonical `coordinate_system`, `scale`, all six `modifications`; optional RFC3339 `created_at`, optional nonempty `app_version`. Unknown properties are rejected. Do not make `app_version` mandatory. See valid/invalid JSON fixtures in `tests/fixtures/`.

Backend `elapsed_ms` measures body receipt through terminal backend processing, including validation/queue wait. It freezes at completion. It does **not** cover the browser's upload initiation, GLB download or edit-ready rendering. Measure frontend t0 at upload start and t5 when model loaded and controls enabled; report t5−t0 separately. No 30 FPS, viewer latency, full reconstruction or hidden-test time claim has been measured yet.
