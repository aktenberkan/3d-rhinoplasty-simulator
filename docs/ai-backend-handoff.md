# Person 3 → backend handoff

Current default: `services.api.compose_ai:app` is FLAME 2023 Open. See
[FLAME runbook](flame2023-open-runbook.md) and
[measured migration status](experiments/flame2023-open-status.md).
The FaceVerse setup below is retained as legacy reference; its explicit entry point
is `services.api.compose_faceverse_legacy:app`. It is never an automatic fallback.
FLAME anatomical review, justified scale, real six-tool/API acceptance and RTX timing
remain pending; local real-photo diagnostic output is explicitly unverified.

## Legacy FaceVerse handoff

Status: the dedicated API composes Person 3's `ai.reconstruct.FaceVerseAdapter`. Person 3 owns inference, fitting, landmark correspondence and texture generation under `ai/`. RTX 5070 end-to-end acceptance of this composition is pending.

## Injection and signature

The backend defines `services.api.adapter.ReconstructionAdapter`. The FaceVerse adapter implements this public method:

```python
def reconstruct_subject(
    front_path: str, right_45_path: str, left_45_path: str,
    right_profile_path=None, left_profile_path=None, video_path=None,
    output_dir=None,
) -> dict:
    ...
```

Paths are generated, validated local paths; three photos are required, optional fields are `None`. Do not rename/move caller inputs. The backend serializes adapter calls and deletes input directories when a job finishes/fails. Copy nothing into public artifacts except approved outputs. The API checks the MP4 container header. This adapter records a provided video as unused. It checks photo pose, face count and landmarks before texturing. The adapter returns after photo texturing and export finish.

On the trusted GPU host, activate the Python 3.9.25 environment configured in [ai/README.md](../ai/README.md). Keep the API/dev lockfiles and install the optional AI layer there. Use an external Git checkout of FaceVerse V4 with its built Sim3DR extension, required data files and NVIDIA CUDA support. Set `FACEVERSE_V4_DIR` if the checkout differs from `~/workspace/rhino-ai/FaceVerse_v4`.

```bash
python -m uvicorn services.api.compose_ai:app --host 0.0.0.0 --port 8000 --workers 1
```

Restrict access to the private/trusted network and set `NOSE_ALLOWED_ORIGINS` to the exact frontend origins. The compose app defers runtime imports and CUDA initialization until the first job, then reuses the FaceVerse adapter and its process-wide runner. `adapter_configured` and `adapter_available: true` indicate injection only. The default `services.api.main:app` reports `not_ready` and `adapter_unavailable`.

## Return value and files

Return `{'model': <model.schema.json instance>, 'artifacts': {...}}`. Artifact values are flat filenames relative to the supplied output directory, never absolute paths, URLs, subdirectories, symlinks or input paths. Filenames must be distinct; `model.json` is reserved for backend metadata:

| Artifact key | Example filename | Requirement |
|---|---|---|
| `baseline_glb` | `original.glb` | Real textured, indexed canonical head mesh |
| `metadata` | `reconstruction_metadata.json` | Provenance and actual stage timings |
| `landmarks` | `landmarks.json` | Explicit exported vertex correspondence |
| `nose_regions` | `nose_regions.json` | Mask binding and anatomical pivot |
| `masks` | `nose_regions.npz` | Five numeric arrays; no pickle |
| `texture` | `albedo.png` | Optional external copy; GLB texture must also be embedded |

The backend assigns `/files/<job_id>/...` URLs and writes a validated `model.json`. Placeholder URLs in the returned model must be nonempty but are replaced; texture URL may be null for embedded texture. `model_id`/`subject_id` are pseudonymous IDs, not real names. Required model fields remain those in `shared/contracts/model.schema.json`.

For this first implementation the GLB must have one indexed editable mesh primitive, one scene instance and an identity node transform. Bake the canonical transform **inside the AI adapter**, before exporting and binding masks. Separate eyeballs/teeth primitives from upstream need a reviewed flattening/correspondence strategy in the adapter; do not silently let Trimesh merge/reorder them. This gate is stricter than a general GLB viewer and must be checked early.

`model.mesh.vertex_count`, `face_count`, `vertex_order_hash`, `topology_id` must match reloaded GLB buffers with `process=False`. Include per-vertex finite UVs and an embedded texture; `texture.source = projected_user_photos`. The backend verifies structure and texture presence, but cannot prove likeness, multi-view contribution, texture provenance or licence permission from a label. Person 3 and Team Lead must inspect real outputs.

## Fingerprints and region masks

Use `geometry.nose_regions.mesh_identity(exported_vertices, exported_faces)`, returning `(vertex_order_hash, topology_id)`. Compute **after** GLB float32 quantization/reload, not from pre-export float64 arrays. Each SHA256 input is Python `str(array.shape).encode()` followed by contiguous little-endian array bytes: `<f8` for baseline positions, `<i8` for faces. Positions hash binds baseline values as well as indexing; it is not an upstream model ID. `topology_id` here is the content fingerprint of the ordered faces.

NPZ contains exactly these intended named `(N,)` float arrays, each finite and in `[0,1]`:

| Name | Meaning |
|---|---|
| `dorsal_hump` | Smooth dorsal ridge influence, taper to radix/tip |
| `tip` | Tip projection, rotation and width; zero on alar/subnasale anchors |
| `alar_left` | +X alar influence only |
| `alar_right` | −X alar influence only |
| `bridge` | Bridge width, disjoint from tip support |

`nose_regions.json` contains `coordinate_system`, `vertex_order_hash`, `topology_id`, `pivot: [x,y,z]`, `centerline_x`, and `width_pairs: [[positive_x_index, negative_x_index], ...]`. Supply a measured subnasale/base pivot and explicit canonical centerline; the backend does not infer anatomy. +X is the declared left-side convention and −X right, consistent with the frontend reference cameras; Person 3 must verify anatomical signs during canonical transformation.

For width tools, supply explicit integer `(K,2)` `width_pairs` from the real topology mapping. First index is on +X, second on −X. Pairs must be in range, one-to-one and cover every noncenterline vertex with positive tip/bridge/alar influence. The binder checks paired tip weights, bridge weights and combined alar weights agree with absolute tolerance 1e-12; otherwise it rejects the masks. Baseline positions need not be mirror images: equal opposite displacements preserve existing facial asymmetry. The backend does not infer correspondence using nearest neighbours or guessed anatomy. Explicit optional `width_fixed_vertices` keeps curved midline X coordinates unchanged during width edits without flattening the baseline; projection/rotation can still move these vertices. They must be unique integer indices disjoint from width pairs, expanded through all UV copies. Each width tool still requires paired lateral support. Anatomy still requires Person 3 review; arithmetic validation cannot prove biological correspondence. All five masks and each lateral width region must be nonempty before the API advertises six editable tools. Use smooth falloff weights (`smooth_falloff` helper), no hard clipping at ROI boundaries.

`geometry.nose_regions.RegionMasks(...)` copies/freezes weights and supplied pairs and validates fingerprints before deformation. Without pairs, zero/projection/rotation remain possible, but any nonzero width raises `SymmetryUnavailable.code = symmetry_unavailable`. The API requires verified pairs for a ready six-tool result. A bare dict of weights is rejected because it cannot prove binding. No remeshing, vertex sorting, welding, UV regeneration or transform is allowed after binding.

## Landmarks and metadata

`landmarks.json`:

```json
{
  "coordinate_system": "RH_Y_UP_Z_FORWARD",
  "landmarks": {
    "nasion": {"vertex_index": 123, "xyz": [0, 0, 0]}
  }
}
```

Numbers above describe structure only and are not valid anatomical correspondence. Supply all six: `nasion`, `pronasale`, `subnasale`, `alare_left`, `alare_right`, `columella`. Each actual index must be in range; `xyz` must equal that exported baseline vertex. This first seam uses vertex references; barycentric references require a coordinated extension rather than fabricated nearest-vertex matches.

Reconstruction metadata requires nonempty `model_name`, actual `model_repo_commit`, `weights_file`, `weights_sha256`, `license_status`, `source_views`, `scale`, `coordinate_system`, `timings`. `source_views` must include `front`, `right_45`, `left_45`. `scale` must equal the model scale. Record actual validation, landmark, warmup, per-view inference, multi-view fitting, texture and GLB export timings and peak RAM/VRAM as available. No fabricated commit/hash/benchmark. Preserve detailed fit/quality warnings and method notes as additional metadata; do not include identifying names or raw paths intended for the frontend.

Default scale is `{"unit":"mm_estimated","mm_to_world":null,"source":"pending_calibration"}`. A positive coefficient requires a nonpending permitted source plus `notes` explaining the method/reference/assumption. This remains estimated, never clinically precise.

## Failure and acceptance

An unavailable runtime or checkpoint produces `adapter_unavailable`. A required photo rejected by FaceVerse's face-count, yaw, sharpness or size checks raises `ViewValidationError`, an `InvalidViewError` at the adapter boundary. The API returns `invalid_view` with semantic stage `validating` and a fixed Turkish re-upload message. Job history still records `validating → queued → reconstructing → failed`. Rejected optional profiles are skipped. Other inference or validation errors become redacted `reconstruction_failed` jobs. The API never echoes internal view details, filenames, paths or stack traces. Invalid output prevents publication and removes that job's output directory. Preserve diagnostic logs only in the approved private environment.

Real acceptance: three approved views → genuine personal GLB with projected-photo texture → masks/landmarks tied to exported buffers → `/result` ready → slider/export checks → independent texture/likeness review. Include branch/commit, exact startup, output mapping, timing, VRAM/RAM and checkpoint licence evidence in the handoff. This acceptance has **not** been run.
