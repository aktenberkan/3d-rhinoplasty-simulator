# Person 3 → backend handoff

Status: **interface only**. The default service has no AI implementation. Never treat synthetic test outputs as participant reconstruction. Person 3 owns all inference, fitting, landmark correspondence and texture generation under `ai/`.

## Injection and signature

The backend defines `services.api.adapter.ReconstructionAdapter`. Implement a wrapper with this public method (the upstream internal API is not assumed):

```python
def reconstruct_subject(
    front_path: str, right_45_path: str, left_45_path: str,
    right_profile_path=None, left_profile_path=None, video_path=None,
    output_dir=None,
) -> dict:
    ...
```

Paths are generated, validated local paths; three photos are required, optional fields are `None`. Do not rename/move caller inputs. The backend serializes adapter calls and deletes input directories when a job finishes/fails. Copy nothing into public artifacts except approved outputs. MP4 is only container-header checked by the API: decoding, duration/5–10s policy, quality, pose, face count and landmark validation belong to this adapter. Return only after real photo texturing and export finish.

After implementing the real wrapper, compose it from a Team Lead-owned entrypoint:

```python
from services.api.main import create_app
# Import the actual Person 3 wrapper only once its real name is agreed.
app = create_app(adapter=verified_adapter_instance)
```

Run that module with `python -m uvicorn <composition_module>:app --workers 1`. This is a documented injection seam, not an existing working AI startup command. The default `services.api.main:app` remains unavailable until that integration is made. `health.model_status: adapter_configured` means an object was injected, not that checkpoint/inference was tested.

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

For width tools, supply explicit integer `(K,2)` `width_pairs` from the real topology mapping. First index is on +X, second on −X. Pairs must be in range, one-to-one and cover every noncenterline vertex with positive tip/bridge/alar influence. The binder checks paired tip weights, bridge weights and combined alar weights agree with absolute tolerance 1e-12; otherwise it rejects the masks. Baseline positions need not be mirror images: equal opposite displacements preserve existing facial asymmetry. The backend does not infer correspondence using nearest neighbours or guessed anatomy. Centerline vertices remain fixed. Anatomy still requires Person 3 review; arithmetic validation cannot prove biological correspondence. All five masks and each lateral width region must be nonempty before the API advertises six editable tools. Use smooth falloff weights (`smooth_falloff` helper), no hard clipping at ROI boundaries.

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

Raise `AdapterUnavailable` if the adapter/checkpoint cannot actually run. Other exceptions become a redacted `reconstruction_failed` job; stack traces/private paths are not exposed. Invalid output prevents publication and removes that job's output directory. Preserve diagnostic logs only in the approved private environment.

Real acceptance: three approved views → genuine personal GLB with projected-photo texture → masks/landmarks tied to exported buffers → `/result` ready → slider/export checks → independent texture/likeness review. Include branch/commit, exact startup, output mapping, timing, VRAM/RAM and checkpoint licence evidence in the handoff. This acceptance has **not** been run.
