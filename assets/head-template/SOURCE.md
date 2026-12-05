# Head template — source and build

**What it is:** a generic, anatomically plausible head used in **mock mode only** (badge: "Şablon model • kişiye özgü
değil"). It is not a person, not a reconstruction, and not AI output. In API mode the app never falls back to it.

## Source

| | |
|---|---|
| Project | ICT-FaceKit (USC Institute for Creative Technologies) — https://github.com/USC-ICT/ICT-FaceKit |
| File | `FaceXModel/generic_neutral_mesh.obj` (ICT-FaceKit "Light" neutral mesh) |
| SHA-256 | `eedbc2576d8e5ea57f55255b8f98263213a1efb5431d8bfceed1d7aef10271f9` |
| License | MIT, Copyright (c) 2020 USC Institute for Creative Technologies — see `LICENSE.md` |
| Units / axes | centimetres, Y up, Z forward |

Only the OBJ and the repository's `LICENSE` were downloaded. The OBJ itself is **not** committed.

## Build

```bash
.venv/bin/python -I apps/web/scripts/head-template/build_head_template.py /path/to/generic_neutral_mesh.obj
```

Needs only numpy. Writes `apps/web/public/models/head_template.glb` and `head_template.meta.json`. Then:

```bash
cd apps/web && npm run check:head
```

Steps (details in the script's docstring):

1. Keep the head and neck surface (`M_Face` + `M_BackHead`, 100 % quads) and the eyeballs (sclera, iris). Teeth,
   tongue, lashes and the lacrimal/occlusion layers are dropped. The open neck ring is capped with a small fan.
2. Exact X symmetry: mirror pairs by position (max source distance 0.05 mm), positions averaged.
3. cm → m (`mm_to_world = 0.001`, valid for **this template only**), `RH_Y_UP_Z_FORWARD`, Frankfurt plane level,
   origin at the tragion midpoint.
4. Area-weighted normals, vertex colours (skin with a light cavity shade, sclera, iris).
5. 20 landmarks from the geometry and the five `deform.ts` nose masks with smooth falloff.

## Result

| | |
|---|---|
| Vertices | 17,203 |
| Faces | 17,102 quads + 182 triangles (98.9 % quads) |
| GLB | 1,033,144 bytes (uncompressed) |
| `meta.json` | ~470 KB (`quad_edges`, `symmetry_map`, landmarks, regions) |

## Deviations from the requested pipeline

- **numpy instead of Blender.** Blender is not installed. Same result: a cut, capped, symmetric quad mesh.
- **No UVs or texture.** The source has 560 UV seam vertices; splitting them would break `symmetry_map` and the
  single-index masks. Skin is a vertex colour with `MeshPhysicalMaterial`.
- **No meshopt/draco.** The uncompressed GLB is ~1 MB (below 3 MB) and stays readable by `npm run check:head`.

## Temporary parts (to review with Person 3)

Landmarks and nose masks were prepared in the frontend as a **first, temporary version** so the sliders can be
tested on a real head shape. Anatomy, landmarks and vertex masks are Person 3's responsibility; replace them with
the team's version when it exists. The simulation is illustrative and is not a medical result.
