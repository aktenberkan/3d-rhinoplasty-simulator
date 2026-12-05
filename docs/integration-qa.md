# Integration and hidden-test gates

## Local executable gates

Run from repository root in the isolated Python 3.9 environment:

```bash
python scripts/check_environment.py
python -m pip check
python -m pytest -q
python -m jsonschema --help
ruff check .
python scripts/benchmark.py --case sliders --iterations 30
python scripts/smoke_api.py
```

`smoke_api.py` starts an actual loopback-only Uvicorn subprocess, uploads generated PNGs, polls failure with the unavailable adapter, checks result status and input cleanup, then stops the subprocess. It is not a successful reconstruction test. Unit tests separately use a synthetic sphere adapter for the ready/artifact path. No real face fixture is committed.

## Real artifact / Person 3 gate — pending

- Obtain actual adapter branch/commit and exact composition/startup command.
- Review checkpoint source, licence/terms, SHA256 and actual repository commit separately from code licence.
- On Windows, verify GPU/runtime/native-extension compatibility, warmup and peak VRAM/RAM.
- Run three approved views, confirm how each affects fit/texture; inspect actual personal likeness.
- Validate single-primitive indexed GLB, canonical transform, UV/photo texture, counts and exported baseline hashes.
- Validate six anatomical correspondences, mask smoothness/anchors, side convention and explicit `width_pairs` (full lateral coverage and equal opposing weights); empty tool masks must fail readiness.
- Run `python scripts/validate_mesh.py <private-output>/original.glb`.
- Use real `RegionMasks` and all six parameter limits; inspect flipped triangles/self intersections, seams and non-ROI stability. Reopen modified GLB with texture.
- Do not weaken mask/hash validation to force an incompatible output through; coordinate a real adapter fix.

## Frontend / Person 2 gate — pending

- Set private LAN API base and exact CORS origin.
- Test required/optional uploads, consent, bad files and polling terminal states.
- Verify baseline GLB load, six camera signs/framing and shared before/after camera state.
- Compare local deformation bridge against the Python formulas on identical synthetic buffers.
- Test six tools, null-scale disabled mm controls, reset/undo, ROI boundary/normals and texture stability.
- Test curtain/side-by-side, original and modified GLB reimport, schema-valid JSON export.
- Run actual frontend build; measure M1 viewer FPS and local slider latency.

## Windows deployment gate — pending

Use `development-setup.md` PowerShell commands in a reviewed candidate environment. The Mac's Windows-target dependency resolution is supporting evidence only, not a Windows runtime test. Run pip check/imports/tests/smoke on Windows, then validate combined AI dependencies and the real GPU adapter before claiming readiness. Keep one worker, private network only and a cold-start recovery procedure. Never expose or serve raw inputs.

## Hidden test rehearsal — pending

Use approved data only. First K1, then optional K2/K3 after K1 succeeds. Record t0 upload start, validation/landmark/inference/texture/export durations, t5 viewer edit-ready and real desktop clock. Backend elapsed excludes browser completion. Required K1 gate: actual personal textured editable mesh within 10 minutes; do not reuse previous subject models or claim cached/mock reconstruction. Run K1 twice with fresh data/jobs and record actual results. No rehearsal has been performed.

Code freeze per original plan: 6 December 2026 12:30 Europe/Istanbul; hidden test 12:30–13:00. Do not create release tags, merge branches, push or publish without Team Lead approval.

## Shutdown / data deletion checklist

- Stop the single backend process before deleting private runtime data.
- Normal completed/failed jobs remove generated input directories automatically; a crash can leave inputs behind.
- Team Lead and Person 3 inspect `runtime/inputs/`, approved custom input roots and all job output directories after a crash/event.
- Following organiser instructions, explicitly approve and remove participant inputs, crops, videos, landmarks, textures, meshes and logs/backups containing identifying data at event end.
- Leave repository markers (`outputs/README.md` etc.) and unrelated user data intact. No bulk deletion command is executed by this milestone.
- Confirm temporary test directories contain only synthetic fixtures; never put participant data in Git/issues/slides/portfolio recordings or public services.
