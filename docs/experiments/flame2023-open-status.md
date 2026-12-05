# FLAME 2023 Open migration status

## WP0: baseline, SHA and privacy

Isolated branch `experiment/flame2023-open-pipeline`, checkout
`/Users/berkan/.codex/worktrees/flame2023-open-pipeline/3d-rhinoplasty-simulator`.
Fetched origin on 5 December 2026. `origin/integration-ai-combined` remains
`4ff360a5125ae4e402dcae5ec51a8b99bcb8f820`; `origin/integration` is
`204d83f9538d6004cf48b40da6d4aca2917f245f`, an ancestor of the selected integration.
No integration/main merge or modifications to other worktrees. The original
frontend-deformation worktree was dirty and is preserved.

Reviewed Stage A at `0e479e450b7252a11cd1954d8d25ea342703756a` read-only.
Ported strategies, not FaceVerse topology/code: shared identity, separate nuisance,
robust normalized residuals, face budget rollback and scoring-only holdout.
Legacy FaceVerse is preserved separately; no silent production fallback is allowed.

Architecture map: `ai/reconstruct.py` is the legacy front-geometry FaceVerse route;
`services/api/compose_ai.py` owns lazy composition; `geometry/` binds masks to exact
reloaded buffers; `shared/contracts/` validates indexed textured output; `apps/web/`
already contains six views, immutable deformation, undo/reset, split/wipe and exports.
New code lives in `ai/flame2023/`, retaining the API return contract.

Official local asset is read in place at `~/Models/FLAME2023/flame2023_Open.pkl`:
SHA-256 `e75a0990728ba038c7da2a420ae4396f7ddd7781366c13026066c5b24f127623`.
The supplied filename, matching package README and embedded SUPR expression metadata
support the Open version. The official site names the same filename and Open license;
no independently published publisher checksum was found. The hash pins these exact
local bytes; it is not a claim of cryptographic publisher attestation.

Official model license: https://flame.is.tue.mpg.de/modellicense.html (Open section),
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. Academic versions have different
terms. No upstream landmark embeddings, masks, UVs or texture assets were imported.
London dataset inventory and citation are in `docs/data/london-face-set.md`.

The user-supplied master prompt is the execution specification. A 13-page local
`~/Downloads/Hackathon_3D_Burun_Yarisma_Raporu.pdf` was read; the exact `(3)` filename
was not present. Its F1–F19, 40/30/20/10 scoring, six tools and 6 December 12:30 freeze
match the master prompt. It remains outside Git. This filename difference is recorded,
not silently represented as a verified identical PDF version.

## WP1: real asset decoder

Actual arrays: template 5023×3, faces 9976×3, combined basis 5023×3×400,
pose basis 5023×3×36, regressor 5×5023, skinning 5023×5, joint tree 2×5.
Embedded `supr_expression_metadata` says `expr_components=last_100`, `n_expr=100`:
300 identity + 100 Open expression components. Five joints, parent order checked.
UV absent. Coordinate units not proven; `mm_to_world=null`.

Independent differentiable blend-shape/pose-corrective/LBS implementation; no MICA,
DECA, EMOCA or FaceVerse decoder code copied. Restricted numerical pickle reader,
exact filename/hash gate, schema/finite/weights/tree checks. Real forward at zero
pose reproduces the template, gradients are finite. Known synthetic perturbations
change geometry while preserving indices.

Initial test command (separate Python 3.11.18 / Torch 2.7.1 environment):
`FLAME_MODEL_PATH=... /tmp/rhino-flame-venv/bin/python -m pytest tests/test_flame2023.py -q`
Result: **7 passed, 0 failed, 0 skipped** (5.53 s). One test uses the actual asset;
remaining tests are explicitly synthetic. This is not real-photo fitting evidence.

Private template QA: `/tmp/flame2023-private/template/` contains six standard views,
identity/expression perturbation sheet and offline `surface_picker.html`. Actual
template has zero collapsed triangles; minimum area 3.67e-8 in unverified model units.
CPU QA run 6.13 s including 12 renders; not inference latency. No VRAM/RTX measurement.
No true 3D accuracy or A/B/C real-subject result exists yet.

## Remaining acceptance gates

WP2: approve surface correspondences and 2D visibility after overlay review; calibrate
yaw sign from the dataset. WP3: run real A/B/C with a held-out view and fixed nuisance
policy. WP4: supply reviewed FLAME ROI/mirror pairs and six anatomical vertex references;
no guessed vertex IDs. WP5: inspect real-photo UV charts/coverage and seams. WP6–7:
real API→GLB→editable viewer gate requires all reviewed assets; never publish template
as a reconstructed participant. WP8: RTX 5070 cold/warm and upload-to-editable timing
requires access to the actual NVIDIA host. Residual remains off without independent
registered 3D evidence. Optional video is not implemented.

Do not declare the end-to-end goal complete until all these gates pass.
