# Safe width deformation — engineering method and QA

Branch: `fix/width-deformation-safety`, based on `integration` at `204d83f9538d6004cf48b40da6d4aca2917f245f`. The safety implementation was published as `2b8aadd5b57e35153e61e2699fbe731c2a0ebeb9`. The original automated fixtures below are synthetic; the separate real FaceVerse section records later local-artifact QA. No production metric calibration has been established.

## Cause and alternatives

The previous rule added a constant signed X offset `0.5 * mm_to_world * width_parameter * weight`. A vertex at distance `r` from the declared centerline can cross it whenever the inward offset exceeds `r`. Even preventing that crossing does not prevent two vertices on the **same** side from exchanging their lateral order, flattening/reversing a triangle. Smooth weights and correct anatomical pairs do not impose a Jacobian or triangle-quality constraint. The reported −1.33 tip / −0.67 bridge observations describe one subject; they are not baked into limits.

| Approach | Benefit | Limitation / decision |
|---|---|---|
| A: pair-aware hard contraction cap | Protects paired separation and each side | A hard cap kinks the response; cannot protect neighbouring triangles on the same side |
| B: distance-aware smooth displacement | Near-center vertices receive smaller inward steps; continuous saturation | Does not alone prevent same-side reordering or excessive widening |
| C: orientation/quality-aware adaptive scale | Can protect all affected triangles while preserving paired displacement | A single conservative scalar may reduce multiple active tools together; costs additional CPU work |

The implementation combines A's explicit pair budget, B's smooth saturation and C's global adaptive scale. A synthetic adversarial test demonstrates a triangle that would invert even though its vertices remain on the correct side after pair saturation. Thus the global triangle check is necessary, not just a way to satisfy endpoint tests.

## Pair-aware smooth field

Keep the six parameter names and public `LIMITS` unchanged. Parameters still target **total nominal width change**, half per side; they are not silently reinterpreted as percentages. Combine the three active width targets into one pair displacement first, so overlapping masks and opposing parameters are evaluated together.

For each caller-supplied `RegionMasks.width_pairs` entry `(positive_x_index, negative_x_index)`:

- `r+ = x+ - centerline_x`, `r− = centerline_x - x−`, both positive by existing binding validation.
- Use the common minimum of the two corresponding mask weights. This respects their existing 1e-12 equality tolerance, produces exact opposing displacements and preserves zero mask boundaries rather than spreading a tiny nonzero weight across an anchor.
- Requested signed displacement `d = 0.5 * scale * sum(parameter * common_weight)`, measured on the +X side.
- For widening (`d >= 0`), retain `d` initially.
- For narrowing, let `a = 0.8 * min(r+, r−)` and apply `d_safe = -a * tanh((-d)/a)`.
- Apply `+d_safe` to the positive vertex and `−d_safe` to its supplied counterpart. Never infer pairs with nearest-neighbour search.

`tanh` starts with unit slope and saturates smoothly; no hard per-vertex clipping is introduced. Each vertex retains at least 20% of its original centerline distance, and the pair retains at least 20% of its original separation. The closer side controls the budget, preserving the asymmetric pair midpoint instead of making the face symmetric. Centerline vertices have no width field. A subsequent common factor in `[0,1]` cannot invalidate these guarantees.

Only supplied mask support moves; faces, vertex order, UVs, materials, landmarks and input buffers are untouched. Anatomical correctness and spatially smooth source masks remain the mapper's responsibility. This method cannot repair incorrect or discontinuous anatomical correspondence.

## Triangle-aware continuous line search

First calculate the other three controls from the original baseline exactly as before. Call their rounded output `b`. The width path is `P(t) = b + t * (lateral_field, 0, 0)` for `0 <= t <= 1`.

All changes on this path are parallel to X, so each triangle's unnormalised normal is **affine** in `t`: `n(t) = n(0) + t*n_delta`. The quadratic cross term vanishes because both displaced edge components are parallel. Each squared edge length is a quadratic `a*t² + b*t + c`. This gives inexpensive bounds over the **whole segment**, not just the endpoint:

- Normal projection `dot(n_baseline, n(t)) / |n_baseline|²` is at least **0.20**. In particular it stays positive, ruling out winding inversion and zero area.
- Every edge stays between **0.25× and 4×** its baseline length. Quadratic minima use the clipped stationary point; maxima are at endpoints.
- Triangle shape `|normal| / sum(squared_edge_lengths)` remains at least **0.20×** its baseline value. A conservative sufficient bound uses the smallest projected area and the largest edge sum over the segment.

These are engineering quality floors, not clinical or anatomical limits, and they are intentionally conservative. A skinny baseline remains skinny; the method prevents a large additional relative loss rather than claiming to fix it. No global collision, self-intersection, anatomical correctness or surgical-outcome guarantee follows.

The segment bounds form a monotone safe-prefix predicate: projected minima cannot increase as the segment expands; edge/shape worst cases cannot improve. If the full field fails, 32 deterministic bisection steps find the largest accepted prefix to that precision. A single scalar multiplies the **entire** lateral field, preserving pairs and falloff without introducing local vertex-by-vertex corrections or hard spatial seams. It may attenuate widening as well as narrowing.

Calculations promote geometry to float64 for robust cross products, including small-world-unit float32 inputs. The actual returned input dtype is checked again. If rounding crosses a quality boundary, up to eight further parts-per-million backoffs are attempted; otherwise `UnsafeDeformation(code='unsafe_deformation')` is raised. There is no discontinuous half-step fallback. Parameter-sweep tests exercise the transition into adaptive attenuation.

A degenerate baseline is rejected, including an identity request. For valid baseline geometry, all-zero parameters still return an **exact independent baseline copy**. If the non-width candidate is already unsafe, the call is explicitly rejected; this implementation does not silently attenuate projection/hump/rotation or use width to hide their failure. The original `geometry/export.py` winding/collapse guard is unchanged and remains the independent export gate.

## API and truthful attenuation

Existing compatible API:

```python
vertices = apply_nose_modifications(base_vertices, faces, region_masks, parameters, mm_to_world)
```

It still requires all six parameters and returns only an ndarray. If width attenuation is applied, it emits `WidthAttenuationWarning` so the nominal request is not silently represented as an exact achieved mm edit.

For interactive integration and QA, use the additive companion:

```python
vertices, report = apply_nose_modifications_with_report(
    base_vertices, faces, region_masks, parameters, mm_to_world
)
```

`report` contains:

- `requested_width_mm`: unchanged three nominal width inputs.
- `pair_min_fraction`: smallest achieved/requested magnitude ratio over nonzero pair requests after smooth pair saturation; other pairs can have different ratios.
- `triangle_fraction`: the common adaptive scale applied after saturation.
- `attenuated`: whether meaningful pair saturation or any global attenuation occurred.

There is no single achieved-mm parameter after spatial saturation. Do not multiply all slider values by `pair_min_fraction` and call those actual measurements. Keep diagnostics separate from the existing changes JSON schema unless a cross-team extension is reviewed. The frontend bridge must implement the same safety logic or use the Python results; copying only the old constant-displacement formula recreates the bug.

Scale policy is unchanged: nonzero mm values with null `mm_to_world` raise `ScaleUnavailable`. Degree-only rotation remains independently usable with null metric scale, subject to geometric validity. No coefficient, calibration, production scale metadata or parameter range was changed. Synthetic `TEST_SCALE = 0.1` is only a test coordinate conversion, never a default FaceVerse calibration.

## Synthetic automated evidence and endpoint results

New `tests/test_width_safety.py` has **49 tests**. The complete suite has **139 tests**, including all original 90 unchanged tests. Commands:

```bash
.venv/bin/python -m pytest tests/test_width_safety.py -q
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check geometry/deform.py tests/test_width_safety.py
git diff --check
```

Executed results: targeted suite **49 passed in 0.49s**; full suite **139 passed in 1.30s**; Ruff, formatting and `git diff --check` passed. The legacy mixed negative-width test now emits one intentional `WidthAttenuationWarning`; it still passes and was not rewritten or suppressed.

The main synthetic mesh has 165 vertices / 240 triangles, narrow centerline-adjacent vertices, asymmetric left/right positions, fixed boundary rows and separate tip/alar/bridge supports. All six individual endpoints passed orientation, area/edge/shape floors, symmetry, non-ROI/centerline preservation, immutability, deterministic replay and textured GLB export/reload:

| Requested endpoint | Minimum pair fraction | Global triangle fraction | Export / reload |
|---|---:|---:|---|
| tip width −3 | 0.107446 | 0.937501 | Passed |
| tip width +1 | 1 | 1 | Passed |
| alar width −4 | 0.080584 | 0.937501 | Passed |
| alar width +2 | 1 | 0.604382 | Passed |
| bridge width −2 | 0.161167 | 0.937508 | Passed |
| bridge width +2 | 1 | 0.604382 | Passed |

**Attenuated rows do not achieve the full nominal physical width target.** They demonstrate safe acceptance with explicitly reported attenuation on this synthetic mesh, not exact reproduction of all requested mm edits. For every endpoint and all combined cases, exported index order, UV ordering and embedded texture were verified against baseline. Realistic FaceVerse limits may differ.

Combined tests enumerate all **27** min/zero/max combinations of the three widths (including all eight nonzero boundary corners), covering all narrowing, all widening, pair combinations, opposing directions and identity. All 27 exports/reimports passed. Additional tests cover the same-side inversion counterexample, float32 rounding and very small synthetic world units, translated centerline, smooth parameter sweeps, sampled accepted paths, unsafe non-width rejection, null-scale protection and an injected invalid engine output to prove the original export guard still rejects it.

Aggregate synthetic QA results are in ignored `outputs/width-safety-qa/summary.json`. They contain no real subject geometry. No actual FaceVerse, photo, landmark or mask file was added to Git.

## Synthetic runtime measurement

On this M4, the existing 32,768-vertex / 64,770-face benchmark (10 iterations, standard nonbinding parameters) reported about **30–31 ms median** per update including validation and safety checks. Combined median was **31.016 ms**, p95 **31.433 ms**. A binding search on a large mesh can cost more; this is not a worst-case latency guarantee or a measured FaceVerse/Windows/browser result.

## Real FaceVerse validation

The later local QA used actual supplied FaceVerse artifacts: baseline GLB, five region masks, anatomical landmarks and reconstruction metadata. The private `report.json` and `summary.txt` under the ignored real-QA output root were inspected; their input SHA256 checks still match the local sources. This section publishes only nonidentifying aggregate results, not participant assets, coordinates, mesh hashes, images or raw reports.

The real mesh contains **15,529 vertices / 30,836 triangles**, an embedded **4096×2048** texture, **5 masks**, **294 explicit width pairs** and **6 landmarks**. `load_editable_glb`, baseline/face fingerprints and RegionMasks binding were verified. These results are separate from the synthetic endpoint table above.

### A. Verified on the real mesh

- All-zero parameters reproduce an exact independent baseline copy; baseline export/reload has zero position error.
- `tip_rotation_deg = -15` and `+15` were accepted by `apply_nose_modifications_with_report` with null metric scale and no width attenuation. Both passed the unchanged `export_modified_glb` path and reload.
- Both rotation outputs and baseline had **0 inverted or zero-projected-area triangles and 0 zero-area triangles**. Area, edge and shape floors passed before and after reload.
- Ordered face indices, expected vertex indexing, UV ordering, embedded RGBA texture pixels and material properties were preserved.
- All six supplied landmark coordinates exactly match their baseline vertices. Landmark indices remain unchanged after deformation; expected deformed coordinates match reloaded vertices within float32 rounding. Maximum landmark reload discrepancy was approximately **3.69e-6 mesh units**, below 3.81e-6. Maximum discrepancy over all exported vertices was approximately **3.81e-6 mesh units**. These are not mm errors or physical measurement accuracy.

| Real public-API result, after reload | Min projected-area ratio | Edge-length ratio range | Min relative shape |
|---|---:|---:|---:|
| baseline zero | 1.000000 | 1.000000–1.000000 | 1.000000 |
| tip rotation −15° | 0.961157 | 0.984265–1.872893 | 0.713062 |
| tip rotation +15° | 0.279721 | 0.584872–1.092366 | 0.748631 |

### B. Not executed as production mm deformation

Production metadata remains `{"unit":"mm_estimated","mm_to_world":null,"source":"pending_calibration"}`. No coefficient was invented and no source metadata was modified.

The ten nonzero endpoint calls across `dorsal_hump_mm`, `tip_projection_mm`, `tip_width_mm`, `alar_width_mm` and `bridge_width_mm` returned the expected **ScaleUnavailable**. This proves the null-scale guard, not successful mm deformation. The **27 real min/zero/max mm width combinations were not executed as calibrated geometry edits**: identity was verified separately, and the other 26 requests were correctly blocked. No real-mm endpoint success follows from the synthetic table or the stress results.

### C. Separate dimensionless mesh-unit stress

The private QA also constructed **27 dimensionless (-1,0,+1) lateral stress fields** from actual pair radii and masks in world coordinates, without supplying mm parameters or a fabricated `mm_to_world`. They used the low-level safety guard; **27/27 were accepted and 26 required attenuation**. Global attenuation factors ranged approximately **0.295800–1.0**. The corresponding QA-only GLB serialization/reload checks also passed for all 27, preserving indexing, UV, RGBA texture and material. This serialization is **not** an `export_modified_glb` public mm-width API call.

After stress serialization, minimum projected-area ratio was approximately **0.207590**, edge ratios **0.2500000003–4.0000000191**, and minimum relative shape **0.251406**. The tiny upper-edge roundoff is within the existing 1e-6 float32 QA tolerance; thresholds were not relaxed. Centerline, support boundaries and paired displacement checks passed. These results show behavior of those mesh-coordinate stress fields, not achievement of nominal mm targets or validation of the public mm pipeline.

### Remaining limits

The real QA did not validate global self-intersection, anatomical correctness, personal likeness, clinical outcomes or physically calibrated distances. Existing side/back texture-fill transitions remain a separate asset-quality issue; preservation checks do not certify realism. Current deployment must keep the five mm controls unavailable while scale is null. See [the scale calibration decision](scale-calibration-decision.md) for verified source evidence, missing eye correspondence handoff and the conditional measurement-based proposal.

## Review scope and acceptance

Implementation changes only `geometry/deform.py`. `geometry/nose_regions.py` and `geometry/export.py`, backend validation, all existing tests, shared contracts, AI and frontend implementation remain unchanged. New tests plus relevant geometry/handoff documentation are the other edits. Current function signature, fingerprints, explicit pairing, all six limits and scale policy remain intact. No remeshing, reordering or baseline edits are used to force success.

The safety code at `2b8aadd5b57e35153e61e2699fbe731c2a0ebeb9` is ready for review on `fix/width-deformation-safety`. Later documentation records real rotation/export QA and a calibration decision without changing that algorithm. Real-mm geometry validation remains blocked by null scale; review the calibration evidence and frontend lock behavior before deployment. Nominal width requests may be attenuated or explicitly rejected if no representable safe candidate exists. No integration/main merge is performed by this work.
