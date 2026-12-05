// Python reference fixtures: positions + diagnostics + class/code + mutation behavior.
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { applyNoseModificationsWithReport, bindRegionMasks, DeformError, MASK_NAMES,
  type NoseParams, type Positions, type RegionInput } from '../../src/three/deform.ts';
import { meshIdentity } from '../../src/three/fingerprint.ts';
import { readNpz } from '../../src/three/npz.ts';
function decode(value: any): any {
  if (value && typeof value === 'object' && '$float' in value) return value.$float === 'nan' ? NaN : value.$float === 'inf' ? Infinity : -Infinity;
  if (Array.isArray(value)) return value.map(decode);
  if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, decode(v)]));
  return value;
}
const path = process.argv[2] ?? new URL('./fixture.json', import.meta.url);
const fx = decode(JSON.parse(readFileSync(path, 'utf8')));
const currentPythonHash = createHash('sha256').update(readFileSync(new URL('../../../../geometry/deform.py', import.meta.url))).digest('hex');
if (fx.python_reference_sha256 !== currentPythonHash) throw new Error('Stale fixture: Python reference source hash differs');
const summary = { cases: 0, passed: 0, failed: 0, geometries: fx.geometries.length,
  max_position_error: 0, max_pair_fraction_error: 0, max_triangle_fraction_error: 0,
  expected_error_classes: {} as Record<string, number>, attenuated_outputs: 0, adaptive_outputs: 0,
  failures: [] as string[], tolerances: { float32_position_abs: 1e-6, float64_position_abs: 1e-9, pair_fraction_abs: 1e-12, triangle_fraction_abs: 1e-8 } };
function assert(condition: boolean, label: string) { if (!condition) throw new Error(label); }
const identical = (a: ArrayLike<number>, b: ArrayLike<number>) => a.length === b.length && Array.from(a).every((x, i) => Object.is(x, b[i]) || x === b[i]);
for (const g of fx.geometries) {
  const typed = (values: ArrayLike<number>): Positions => g.dtype === 'float32' ? Float32Array.from(values) : Float64Array.from(values);
  const original = typed(g.vertices);
  const [vh, th] = await meshIdentity(original, g.faces);
  assert(vh === g.vertex_order_hash && th === g.topology_id, `${g.name}: fingerprint parity`);
  const npz = await readNpz(Uint8Array.from(Buffer.from(g.nose_regions_npz_b64, 'base64')).buffer);
  assert(Object.keys(npz).sort().join() === [...MASK_NAMES].sort().join(), `${g.name}: NPZ mask names`);
  for (const name of MASK_NAMES) assert(identical(npz[name], g.weights[name]), `${g.name}: NPZ ${name}`);
  for (const c of g.cases) {
    summary.cases++;
    const label = g.name + '/' + c.name;
    try {
      const base = original.slice() as Positions;
      let faces: Uint32Array | Float64Array = Uint32Array.from(g.faces);
      const weights = Object.fromEntries(MASK_NAMES.map((name) => [name, Float64Array.from(g.weights[name])])) as Record<string, Float64Array>;
      let pairs = g.width_pairs?.map((p: number[]) => [...p]) ?? null;
      let pivot = [...g.pivot];
      if (c.mode === 'vertex_nan') base[1] = NaN;
      if (c.mode === 'vertex_inf') base[1] = Infinity;
      if (c.mode === 'bad_face') faces[0] = base.length / 3;
      if (c.mode === 'duplicate_face_index') faces[1] = faces[0];
      if (c.mode === 'float_faces') faces = Float64Array.from(faces);
      if (c.mode === 'mask_short') weights.tip = weights.tip.slice(0, -1);
      if (c.mode === 'mask_nan') weights.tip[0] = NaN;
      if (c.mode === 'mask_inf') weights.tip[0] = Infinity;
      if (c.mode === 'mask_range') weights.tip[0] = 2;
      if (c.mode === 'bad_pivot') pivot = [0, 1];
      if (c.mode === 'pairs_reversed') pairs = pairs.map((p: number[]) => p.reverse());
      if (c.mode === 'pairs_duplicate') pairs.push(pairs[0]);
      if (c.mode === 'pairs_short') pairs = pairs.slice(1);
      if (c.mode === 'pairs_fractional') pairs = pairs.map((p: number[]) => Float64Array.from(p));
      if (c.mode === 'unequal_weights') weights.tip[weights.tip.findIndex((v) => v > 0)] *= .5;
      if (c.mode === 'no_pairs') pairs = null;
      let out: ReturnType<typeof applyNoseModificationsWithReport> | undefined;
      let thrown: unknown;
      try {
        let masks = bindRegionMasks(base, { weights, pivot, centerlineX: g.centerline_x, widthPairs: pairs, widthFixedVertices: g.width_fixed_vertices } as RegionInput, faces);
        if (c.mode === 'changed_baseline') base[2] += .01;
        if (c.mode === 'changed_topology') {
          const a = faces.slice(0, 3); faces.set(faces.subarray(3, 6), 0); faces.set(a, 3);
        }
        if (c.mode === 'forged_masks') masks = {} as typeof masks;
        const before = base.slice(), beforeFaces = faces.slice();
        out = applyNoseModificationsWithReport(base, masks, c.params as NoseParams, c.mm_to_world);
        assert(identical(base, before) && identical(faces, beforeFaces), 'input arrays mutated');
        const second = applyNoseModificationsWithReport(base, masks, c.params, c.mm_to_world);
        assert(identical(out.positions, second.positions) && JSON.stringify(out.report) === JSON.stringify(second.report), 'nondeterministic replay');
        masks.weights.tip.fill(0);
        const third = applyNoseModificationsWithReport(base, masks, c.params, c.mm_to_world);
        assert(identical(out.positions, third.positions), 'bound weights leaked mutable state');
      } catch (e) { thrown = e; }
      if (c.error) {
        assert(thrown instanceof DeformError, `expected ${c.error.class}/${c.error.code}, got ${String(thrown)}`);
        const error = thrown as DeformError;
        assert(error.name === c.error.class && error.code === c.error.code,
          `expected ${c.error.class}/${c.error.code}, got ${error.name}/${error.code}`);
        summary.expected_error_classes[error.name] = (summary.expected_error_classes[error.name] ?? 0) + 1;
      } else {
        assert(!thrown && !!out, `unexpected ${String(thrown)}`);
        const actual = out!;
        assert(actual.positions.constructor === original.constructor, 'wrong output dtype');
        const expected = c.expected;
        let worst = 0;
        for (let i = 0; i < actual.positions.length; i++) worst = Math.max(worst, Math.abs(actual.positions[i] - expected.positions[i]));
        summary.max_position_error = Math.max(summary.max_position_error, worst);
        assert(worst <= (g.dtype === 'float32' ? 1e-6 : 1e-9), `vertex error ${worst}`);
        const pairError = Math.abs(actual.report.pair_min_fraction - expected.report.pair_min_fraction);
        const triangleError = Math.abs(actual.report.triangle_fraction - expected.report.triangle_fraction);
        summary.max_pair_fraction_error = Math.max(summary.max_pair_fraction_error, pairError);
        summary.max_triangle_fraction_error = Math.max(summary.max_triangle_fraction_error, triangleError);
        assert(pairError <= 1e-12, `pair fraction error ${pairError}`);
        assert(triangleError <= 1e-8, `triangle fraction error ${triangleError}`);
        assert(actual.report.attenuated === expected.report.attenuated, 'attenuation flag differs');
        assert(JSON.stringify(actual.report.requested_width_mm) === JSON.stringify(expected.report.requested_width_mm), 'requested parameter report differs');
        if (actual.report.attenuated) summary.attenuated_outputs++;
        if (actual.report.triangle_fraction < 1) summary.adaptive_outputs++;
        if (Object.values(c.params).every((v) => v === 0)) assert(identical(actual.positions, base) && actual.positions !== base, 'zero identity/copy failed');
      }
      summary.passed++;
    } catch (e) {
      summary.failed++;
      summary.failures.push(label + ': ' + String(e));
      console.error('FAIL', label, String(e));
    }
  }
}
writeFileSync(process.env.PARITY_REPORT ?? new URL('./parity-report.json', import.meta.url), JSON.stringify(summary, null, 2));
console.log(JSON.stringify(summary, null, 2));
if (summary.failed) process.exitCode = 1;
