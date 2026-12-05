// Compares the TypeScript port (src/three/deform.ts, npz.ts, fingerprint.ts) with the Python
// reference output in fixture.json. Run: npm run parity (generates the fixture first).
// The fixture records which geometry/deform.py commit produced it (fx.reference).
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import {
  applyNoseModificationsWithReport,
  bindRegionMasks,
  DeformError,
  SAFETY,
  type DeformReport,
  type NoseParams,
} from '../../src/three/deform.ts';
import { meshIdentity } from '../../src/three/fingerprint.ts';
import { readNpz } from '../../src/three/npz.ts';

type Case = { name: string; params: NoseParams; mm_to_world: number | null; expected: number[]; report: DeformReport };
type ErrCase = { name: string; params: NoseParams; mm_to_world: number | null; code: string; no_pairs?: boolean };
type Mesh = {
  name: string;
  vertices: number[];
  faces: number[];
  vertex_order_hash: string;
  topology_id: string;
  nose_regions_npz_b64: string;
  pivot: number[];
  centerline_x: number;
  width_pairs: number[] | null;
  cases: Case[];
  errors: ErrCase[];
};
const fx = JSON.parse(readFileSync(new URL('./fixture.json', import.meta.url), 'utf8'));
const currentHash = createHash('sha256').update(readFileSync(new URL('../../../../geometry/deform.py', import.meta.url))).digest('hex');
if (fx.python_reference_sha256 !== currentHash) throw new Error('B fixture Python reference source hash differs');
if (fx.reference.startsWith('worktree@') && fx.reference !== 'worktree@' + execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim()) throw new Error('B fixture reference commit differs');

let failed = 0;
const check = (ok: boolean, label: string, detail = '') => {
  if (!ok) failed++;
  if (!ok || process.env.PARITY_VERBOSE) console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? '  ' + detail : ''}`);
  return ok;
};
let passed = 0;
const tally = (ok: boolean, label: string, detail = '') => (check(ok, label, detail) && passed++, ok);

console.log(`Python reference: ${fx.reference} (numpy ${fx.numpy})`);

/** Per-triangle checks against the baseline: same orientation, edge ratios and shape floor. */
function qualityProblem(base: Float32Array, out: Float32Array, faces: number[]): string | null {
  const v = (a: Float32Array, i: number) => [a[i * 3], a[i * 3 + 1], a[i * 3 + 2]];
  const sub = (p: number[], q: number[]) => [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
  const cross = (p: number[], q: number[]) => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
  const dot = (p: number[], q: number[]) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
  for (let f = 0; f < faces.length; f += 3) {
    const [a, b, c] = [faces[f], faces[f + 1], faces[f + 2]];
    const P = [v(base, a), v(base, b), v(base, c)];
    const Q = [v(out, a), v(out, b), v(out, c)];
    const nP = cross(sub(P[1], P[0]), sub(P[2], P[0]));
    const nQ = cross(sub(Q[1], Q[0]), sub(Q[2], Q[0]));
    const areaP = Math.sqrt(dot(nP, nP));
    // Orientation and area kept: projection onto the old normal stays positive.
    if (dot(nQ, nP) / (areaP * areaP) < SAFETY.shape * 0.999) return `face ${f / 3}: projected area collapsed`;
    for (let e = 0; e < 3; e++) {
      const p = sub(P[(e + 1) % 3], P[e]);
      const q = sub(Q[(e + 1) % 3], Q[e]);
      const r = Math.sqrt(dot(q, q) / dot(p, p));
      if (r < SAFETY.minEdge * 0.999 || r > SAFETY.maxEdge * 1.001) return `face ${f / 3}: edge ratio ${r.toFixed(3)}`;
    }
  }
  return null;
}

let sawPair = false;
let sawTriangle = false;

for (const mesh of fx.meshes as Mesh[]) {
  const base = Float32Array.from(mesh.vertices);
  const faces = mesh.faces;
  const [vh, th] = await meshIdentity(base, faces);
  tally(vh === mesh.vertex_order_hash, `${mesh.name}: vertex_order_hash matches Python`);
  tally(th === mesh.topology_id, `${mesh.name}: topology_id matches Python`);

  const npz = await readNpz(Uint8Array.from(Buffer.from(mesh.nose_regions_npz_b64, 'base64')).buffer);
  const input = { weights: npz, pivot: mesh.pivot, centerlineX: mesh.centerline_x, widthPairs: mesh.width_pairs };
  const masks = bindRegionMasks(base, input, faces);
  tally(masks.widthSymmetryVerified === (mesh.width_pairs !== null), `${mesh.name}: width pair verification`);

  for (const c of mesh.cases) {
    const label = `${mesh.name}/${c.name}`;
    const { positions: out, report } = applyNoseModificationsWithReport(base, masks, c.params, c.mm_to_world);
    let worst = 0;
    for (let i = 0; i < out.length; i++) worst = Math.max(worst, Math.abs(out[i] - c.expected[i]));
    // Both sides round float64 math to float32; allow one float32 step at these magnitudes.
    tally(worst <= 1e-6, `${label} positions`, `max |Δ| = ${worst.toExponential(2)}`);
    const r = c.report;
    const sameReport =
      report.attenuated === r.attenuated &&
      Math.abs(report.pair_min_fraction - r.pair_min_fraction) <= 1e-6 &&
      Math.abs(report.triangle_fraction - r.triangle_fraction) <= 1e-6 &&
      (['tip_width_mm', 'alar_width_mm', 'bridge_width_mm'] as const).every(
        (k) => Math.abs(report.requested_width_mm[k] - r.requested_width_mm[k]) <= 1e-9,
      );
    tally(sameReport, `${label} report`, JSON.stringify(report));
    const problem = qualityProblem(base, out, faces);
    tally(problem === null, `${label} triangle quality`, problem ?? '');
    if (r.pair_min_fraction < 1 - 1e-10) sawPair = true;
    if (r.triangle_fraction < 1) sawTriangle = true;

    if (Object.values(c.params).every((x) => x === 0)) {
      tally(out.every((x, i) => x === base[i]) && !report.attenuated, `${label} zero reproduces baseline exactly`);
    }
  }

  for (const e of mesh.errors) {
    const m = e.no_pairs ? bindRegionMasks(base, { ...input, widthPairs: null }, faces) : masks;
    let code = 'no error';
    try {
      applyNoseModificationsWithReport(base, m, e.params, e.mm_to_world);
    } catch (err) {
      code = err instanceof DeformError ? err.code : String(err);
    }
    tally(code === e.code, `${mesh.name}/error ${e.name}`, `got ${code}, want ${e.code}`);
  }

  if (mesh.name === 'grid') {
    // Binder rejects tampered masks the same way Python does.
    const bad = { ...npz, tip: Float64Array.from(npz.tip) };
    bad.tip[npz.bridge.findIndex((w) => w > 0)] = 0.5;
    let rejected = false;
    try {
      bindRegionMasks(base, { ...input, weights: bad }, faces);
    } catch {
      rejected = true;
    }
    tally(rejected, 'grid: overlapping tip/bridge masks rejected');
  }
}

// The fixture must exercise both attenuation paths, or the checks above prove nothing about them.
tally(sawPair, 'fixture exercises centerline (pair) attenuation');
tally(sawTriangle, 'fixture exercises triangle-safety attenuation');

console.log(failed ? `\n${failed} check(s) failed, ${passed} passed` : `\nAll ${passed} parity checks passed`);
process.exit(failed ? 1 : 0);
