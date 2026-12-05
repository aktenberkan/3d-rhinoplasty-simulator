// Compares the TypeScript port (src/three/deform.ts, npz.ts, fingerprint.ts) with the Python
// reference output in fixture.json. Run: npm run parity (generates the fixture first).
import { readFileSync } from 'node:fs';
import { applyNoseModifications, bindRegionMasks, DeformError, type NoseParams } from '../../src/three/deform.ts';
import { meshIdentity } from '../../src/three/fingerprint.ts';
import { readNpz } from '../../src/three/npz.ts';

type Case = { name: string; params: NoseParams; expected: number[]; mm_to_world?: number | null };
type ErrCase = { name: string; params: NoseParams; mm_to_world: number | null; code: string; no_pairs?: boolean };
const fx = JSON.parse(readFileSync(new URL('./fixture.json', import.meta.url), 'utf8'));

let failed = 0;
const report = (ok: boolean, label: string, detail = '') => {
  if (!ok) failed++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? '  ' + detail : ''}`);
};

const base = Float32Array.from(fx.vertices);
const [vh, th] = await meshIdentity(base, fx.faces);
report(vh === fx.vertex_order_hash, 'vertex_order_hash matches Python');
report(th === fx.topology_id, 'topology_id matches Python');

const npz = await readNpz(Uint8Array.from(Buffer.from(fx.nose_regions_npz_b64, 'base64')).buffer);
report(Object.keys(npz).sort().join() === 'alar_left,alar_right,bridge,dorsal_hump,tip', 'npz holds the five masks');

const input = { weights: npz, pivot: fx.pivot, centerlineX: fx.centerline_x, widthPairs: fx.width_pairs };
const masks = bindRegionMasks(base, input);
report(masks.widthSymmetryVerified, 'width pairs verified');

for (const c of fx.cases as Case[]) {
  const scale = 'mm_to_world' in c ? (c.mm_to_world ?? null) : fx.mm_to_world;
  const out = applyNoseModifications(base, masks, c.params, scale);
  let worst = 0;
  for (let i = 0; i < out.length; i++) worst = Math.max(worst, Math.abs(out[i] - c.expected[i]));
  // Both sides round float64 math to float32; allow one float32 step at these magnitudes.
  report(worst <= 1e-6, `case ${c.name}`, `max |Δ| = ${worst.toExponential(2)}`);
}
report(applyNoseModifications(base, masks, fx.cases[0].params, fx.mm_to_world).every((v, i) => v === base[i]), 'zero reproduces baseline exactly');

for (const e of fx.errors as ErrCase[]) {
  const m = e.no_pairs ? bindRegionMasks(base, { ...input, widthPairs: null }) : masks;
  let code = 'no error';
  try {
    applyNoseModifications(base, m, e.params, e.mm_to_world);
  } catch (err) {
    code = err instanceof DeformError ? err.code : String(err);
  }
  report(code === e.code, `error ${e.name}`, `got ${code}`);
}

// Binder rejects tampered masks the same way Python does.
const bad = { ...npz, tip: Float64Array.from(npz.tip) };
const someBridge = npz.bridge.findIndex((w) => w > 0);
bad.tip[someBridge] = 0.5;
let rejected = false;
try {
  bindRegionMasks(base, { ...input, weights: bad });
} catch {
  rejected = true;
}
report(rejected, 'overlapping tip/bridge masks rejected');

console.log(failed ? `\n${failed} check(s) failed` : '\nAll parity checks passed');
process.exit(failed ? 1 : 0);
