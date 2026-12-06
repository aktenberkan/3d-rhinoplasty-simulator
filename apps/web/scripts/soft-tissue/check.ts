// Checks for src/three/softTissue.ts on a synthetic surface (no model files needed).
// Run: npm run check:soft-tissue
import assert from 'node:assert/strict';
import { buildSoftTissue } from '../../src/three/softTissue.ts';

// 61x61 grid, 1 mm spacing, in the z=0 plane; seam: column 30 duplicated (split into two halves).
const N = 61, pos: number[] = [], idx: number[] = [];
const id = (r: number, c: number, right: boolean) => (right && c === 30 ? N * N + r : r * N + c);
for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) pos.push(c - 30, r - 30, 0);
for (let r = 0; r < N; r++) pos.push(0, r - 30, 0); // seam copies of column 30
for (let r = 0; r < N - 1; r++) for (let c = 0; c < N - 1; c++) {
  const right = c >= 30;
  const a = id(r, c, right), b = id(r, c + 1, right), d = id(r + 1, c, right), e = id(r + 1, c + 1, right);
  idx.push(a, b, e, a, e, d);
}
// A disconnected triangle far away ("eye").
const eye = pos.length / 3; pos.push(100, 0, 0, 101, 0, 0, 100, 1, 0); idx.push(eye, eye + 1, eye + 2);
const n = pos.length / 3;
const base = Float32Array.from(pos);
// "Nose": radius 6 mm, full weight inside 3 mm, falling to 0 at 6 mm.
const w = new Float32Array(n);
for (let i = 0; i < n; i++) {
  const r = Math.hypot(base[i * 3], base[i * 3 + 1]);
  w[i] = i >= eye ? 0 : Math.max(0, Math.min(1, (6 - r) / 3));
}
const edited = base.slice();
for (let i = 0; i < n; i++) edited[i * 3 + 2] += -2 * w[i]; // 2 mm reduction along z

const t = buildSoftTissue(base, idx, w, 1);
const out = t.apply(base, edited);
const dz = (x: number, y: number) => out[(y + 30) * N + (x + 30)] !== undefined ? out[((y + 30) * N + (x + 30)) * 3 + 2] : NaN;

assert.equal(t.apply(base, base).every((v, i) => v === base[i]), true, 'no edit -> unchanged');
assert.ok(Math.abs(dz(0, 0) + 2) < 1e-6, 'full-weight nose keeps the exact edit');
assert.ok(dz(8, 0) < -0.05, `skin 2 mm outside the nose follows (${dz(8, 0)})`);
assert.ok(dz(8, 0) < dz(12, 0) && dz(12, 0) <= dz(20, 0), 'drag fades with distance');
assert.ok(Math.abs(dz(29, 0)) < 0.05, `far skin barely moves (${dz(28, 0)})`);
assert.ok(dz(8, 0) > -2, 'neighbour never moves more than the nose');
for (let r = 0; r < N; r++) assert.equal(out[(r * N + 30) * 3 + 2], out[(N * N + r) * 3 + 2], 'seam copies move together');
for (let i = eye; i < n; i++) for (let c = 0; c < 3; c++) assert.equal(out[i * 3 + c], base[i * 3 + c], 'disconnected parts untouched');
// Symmetric edit -> symmetric drag (within 3 %: the grid's diagonals are not mirror-symmetric).
assert.ok(Math.abs(dz(9, 0) - dz(-9, 0)) < 0.03 * Math.abs(dz(9, 0)), 'symmetric');
// 80 warm sweeps vs a fully converged solve (from cold, 3000 sweeps).
const ref = buildSoftTissue(base, idx, w, 1, { sweeps: 3000 }).apply(base, edited);
const err = Math.max(...Array.from(out, (v, i) => Math.abs(v - ref[i])));
assert.ok(err < 0.02, `converged to within 0.02 mm (${err.toFixed(4)})`);
// Warm start: alternating calls give the same answer.
t.apply(base, base);
const again = t.apply(base, edited);
assert.ok(again.every((v, i) => Math.abs(v - out[i]) < 1e-4), 'repeatable after reset');
console.log('soft-tissue checks passed; band', t.bandSize, 'groups; drag at +2/+6/+14 mm from the nose rim:',
  [8, 12, 20].map((x) => dz(x, 0).toFixed(3)).join(' / '), 'mm');
