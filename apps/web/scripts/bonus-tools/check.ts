// Checks for src/three/bonusTools.ts on a synthetic "nose" (no model files needed).
// Run: npm run check:bonus-tools
import assert from 'node:assert/strict';
import { applyBonus, buildBonusField, trianglesSafe } from '../../src/three/bonusTools.ts';

// Grid x in [-10,10], y in [-10,20] (1 mm); nose bump in z, shifted 1 mm to +x (a deviation).
const pos: number[] = [], idx: number[] = [], NX = 21, NY = 31;
for (let r = 0; r < NY; r++) for (let c = 0; c < NX; c++) {
  const x = c - 10, y = r - 10; pos.push(x, y, Math.max(0, 8 - Math.abs(x - 1)) * (y < 12 ? 1 : 0.3));
}
for (let r = 0; r < NY - 1; r++) for (let c = 0; c < NX - 1; c++) { const a = r * NX + c; idx.push(a, a + 1, a + NX + 1, a, a + NX + 1, a + NX); }
const n = pos.length / 3, base = Float32Array.from(pos);
const m = { dorsal: new Float32Array(n), tip: new Float32Array(n), alar: new Float32Array(n), bridge: new Float32Array(n) };
for (let i = 0; i < n; i++) {
  const x = base[i * 3] - 1, y = base[i * 3 + 1], near = Math.max(0, 1 - Math.abs(x) / 5);
  if (y >= 2 && y <= 18) m.dorsal[i] = near;
  m.tip[i] = near * Math.max(0, Math.min(1, (y + 8) / 4, (7 - y) / 4)); // smooth, full in [-4, 3]
  if (y >= -4 && y <= 0 && Math.abs(x) >= 2 && Math.abs(x) <= 6) m.alar[i] = 1;
}
const f = buildBonusField(base, m, 1);
const zero = { radix_height_mm: 0, nose_length_mm: 0, columella_show_mm: 0, nostril_flare_mm: 0, deviation_fix_pct: 0, supratip_break_mm: 0 };
const at = (p: Float32Array, x: number, y: number, k: number) => p[((y + 10) * NX + (x + 10)) * 3 + k];
assert.ok(applyBonus(base, f, zero).every((v, i) => v === base[i]), 'all zero -> unchanged');
const radix = applyBonus(base, f, { ...zero, radix_height_mm: 2 });
assert.ok(at(radix, 1, 17, 2) - at(base, 1, 17, 2) > 1.5, 'radix moves the upper dorsum forward');
assert.ok(Math.abs(at(radix, 1, 3, 2) - at(base, 1, 3, 2)) < 0.1, 'radix leaves the lower dorsum');
const sup = applyBonus(base, f, { ...zero, supratip_break_mm: 1.5 });
assert.ok(at(sup, 1, 3, 2) < at(base, 1, 3, 2) - 0.8, 'supratip deepens the lower dorsum');
const len = applyBonus(base, f, { ...zero, nose_length_mm: 3 });
assert.ok(at(len, 1, 0, 1) < at(base, 1, 0, 1) - 2, 'length moves the tip down');
const flare = applyBonus(base, f, { ...zero, nostril_flare_mm: 2 });
assert.ok(at(flare, 5, -2, 0) > at(base, 5, -2, 0) + 0.5 && at(flare, -3, -2, 0) < at(base, -3, -2, 0) - 0.5, 'flare moves both alae outwards');
const dev = applyBonus(base, f, { ...zero, deviation_fix_pct: 100 });
assert.ok(at(dev, 1, 5, 0) < at(base, 1, 5, 0) - 0.1, 'deviation pulls the off-centre nose back');
assert.ok(trianglesSafe(base, len, idx), 'moderate edit passes the triangle guard');
assert.ok(!trianglesSafe(base, applyBonus(base, f, { ...zero, nose_length_mm: 400 }), idx), 'absurd edit is rejected');
console.log('bonus-tool checks passed');
