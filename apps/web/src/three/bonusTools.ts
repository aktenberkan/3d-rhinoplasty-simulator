// The six bonus tools as real (preview) deformations on top of the contract result.
// They are not in the shared contract (changes.schema.json), so Python export does not know them;
// here they reuse the contract's own nose masks, split along the nose by height:
//   radix (upper dorsum)  supratip (lower dorsum)  length / columella (tip region)  flare (alar)
// Units: mm × mmToWorld; axes RH_Y_UP_Z_FORWARD. Every value is computed from the baseline.

import type { BonusKey, ToolParams } from '../studio/tools';

export interface BonusMasks {
  dorsal: Float32Array;
  tip: Float32Array;
  alar: Float32Array;
  bridge: Float32Array;
}

export interface BonusField {
  /** Per-vertex displacement for 1 unit of each tool (world units per mm / per %). */
  unit: Record<BonusKey, Float32Array>;
}

const smooth = (t: number) => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));

function heightRange(pos: ArrayLike<number>, w: Float32Array): [number, number] {
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < w.length; i++) if (w[i] > 0.05) { const y = pos[i * 3 + 1]; if (y < lo) lo = y; if (y > hi) hi = y; }
  return [lo, hi];
}

/** Built once per model. ``mmToWorld`` null -> mm tools have no effect (deviation % still works). */
export function buildBonusField(pos: ArrayLike<number>, m: BonusMasks, mmToWorld: number | null): BonusField {
  const n = m.tip.length;
  const s = mmToWorld ?? 0;
  const unit = Object.fromEntries(
    ['radix_height_mm', 'nose_length_mm', 'columella_show_mm', 'nostril_flare_mm', 'deviation_fix_pct', 'supratip_break_mm'].map((k) => [k, new Float32Array(n * 3)]),
  ) as Record<BonusKey, Float32Array>;
  const nose = new Float32Array(n);
  for (let i = 0; i < n; i++) nose[i] = Math.min(1, m.dorsal[i] + m.tip[i] + m.alar[i] + m.bridge[i]);

  // Face midline = mean x of the whole (symmetric-topology) head, so a deviated nose shows up as
  // an offset; the tip apex = most forward strong tip vertex.
  let cx = 0, apexZ = -Infinity, apexY = 0;
  for (let i = 0; i < n; i++) {
    cx += pos[i * 3];
    if (m.tip[i] > 0.5 && pos[i * 3 + 2] > apexZ) { apexZ = pos[i * 3 + 2]; apexY = pos[i * 3 + 1]; }
  }
  cx /= Math.max(1, n);
  const [dLo, dHi] = heightRange(pos, m.dorsal);
  const [tLo] = heightRange(pos, m.tip);
  const dSpan = Math.max(1e-6, dHi - dLo), tSpan = Math.max(1e-6, apexY - tLo);

  for (let i = 0; i < n; i++) {
    const x = pos[i * 3], y = pos[i * 3 + 1];
    const up = smooth((y - dLo) / dSpan);                  // 0 at the dorsum's lower end, 1 at the radix
    // radix: upper dorsum moves forward/back
    unit.radix_height_mm[i * 3 + 2] = s * Math.max(m.dorsal[i], m.bridge[i] * 0.5) * smooth((up - 0.45) / 0.55);
    // supratip: lower dorsum just above the tip deepens (positive = more defined break)
    unit.supratip_break_mm[i * 3 + 2] = -s * m.dorsal[i] * smooth((0.4 - up) / 0.4);
    // length: tip region moves down along the face and slightly forward
    unit.nose_length_mm[i * 3 + 1] = -s * m.tip[i] * 0.9;
    unit.nose_length_mm[i * 3 + 2] = s * m.tip[i] * 0.35;
    // columella: the part of the tip region below the apex moves down (positive = more show)
    unit.columella_show_mm[i * 3 + 1] = -s * m.tip[i] * smooth((apexY - y) / tSpan);
    // nostril flare: alar rims move outwards (half per side)
    unit.nostril_flare_mm[i * 3] = 0.5 * s * m.alar[i] * Math.sign(x - cx);
  }

  // Deviation: per height band, the nose's weighted mean x off the centre line; 100 % removes it.
  const bands = 24;
  let yLo = Infinity, yHi = -Infinity;
  for (let i = 0; i < n; i++) if (nose[i] > 0.05) { const y = pos[i * 3 + 1]; yLo = Math.min(yLo, y); yHi = Math.max(yHi, y); }
  const sum = new Float64Array(bands), wsum = new Float64Array(bands);
  const band = (y: number) => Math.min(bands - 1, Math.max(0, Math.floor(((y - yLo) / Math.max(1e-6, yHi - yLo)) * bands)));
  for (let i = 0; i < n; i++) if (nose[i] > 0.05) { const b = band(pos[i * 3 + 1]); sum[b] += nose[i] * (pos[i * 3] - cx); wsum[b] += nose[i]; }
  const off = Array.from(sum, (v, b) => (wsum[b] > 0 ? v / wsum[b] : 0));
  const sm = off.map((_, b) => (off[Math.max(0, b - 1)] + 2 * off[b] + off[Math.min(bands - 1, b + 1)]) / 4);
  for (let i = 0; i < n; i++) if (nose[i] > 0) unit.deviation_fix_pct[i * 3] = (-nose[i] * sm[band(pos[i * 3 + 1])]) / 100;
  return { unit };
}

export function hasBonus(params: Pick<ToolParams, BonusKey>): boolean {
  return Object.values(params).some((v) => v !== 0);
}

/** positions + Σ value·unit (in place on a copy). */
export function applyBonus(positions: Float32Array, field: BonusField, params: Pick<ToolParams, BonusKey>, factor = 1): Float32Array {
  const out = positions.slice();
  for (const [k, v] of Object.entries(params) as [BonusKey, number][]) {
    if (!v) continue;
    const u = field.unit[k], a = v * factor;
    for (let i = 0; i < out.length; i++) out[i] += a * u[i];
  }
  return out;
}

/** Same triangle guard idea as deform.ts (edge 0.25–4× baseline, no flipped faces). */
export function trianglesSafe(base: ArrayLike<number>, pos: ArrayLike<number>, index: ArrayLike<number>): boolean {
  const e = (p: ArrayLike<number>, a: number, b: number) => {
    const dx = p[b * 3] - p[a * 3], dy = p[b * 3 + 1] - p[a * 3 + 1], dz = p[b * 3 + 2] - p[a * 3 + 2];
    return [dx, dy, dz];
  };
  for (let t = 0; t < index.length; t += 3) {
    const a = index[t], b = index[t + 1], c = index[t + 2];
    let moved = false;
    for (const v of [a, b, c]) if (pos[v * 3] !== base[v * 3] || pos[v * 3 + 1] !== base[v * 3 + 1] || pos[v * 3 + 2] !== base[v * 3 + 2]) moved = true;
    if (!moved) continue;
    for (const [p, q] of [[a, b], [b, c], [c, a]]) {
      const r = e(base, p, q), d = e(pos, p, q);
      const rr = r[0] ** 2 + r[1] ** 2 + r[2] ** 2, dd = d[0] ** 2 + d[1] ** 2 + d[2] ** 2;
      if (!(dd >= 0.0625 * rr && dd <= 16 * rr)) return false;
    }
    const r1 = e(base, a, b), r2 = e(base, a, c), d1 = e(pos, a, b), d2 = e(pos, a, c);
    const cr = (u: number[], v: number[]) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const n0 = cr(r1, r2), n1 = cr(d1, d2);
    if (n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2] <= 0.2 * (n0[0] ** 2 + n0[1] ** 2 + n0[2] ** 2)) return false;
  }
  return true;
}
