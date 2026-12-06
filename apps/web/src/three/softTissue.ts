// Soft-tissue follow-through for nose edits (visual approximation, not a biomechanical model).
//
// deform.ts moves only the nose masks; real skin is continuous, so the neighbouring units
// (upper lip under the columella, alar base / nasolabial area, nasion) are dragged a little too.
// Model: an elastic membrane pinned to the nose core (mask weight w >= 0.5, displacement d there)
// and relaxed elsewhere: (kappa I + L) s = 0 off the core, L = graph Laplacian with 1/|edge|^2
// weights, kappa = 1/decay^2, so the drag fades over ~decay mm from the core edge. The nose edit
// stays exact on the core; around it the skin moves part of the way towards the membrane:
//   out = d + (1 - w) * coupling * (s - d)     (only where w < 0.5)
// Duplicated UV-seam vertices are welded so the field is continuous across seams; disconnected
// parts (eyes) never receive anything.

export interface SoftTissue {
  /** Vertices that can move (welded groups within reach of the nose). */
  readonly bandSize: number;
  /** Baseline + nose-only edit -> baseline + nose edit + skin drag. Inputs are not mutated. */
  apply(baseline: Float32Array, edited: Float32Array): Float32Array;
}

export const SOFT_TISSUE = {
  /** Distance (mm) over which neighbouring skin follows the nose. */
  decayMm: 8,
  /** Fraction of the spread displacement the surrounding skin takes on. */
  coupling: 0.7,
  /** SOR sweeps (warm-started from the previous call). */
  sweeps: 100,
} as const;
const OMEGA = 1.7;

/** `noseWeight`: per-vertex sum of the five masks (clipped to 1). `mmToWorld`: world units per mm. */
export function buildSoftTissue(
  positions: ArrayLike<number>,
  index: ArrayLike<number>,
  noseWeight: ArrayLike<number>,
  mmToWorld: number,
  opts: Partial<typeof SOFT_TISSUE> = {},
): SoftTissue {
  const { decayMm, coupling, sweeps } = { ...SOFT_TISSUE, ...opts };
  const n = positions.length / 3;

  // 1. Weld seam duplicates (identical positions) into groups.
  const groupOf = new Int32Array(n);
  const keyToGroup = new Map<string, number>();
  const rep: number[] = [];
  for (let i = 0; i < n; i++) {
    const key = `${positions[i * 3]},${positions[i * 3 + 1]},${positions[i * 3 + 2]}`;
    let g = keyToGroup.get(key);
    if (g === undefined) {
      g = rep.length;
      keyToGroup.set(key, g);
      rep.push(i);
    }
    groupOf[i] = g;
  }
  const m = rep.length;
  const gw = new Float64Array(m);
  for (let i = 0; i < n; i++) gw[groupOf[i]] = Math.max(gw[groupOf[i]], Math.min(1, noseWeight[i]));

  // 2. Group adjacency with 1/|edge|^2 weights.
  const nbr: Map<number, number>[] = Array.from({ length: m }, () => new Map());
  const len = (a: number, b: number) => {
    const dx = positions[a * 3] - positions[b * 3], dy = positions[a * 3 + 1] - positions[b * 3 + 1], dz = positions[a * 3 + 2] - positions[b * 3 + 2];
    return Math.sqrt(dx * dx + dy * dy + dz * dz);
  };
  for (let f = 0; f < index.length; f += 3) {
    for (let k = 0; k < 3; k++) {
      const a = index[f + k], b = index[f + ((k + 1) % 3)];
      const ga = groupOf[a], gb = groupOf[b];
      if (ga === gb) continue;
      const l = len(a, b);
      if (!(l > 0)) continue;
      nbr[ga].set(gb, l);
      nbr[gb].set(ga, l);
    }
  }

  // 3. Band = groups within 4 decay lengths (surface distance) of the nose support.
  const reach = 4 * decayMm * mmToWorld;
  const dist = new Float64Array(m).fill(Infinity);
  const queue: number[] = [];
  for (let g = 0; g < m; g++) if (gw[g] > 0) { dist[g] = 0; queue.push(g); }
  // Bellman-Ford style relaxation over a FIFO queue: small band, simple and exact enough here.
  for (let q = 0; q < queue.length; q++) {
    const g = queue[q];
    for (const [h, l] of nbr[g]) {
      const d = dist[g] + l;
      if (d < dist[h] && d <= reach) { dist[h] = d; queue.push(h); }
    }
  }
  const band: number[] = [];
  for (let g = 0; g < m; g++) if (dist[g] <= reach) band.push(g);
  const core = Uint8Array.from(band, (g) => (gw[g] >= 0.5 ? 1 : 0)); // pinned to the edit
  const inBand = new Uint8Array(m);
  for (const g of band) inBand[g] = 1;

  // CSR neighbours restricted to the band (outside the band the drag is zero).
  const start = new Int32Array(band.length + 1);
  const cols: number[] = [], wts: number[] = [];
  const local = new Int32Array(m).fill(-1);
  band.forEach((g, i) => { local[g] = i; });
  band.forEach((g, i) => {
    for (const [h, l] of nbr[g]) {
      const w = 1 / (l * l);
      cols.push(inBand[h] ? local[h] : -1);
      wts.push(w);
    }
    start[i + 1] = cols.length;
  });
  const kappa = 1 / (decayMm * mmToWorld) ** 2;
  const s = new Float64Array(band.length * 3); // warm start between slider moves
  const d = new Float64Array(band.length * 3);

  return {
    bandSize: band.length,
    apply(baseline, edited) {
      const out = Float32Array.from(edited);
      if (!band.length) return out;
      let any = false;
      for (let i = 0; i < band.length; i++) {
        const v = rep[band[i]];
        for (let c = 0; c < 3; c++) any = (d[i * 3 + c] = edited[v * 3 + c] - baseline[v * 3 + c]) !== 0 || any;
      }
      if (!any) { s.fill(0); return out; }
      for (let i = 0; i < band.length; i++) if (core[i]) for (let c = 0; c < 3; c++) s[i * 3 + c] = d[i * 3 + c];
      for (let it = 0; it < sweeps; it++) {
        for (let i = 0; i < band.length; i++) {
          if (core[i]) continue;
          let sx = 0, sy = 0, sz = 0, den = kappa;
          for (let e = start[i]; e < start[i + 1]; e++) {
            const j = cols[e], w = wts[e];
            den += w;
            if (j < 0) continue; // outside the band: zero drag
            sx += w * s[j * 3]; sy += w * s[j * 3 + 1]; sz += w * s[j * 3 + 2];
          }
          // Over-relaxed Gauss-Seidel (SOR): same fixed point, several times fewer sweeps.
          s[i * 3] += OMEGA * (sx / den - s[i * 3]);
          s[i * 3 + 1] += OMEGA * (sy / den - s[i * 3 + 1]);
          s[i * 3 + 2] += OMEGA * (sz / den - s[i * 3 + 2]);
        }
      }
      // Scatter back to every welded copy so seams stay closed.
      const add = new Float64Array(m * 3);
      for (let i = 0; i < band.length; i++) {
        if (core[i]) continue;
        const k = coupling * (1 - gw[band[i]]);
        for (let c = 0; c < 3; c++) add[band[i] * 3 + c] = k * (s[i * 3 + c] - d[i * 3 + c]);
      }
      for (let v = 0; v < n; v++) {
        const g = groupOf[v];
        if (!inBand[g]) continue;
        for (let c = 0; c < 3; c++) out[v * 3 + c] = edited[v * 3 + c] + add[g * 3 + c];
      }
      return out;
    },
  };
}
