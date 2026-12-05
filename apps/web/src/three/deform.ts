// TypeScript port of geometry/deform.py (apply_nose_modifications) and the integrity checks of
// geometry/nose_regions.py (RegionMasks), as docs/frontend-backend-handoff.md asks of Person 2.
// The Python files are the reference: when they change, this file must change with them, and
// `npm run parity` must pass again (it compares this port against Python output).
//
// No runtime imports on purpose: the parity check runs this file directly with Node.

export const LIMITS = {
  dorsal_hump_mm: [-4, 2],
  tip_projection_mm: [-4, 4],
  tip_rotation_deg: [-15, 15],
  tip_width_mm: [-3, 1],
  alar_width_mm: [-4, 2],
  bridge_width_mm: [-2, 2],
} as const;

export type NoseParams = Record<keyof typeof LIMITS, number>;

export const MASK_NAMES = ['dorsal_hump', 'tip', 'alar_left', 'alar_right', 'bridge'] as const;
export type MaskName = (typeof MASK_NAMES)[number];

export type DeformErrorCode = 'scale_unavailable' | 'symmetry_unavailable' | 'invalid';

export class DeformError extends Error {
  readonly code: DeformErrorCode;
  constructor(code: DeformErrorCode, message: string) {
    super(message);
    this.code = code;
  }
}

/** Bound masks: the arrays are copies the caller can no longer change. */
export interface RegionMasks {
  readonly count: number;
  readonly weights: Readonly<Record<MaskName, Float64Array>>;
  readonly pivot: readonly [number, number, number];
  readonly centerlineX: number;
  readonly widthSymmetryVerified: boolean;
}

export interface RegionInput {
  weights: Record<string, ArrayLike<number>>;
  pivot: ArrayLike<number>;
  centerlineX: number;
  /** [+X index, −X index] pairs; null/undefined = width tools stay unavailable. */
  widthPairs?: ReadonlyArray<readonly [number, number]> | null;
}

const invalid = (msg: string) => new DeformError('invalid', msg);

/**
 * Mirrors RegionMasks.__init__ checks (fingerprints are compared separately, see fingerprint.ts).
 * `vertices` is the flat xyz baseline buffer in GLB order.
 */
export function bindRegionMasks(vertices: ArrayLike<number>, input: RegionInput): RegionMasks {
  if (vertices.length % 3 !== 0 || vertices.length < 9) throw invalid('vertices must be a flat (N,3) buffer');
  const n = vertices.length / 3;
  const names = Object.keys(input.weights);
  if (names.length !== MASK_NAMES.length || !MASK_NAMES.every((k) => names.includes(k))) {
    throw invalid('five named region masks required');
  }
  const pivot = Array.from(input.pivot);
  if (pivot.length !== 3 || !pivot.every(Number.isFinite)) throw invalid('finite subnasale pivot required');
  const cx = Number(input.centerlineX);
  if (!Number.isFinite(cx)) throw invalid('finite centerline required');

  const w = {} as Record<MaskName, Float64Array>;
  for (const name of MASK_NAMES) {
    const src = input.weights[name];
    if (src.length !== n) throw invalid('mask must be finite (N,) weights in [0,1]');
    const a = Float64Array.from(src);
    for (let i = 0; i < n; i++) {
      if (!Number.isFinite(a[i]) || a[i] < 0 || a[i] > 1) throw invalid('mask must be finite (N,) weights in [0,1]');
    }
    w[name] = a;
  }

  const x = new Float64Array(n);
  for (let i = 0; i < n; i++) x[i] = vertices[i * 3] - cx;
  for (let i = 0; i < n; i++) {
    if ((x[i] <= 0 && w.alar_left[i]) || (x[i] >= 0 && w.alar_right[i])) {
      throw invalid('alar side masks violate declared centerline');
    }
    if (w.bridge[i] * w.tip[i]) throw invalid('bridge and tip masks must have disjoint support');
    if (w.tip[i] * (w.alar_left[i] + w.alar_right[i])) throw invalid('tip mask must keep alar anchors fixed');
    const dx = vertices[i * 3] - pivot[0];
    const dy = vertices[i * 3 + 1] - pivot[1];
    const dz = vertices[i * 3 + 2] - pivot[2];
    if (Math.sqrt(dx * dx + dy * dy + dz * dz) <= 1e-10 && w.tip[i]) {
      throw invalid('tip mask must keep subnasale pivot fixed');
    }
  }

  let verified = false;
  const pairs = input.widthPairs;
  if (pairs != null) {
    const seen = new Set<number>();
    for (const pair of pairs) {
      if (pair.length !== 2 || !pair.every(Number.isInteger)) throw invalid('width_pairs must be an integer (K,2) array');
      for (const idx of pair) {
        if (idx < 0 || idx >= n) throw invalid('width pair index out of range');
        if (seen.has(idx)) throw invalid('width pairs must be one-to-one');
        seen.add(idx);
      }
      if (x[pair[0]] <= 0 || x[pair[1]] >= 0) throw invalid('width pairs must be declared +X/-X correspondences');
    }
    const alar = (i: number) => w.alar_left[i] + w.alar_right[i];
    const influences: Array<(i: number) => number> = [(i) => w.tip[i], (i) => w.bridge[i], alar];
    for (const inf of influences) {
      for (let i = 0; i < n; i++) {
        if (inf(i) > 0 && x[i] !== 0 && !seen.has(i)) throw invalid('width pairs do not cover active lateral vertices');
      }
      for (const [l, r] of pairs) {
        if (Math.abs(inf(l) - inf(r)) > 1e-12) throw invalid('paired width weights must agree');
      }
    }
    verified = true;
  }

  return {
    count: n,
    weights: w,
    pivot: [pivot[0], pivot[1], pivot[2]],
    centerlineX: cx,
    widthSymmetryVerified: verified,
  };
}

/** Python `math.isfinite`/range checks on the six parameters and the scale. */
function checkInputs(params: NoseParams, mmToWorld: number | null) {
  const keys = Object.keys(params);
  const known = Object.keys(LIMITS) as Array<keyof typeof LIMITS>;
  if (keys.length !== known.length || !known.every((k) => keys.includes(k))) throw invalid('all six known parameters required');
  for (const k of known) {
    const v = params[k];
    if (typeof v !== 'number' || !Number.isFinite(v)) throw invalid('parameters must be finite numbers');
    const [lo, hi] = LIMITS[k];
    if (!(lo <= v && v <= hi)) throw invalid('parameter outside permitted range: ' + k);
  }
  if (mmToWorld !== null && !(Number.isFinite(mmToWorld) && mmToWorld > 0)) {
    throw invalid('scale must be null or finite positive number');
  }
  const anyMm = known.some((k) => k.endsWith('_mm') && params[k] !== 0);
  if (anyMm && mmToWorld === null) {
    throw new DeformError('scale_unavailable', 'scale_unavailable: calibrate before millimetre deformation');
  }
}

/**
 * Port of apply_nose_modifications. Always recomputed from the immutable baseline with all six
 * values; returns a fresh buffer (baseline untouched). Faces/UVs are never touched here.
 */
export function applyNoseModifications(
  base: Float32Array,
  masks: RegionMasks,
  params: NoseParams,
  mmToWorld: number | null,
): Float32Array {
  const n = base.length / 3;
  if (n !== masks.count) throw invalid('baseline topology or vertex order changed');
  checkInputs(params, mmToWorld);
  const p = params;
  if (!Object.values(p).some((v) => v !== 0)) return base.slice();
  if ((p.tip_width_mm || p.alar_width_mm || p.bridge_width_mm) && !masks.widthSymmetryVerified) {
    throw new DeformError('symmetry_unavailable', 'symmetry_unavailable: explicit matching width pairs required');
  }

  const w = masks.weights;
  const scale = mmToWorld ?? 0;
  const angle = -(p.tip_rotation_deg * Math.PI) / 180;
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const [, py, pz] = masks.pivot;
  const out = new Float32Array(base.length);

  for (let i = 0; i < n; i++) {
    const vx = base[i * 3];
    const vy = base[i * 3 + 1];
    const vz = base[i * 3 + 2];
    // Same evaluation order as the numpy expression, in float64.
    let dz = scale * (p.dorsal_hump_mm * w.dorsal_hump[i] + p.tip_projection_mm * w.tip[i]);
    const side = Math.sign(vx - masks.centerlineX);
    const dx =
      0.5 *
      scale *
      side *
      (p.tip_width_mm * w.tip[i] + p.bridge_width_mm * w.bridge[i] + p.alar_width_mm * (w.alar_left[i] + w.alar_right[i]));
    const ly = vy - py;
    const lz = vz - pz;
    const dy = (c * ly - s * lz - ly) * w.tip[i];
    dz += (s * ly + c * lz - lz) * w.tip[i];
    out[i * 3] = vx + dx;
    out[i * 3 + 1] = vy + dy;
    out[i * 3 + 2] = vz + dz;
  }
  for (let i = 0; i < out.length; i++) {
    if (!Number.isFinite(out[i])) throw invalid('deformation produced nonfinite vertices');
  }
  return out;
}
