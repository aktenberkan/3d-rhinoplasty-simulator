// TypeScript port of geometry/deform.py (apply_nose_modifications[_with_report]) and the integrity
// checks of geometry/nose_regions.py (RegionMasks), as docs/frontend-backend-handoff.md asks.
//
// Reference: geometry/deform.py on origin/fix/width-deformation-safety @ 9f3a625 (safety algorithm
// from 2b8aadd5b57e35153e61e2699fbe731c2a0ebeb9, docs/width-deformation-safety.md). When the Python
// changes, this file must change with it and `npm run parity` must pass again.
//
// Numerics follow numpy: geometry is promoted to float64, the GLB buffer stays float32 and every
// value numpy computes in float32 (x − centerline, pair budgets, rounded anchor/result) is rounded
// with Math.fround here as well.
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

export type DeformErrorCode = 'scale_unavailable' | 'symmetry_unavailable' | 'unsafe_deformation' | 'invalid';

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
  /** Verified [+X, −X] pairs (flat), empty when width tools are unavailable. */
  readonly widthPairs: Int32Array;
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

  // numpy: float32 column minus a Python float stays float32.
  const x = new Float64Array(n);
  const cx32 = Math.fround(cx);
  for (let i = 0; i < n; i++) x[i] = Math.fround(vertices[i * 3] - cx32);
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
  const flatPairs = new Int32Array(verified && pairs ? pairs.length * 2 : 0);
  if (verified && pairs) pairs.forEach(([l, r], k) => ((flatPairs[k * 2] = l), (flatPairs[k * 2 + 1] = r)));

  return {
    count: n,
    weights: w,
    pivot: [pivot[0], pivot[1], pivot[2]],
    centerlineX: cx,
    widthSymmetryVerified: verified,
    widthPairs: flatPairs,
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
  if (mmToWorld !== null && !(typeof mmToWorld === 'number' && Number.isFinite(mmToWorld) && mmToWorld > 0)) {
    throw invalid('scale must be null or finite positive number');
  }
  const anyMm = known.some((k) => k.endsWith('_mm') && params[k] !== 0);
  if (anyMm && mmToWorld === null) {
    throw new DeformError('scale_unavailable', 'scale_unavailable: calibrate before millimetre deformation');
  }
}

/** mesh_arrays face checks: integer (M,3) triangles in range, no repeated vertex. */
function checkFaces(faces: ArrayLike<number>, n: number) {
  if (!faces.length || faces.length % 3 !== 0) throw invalid('faces must be an integer (M,3) array');
  for (let f = 0; f < faces.length; f += 3) {
    const a = faces[f];
    const b = faces[f + 1];
    const c = faces[f + 2];
    for (const i of [a, b, c]) {
      if (!Number.isInteger(i) || i < 0 || i >= n) throw invalid('invalid face indices');
    }
    if (a === b || b === c || a === c) throw invalid('face repeats a vertex');
  }
}

// Engineering quality floors, relative to the supplied baseline, not anatomical limits.
export const CENTERLINE_RESERVE = 0.2;
export const MIN_PROJECTED_AREA_RATIO = 0.2;
export const MIN_EDGE_RATIO = 0.25;
export const MAX_EDGE_RATIO = 4.0;
export const MIN_SHAPE_RATIO = 0.2;

const unsafe = (msg: string) => new DeformError('unsafe_deformation', msg);
const WIDTH_KEYS = ['tip_width_mm', 'alar_width_mm', 'bridge_width_mm'] as const;

/** Width diagnostics, same fields as apply_nose_modifications_with_report. */
export interface DeformReport {
  /** The three nominal width inputs, unchanged. */
  requested_width_mm: Record<(typeof WIDTH_KEYS)[number], number>;
  /** Smallest achieved/requested ratio over nonzero pair requests after smooth pair saturation. */
  pair_min_fraction: number;
  /** Common adaptive scale applied to the whole lateral field by the triangle-safety search. */
  triangle_fraction: number;
  /** True when the nominal width request was reduced for mesh safety. */
  attenuated: boolean;
}

/** Port of _paired_width_field: combine widths, then smoothly limit inward motion per pair. */
function pairedWidthField(v: Float32Array, masks: RegionMasks, p: NoseParams, scale: number) {
  const w = masks.weights;
  const pairs = masks.widthPairs;
  const k = pairs.length / 2;
  const requested = new Float64Array(k);
  const influences: Array<[number, (i: number) => number]> = [
    [p.tip_width_mm, (i) => w.tip[i]],
    [p.bridge_width_mm, (i) => w.bridge[i]],
    [p.alar_width_mm, (i) => w.alar_left[i] + w.alar_right[i]],
  ];
  for (const [value, inf] of influences) {
    const f = 0.5 * scale * value; // numpy evaluates the scalar product first
    for (let j = 0; j < k; j++) {
      // Shared support keeps the two sides exactly opposite (binder allows 1e-12 differences).
      requested[j] += f * Math.min(inf(pairs[j * 2]), inf(pairs[j * 2 + 1]));
    }
  }
  for (let j = 0; j < k; j++) if (!Number.isFinite(requested[j])) throw unsafe('nonfinite requested width field');

  const applied = Float64Array.from(requested);
  const cx32 = Math.fround(masks.centerlineX);
  const reserve32 = Math.fround(1 - CENTERLINE_RESERVE);
  for (let j = 0; j < k; j++) {
    if (!(requested[j] < 0)) continue;
    // float32 in numpy (float32 column minus Python float), so rounded the same way here.
    const rPos = Math.fround(v[pairs[j * 2] * 3] - cx32);
    const rNeg = Math.fround(cx32 - v[pairs[j * 2 + 1] * 3]);
    const budget = Math.fround(reserve32 * Math.min(rPos, rNeg));
    applied[j] = -budget * Math.tanh(-requested[j] / budget);
  }
  for (let j = 0; j < k; j++) if (!Number.isFinite(applied[j])) throw unsafe('width pair has no representable contraction budget');

  const field = new Float64Array(masks.count);
  let fraction = Infinity;
  for (let j = 0; j < k; j++) {
    field[pairs[j * 2]] = applied[j];
    field[pairs[j * 2 + 1]] = -applied[j];
    if (requested[j] !== 0) fraction = Math.min(fraction, Math.abs(applied[j] / requested[j]));
  }
  return { field, fraction: fraction === Infinity ? 1 : fraction };
}

/**
 * Port of _WidthPath: sufficient safety bounds for every t in [0, factor] of the path
 * anchor + t·(lateral, 0, 0). Normals are affine in t, squared edge lengths quadratic.
 * Per face and edge k (0..2) the values are stored flat: face f, edge k → f*3+k.
 */
class WidthPath {
  private readonly projection: Float64Array;
  private readonly projectionStep: Float64Array;
  private readonly a: Float64Array;
  private readonly b: Float64Array;
  private readonly c: Float64Array;
  private readonly referenceSq: Float64Array;
  private readonly referenceSum: Float64Array;
  private readonly cSum: Float64Array;

  constructor(baseline: ArrayLike<number>, anchor: Float64Array, faces: ArrayLike<number>, lateral: Float64Array) {
    const m = faces.length / 3;
    this.projection = new Float64Array(m);
    this.projectionStep = new Float64Array(m);
    this.a = new Float64Array(m * 3);
    this.b = new Float64Array(m * 3);
    this.c = new Float64Array(m * 3);
    this.referenceSq = new Float64Array(m * 3);
    this.referenceSum = new Float64Array(m);
    this.cSum = new Float64Array(m);
    const B = baseline;
    const A = anchor;
    const L = lateral;
    // Scalar form of the per-face vector math (no per-face allocations). The operation order
    // matches the vector helpers exactly, so results stay bit-identical to the Python reference.
    for (let f = 0; f < m; f++) {
      const i0 = faces[f * 3];
      const i1 = faces[f * 3 + 1];
      const i2 = faces[f * 3 + 2];
      const p0 = i0 * 3;
      const p1 = i1 * 3;
      const p2 = i2 * 3;
      // edges k: r_k = tri[(k+1)%3] − tri[k] for the baseline, e_k for the anchor.
      const r0x = B[p1] - B[p0], r0y = B[p1 + 1] - B[p0 + 1], r0z = B[p1 + 2] - B[p0 + 2];
      const r1x = B[p2] - B[p1], r1y = B[p2 + 1] - B[p1 + 1], r1z = B[p2 + 2] - B[p1 + 2];
      const r2x = B[p0] - B[p2], r2y = B[p0 + 1] - B[p2 + 1], r2z = B[p0 + 2] - B[p2 + 2];
      const e0x = A[p1] - A[p0], e0y = A[p1 + 1] - A[p0 + 1], e0z = A[p1 + 2] - A[p0 + 2];
      const e1x = A[p2] - A[p1], e1y = A[p2 + 1] - A[p1 + 1], e1z = A[p2 + 2] - A[p1 + 2];
      const e2x = A[p0] - A[p2], e2y = A[p0 + 1] - A[p2 + 1], e2z = A[p0 + 2] - A[p2 + 2];
      const dx0 = L[i1] - L[i0];
      const dx1 = L[i2] - L[i1];
      const dx2 = L[i0] - L[i2];

      // base_normal = cross(r0, −r2)
      const bnx = r0y * -r2z - r0z * -r2y;
      const bny = r0z * -r2x - r0x * -r2z;
      const bnz = r0x * -r2y - r0y * -r2x;
      const normalSq = bnx * bnx + bny * bny + bnz * bnz;
      const rs0 = r0x * r0x + r0y * r0y + r0z * r0z;
      const rs1 = r1x * r1x + r1y * r1y + r1z * r1z;
      const rs2 = r2x * r2x + r2y * r2y + r2z * r2z;
      const refSum = rs0 + rs1 + rs2;
      const finite =
        Number.isFinite(rs0) && rs0 > 0 && Number.isFinite(rs1) && rs1 > 0 && Number.isFinite(rs2) && rs2 > 0;
      if (!Number.isFinite(normalSq) || normalSq <= 0 || !finite) {
        throw unsafe('degenerate or unrepresentable baseline triangles');
      }
      // initial normal = cross(e0, −e2)
      const inx = e0y * -e2z - e0z * -e2y;
      const iny = e0z * -e2x - e0x * -e2z;
      const inz = e0x * -e2y - e0y * -e2x;
      // step normal = cross((dx0,0,0), −e2) + cross(e0, (−dx2,0,0))
      const stx = (0 * -e2z - 0 * -e2y) + (e0y * 0 - e0z * 0);
      const sty = (0 * -e2x - dx0 * -e2z) + (e0z * -dx2 - e0x * 0);
      const stz = (dx0 * -e2y - 0 * -e2x) + (e0x * 0 - e0y * -dx2);
      const proj = (bnx * inx + bny * iny + bnz * inz) / normalSq;
      const step = (bnx * stx + bny * sty + bnz * stz) / normalSq;
      const k0 = f * 3;
      const a0 = dx0 * dx0, a1 = dx1 * dx1, a2 = dx2 * dx2;
      const b0 = 2 * e0x * dx0, b1 = 2 * e1x * dx1, b2 = 2 * e2x * dx2;
      const c0 = e0x * e0x + e0y * e0y + e0z * e0z;
      const c1 = e1x * e1x + e1y * e1y + e1z * e1z;
      const c2 = e2x * e2x + e2y * e2y + e2z * e2z;
      const cs = c0 + c1 + c2;
      this.projection[f] = proj;
      this.projectionStep[f] = step;
      this.referenceSq[k0] = rs0;
      this.referenceSq[k0 + 1] = rs1;
      this.referenceSq[k0 + 2] = rs2;
      this.a[k0] = a0;
      this.a[k0 + 1] = a1;
      this.a[k0 + 2] = a2;
      this.b[k0] = b0;
      this.b[k0 + 1] = b1;
      this.b[k0 + 2] = b2;
      this.c[k0] = c0;
      this.c[k0 + 1] = c1;
      this.c[k0 + 2] = c2;
      this.referenceSum[f] = refSum;
      this.cSum[f] = cs;
      // Fast path: a finite sum means every term is finite; otherwise check each (sum may overflow).
      if (
        !Number.isFinite(proj + step + refSum + cs + a0 + a1 + a2 + b0 + b1 + b2 + c0 + c1 + c2) &&
        ![proj, step, refSum, cs, a0, a1, a2, b0, b1, b2, c0, c1, c2].every(Number.isFinite)
      ) {
        throw unsafe('nonfinite deformation safety calculation');
      }
    }
  }

  safe(factor: number): boolean {
    const minEdgeSq = MIN_EDGE_RATIO ** 2;
    const maxEdgeSq = MAX_EDGE_RATIO ** 2;
    const m = this.projection.length;
    for (let f = 0; f < m; f++) {
      const projectedMin = Math.min(this.projection[f], this.projection[f] + factor * this.projectionStep[f]);
      if (!(projectedMin >= MIN_PROJECTED_AREA_RATIO)) return false;
      let endSum = 0;
      for (let q = 0; q < 3; q++) {
        const i = f * 3 + q;
        const a = this.a[i];
        const b = this.b[i];
        const c = this.c[i];
        const endSq = c + factor * (b + factor * a);
        endSum += endSq;
        let turning = a > 0 ? -b / (2 * a) : 0;
        turning = Math.min(Math.max(turning, 0), factor);
        const minSq = c + turning * (b + turning * a);
        if (!(minSq >= minEdgeSq * this.referenceSq[i])) return false;
        if (!(Math.max(c, endSq) <= maxEdgeSq * this.referenceSq[i])) return false;
      }
      const largestEdgeSum = Math.max(this.cSum[f], endSum);
      if (!(projectedMin * this.referenceSum[f] >= MIN_SHAPE_RATIO * largestEdgeSum)) return false;
    }
    return true;
  }
}

/** Port of _safe_width_result: one scalar for the whole lateral field (pairs and falloff kept). */
function safeWidthResult(baseline: Float32Array, anchor: Float64Array, faces: ArrayLike<number>, lateral: Float64Array) {
  const path = new WidthPath(baseline, anchor, faces, lateral);
  if (!path.safe(0)) throw unsafe('non-width deformation is unsafe; width attenuation cannot repair it');
  let factor = 1.0;
  if (!path.safe(1)) {
    let low = 0.0;
    let high = 1.0;
    for (let i = 0; i < 32; i++) {
      const mid = (low + high) * 0.5;
      if (path.safe(mid)) low = mid;
      else high = mid;
    }
    factor = low; // approach the safety boundary continuously from below
  }
  const n = baseline.length / 3;
  for (let attempt = 0; attempt < 9; attempt++) {
    const candidate = new Float32Array(baseline.length);
    const actual = new Float64Array(n);
    let finite = true;
    for (let i = 0; i < n; i++) {
      const x = Math.fround(anchor[i * 3] + factor * lateral[i]);
      candidate[i * 3] = x;
      candidate[i * 3 + 1] = anchor[i * 3 + 1];
      candidate[i * 3 + 2] = anchor[i * 3 + 2];
      if (!Number.isFinite(x)) finite = false;
      actual[i] = x - anchor[i * 3];
    }
    if (!finite) throw unsafe('deformation produced nonfinite vertices');
    // Verify the actual returned float32 buffer, not only the ideal float64 calculation.
    if (new WidthPath(baseline, anchor, faces, actual).safe(1)) return { positions: candidate, factor };
    factor *= 1 - 1e-6; // tiny rounding backoff, not a discontinuous half-step
  }
  throw unsafe('no representable safe width result');
}

/**
 * Port of apply_nose_modifications_with_report. Always recomputed from the immutable float32
 * baseline (GLB order) with all six values; returns a fresh buffer and the width diagnostics.
 * Faces, vertex order and UVs are never changed. Nominal widths target total change, half per
 * side; narrowing is smoothly limited per explicit pair and a common factor keeps every triangle
 * within the quality floors. Report the fractions instead of claiming exact millimetres.
 */
export function applyNoseModificationsWithReport(
  base: Float32Array,
  faces: ArrayLike<number>,
  masks: RegionMasks,
  params: NoseParams,
  mmToWorld: number | null,
): { positions: Float32Array; report: DeformReport } {
  const n = base.length / 3;
  if (base.length % 3 !== 0 || n < 3) throw invalid('vertices must be a floating (N,3) array');
  for (let i = 0; i < base.length; i++) if (!Number.isFinite(base[i])) throw invalid('vertices must be finite');
  checkFaces(faces, n);
  if (n !== masks.count) throw invalid('baseline topology or vertex order changed');
  checkInputs(params, mmToWorld);
  const p = params;
  const report: DeformReport = {
    requested_width_mm: { tip_width_mm: p.tip_width_mm, alar_width_mm: p.alar_width_mm, bridge_width_mm: p.bridge_width_mm },
    pair_min_fraction: 1,
    triangle_fraction: 1,
    attenuated: false,
  };
  const base64 = Float64Array.from(base);
  if (!Object.values(p).some((v) => v !== 0)) {
    new WidthPath(base, base64, faces, new Float64Array(n)); // rejects a degenerate baseline
    return { positions: base.slice(), report };
  }
  const anyWidth = WIDTH_KEYS.some((k) => p[k] !== 0);
  if (anyWidth && !masks.widthSymmetryVerified) {
    throw new DeformError('symmetry_unavailable', 'symmetry_unavailable: explicit matching width pairs required');
  }

  const w = masks.weights;
  const scale = mmToWorld ?? 0;
  const angle = -(p.tip_rotation_deg * Math.PI) / 180;
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const [, py, pz] = masks.pivot;
  // Non-width deltas from the baseline, rounded to the float32 buffer type (numpy astype).
  const anchor = new Float64Array(base.length);
  for (let i = 0; i < n; i++) {
    const vx = base[i * 3];
    const vy = base[i * 3 + 1];
    const vz = base[i * 3 + 2];
    let dz = scale * (p.dorsal_hump_mm * w.dorsal_hump[i] + p.tip_projection_mm * w.tip[i]);
    const ly = vy - py;
    const lz = vz - pz;
    const dy = (c * ly - s * lz - ly) * w.tip[i];
    dz += (s * ly + c * lz - lz) * w.tip[i];
    anchor[i * 3] = vx;
    anchor[i * 3 + 1] = Math.fround(vy + dy);
    anchor[i * 3 + 2] = Math.fround(vz + dz);
  }
  for (let i = 0; i < anchor.length; i++) {
    if (!Number.isFinite(anchor[i])) throw unsafe('non-width deformation produced nonfinite vertices');
  }

  let lateral = new Float64Array(n);
  if (anyWidth) {
    const r = pairedWidthField(base, masks, p, scale);
    lateral = r.field;
    report.pair_min_fraction = r.fraction;
  }
  const { positions, factor } = safeWidthResult(base, anchor, faces, lateral);
  report.triangle_fraction = factor;
  report.attenuated = report.pair_min_fraction < 1 - 1e-10 || report.triangle_fraction < 1;
  return { positions, report };
}

/** Array-only form, like the Python apply_nose_modifications (which warns when attenuated). */
export function applyNoseModifications(
  base: Float32Array,
  faces: ArrayLike<number>,
  masks: RegionMasks,
  params: NoseParams,
  mmToWorld: number | null,
): Float32Array {
  return applyNoseModificationsWithReport(base, faces, masks, params, mmToWorld).positions;
}
