// Numerical reference: geometry/deform.py and geometry/nose_regions.py.
// Float64 work, dtype-matched anchor/final conversions, no inference and no metric fallback.
export const LIMITS = {
  dorsal_hump_mm: [-4, 2], tip_projection_mm: [-4, 4], tip_rotation_deg: [-15, 15],
  tip_width_mm: [-3, 1], alar_width_mm: [-4, 2], bridge_width_mm: [-2, 2],
} as const;
export type NoseParams = Record<keyof typeof LIMITS, number>;
export const MASK_NAMES = ['dorsal_hump', 'tip', 'alar_left', 'alar_right', 'bridge'] as const;
export type MaskName = (typeof MASK_NAMES)[number];
export type Positions = Float32Array | Float64Array;
export type DeformErrorCode = 'scale_unavailable' | 'symmetry_unavailable' | 'unsafe_deformation' | 'invalid';
export class DeformError extends Error {
  readonly code: DeformErrorCode;
  constructor(code: DeformErrorCode, message: string) { super(message); this.code = code; this.name = new.target.name; }
}
export class ValueError extends DeformError { constructor(message: string) { super('invalid', message); } }
export class ScaleUnavailable extends DeformError { constructor(message = 'scale_unavailable: calibrate before millimetre deformation') { super('scale_unavailable', message); } }
export class SymmetryUnavailable extends DeformError { constructor(message = 'symmetry_unavailable: explicit matching width pairs required') { super('symmetry_unavailable', message); } }
export class UnsafeDeformation extends DeformError { constructor(message: string) { super('unsafe_deformation', message); } }
const invalid = (message: string) => new ValueError(message);

export interface WidthSafetyReport {
  requested_width_mm: Pick<NoseParams, 'tip_width_mm' | 'alar_width_mm' | 'bridge_width_mm'>;
  pair_min_fraction: number;
  triangle_fraction: number;
  attenuated: boolean;
}
/** Same report shape used by Person 2 UI components. */
export type DeformReport = WidthSafetyReport;

export interface RegionInput {
  weights: Record<string, ArrayLike<number>>;
  pivot: ArrayLike<number>;
  centerlineX: number;
  widthPairs?: ReadonlyArray<readonly [number, number]> | null;
  widthFixedVertices?: ArrayLike<number> | null;
}
export interface RegionMasks {
  readonly count: number;
  /** Defensive copies. Numerical state is held privately, not in caller-mutable typed arrays. */
  readonly weights: Readonly<Record<MaskName, Float64Array>>;
  readonly pivot: readonly [number, number, number];
  readonly centerlineX: number;
  readonly widthPairs: ReadonlyArray<readonly [number, number]> | null;
  readonly widthSymmetryVerified: boolean;
  readonly widthFixedVertices: ReadonlyArray<number>;
}
interface BoundData {
  baseline: Float64Array;
  faces: Uint32Array;
  sourceFaces: ArrayLike<number>;
  weights: Record<MaskName, Float64Array>;
}
const bindings = new WeakMap<RegionMasks, BoundData>();
const same = (a: ArrayLike<number>, b: ArrayLike<number>) => a.length === b.length && Array.from(a).every((v, i) => v === b[i]);
const finite = (a: ArrayLike<number>) => Array.from(a).every((v) => typeof v === 'number' && Number.isFinite(v));

export function validateMesh(vertices: ArrayLike<number>, faces: ArrayLike<number>): void {
  if (!vertices || vertices.length < 9 || vertices.length % 3 || !finite(vertices)) throw invalid('vertices must be finite floating (N,3) positions');
  if (!faces || faces instanceof Float32Array || faces instanceof Float64Array || !faces.length || faces.length % 3) throw invalid('faces must be integer (M,3) triangles');
  const n = vertices.length / 3;
  for (let i = 0; i < faces.length; i += 3) {
    const a = faces[i], b = faces[i + 1], c = faces[i + 2];
    if (![a, b, c].every((v) => Number.isInteger(v) && v >= 0 && v < n)) throw invalid('invalid face indices');
    if (a === b || b === c || a === c) throw invalid('face repeats a vertex');
  }
}

/** External artifact fingerprints are checked by useDeformationBridge before this binder. */
export function bindRegionMasks(vertices: ArrayLike<number>, input: RegionInput, faces: ArrayLike<number>): RegionMasks {
  validateMesh(vertices, faces);
  const n = vertices.length / 3;
  const names = Object.keys(input.weights);
  if (names.length !== 5 || !MASK_NAMES.every((k) => names.includes(k))) throw invalid('five named region masks required');
  const pivot = Array.from(input.pivot);
  if (pivot.length !== 3 || !finite(pivot)) throw invalid('finite subnasale pivot required');
  const cx = Number(input.centerlineX);
  if (!Number.isFinite(cx)) throw invalid('finite centerline required');
  const w = {} as Record<MaskName, Float64Array>;
  for (const name of MASK_NAMES) {
    const src = input.weights[name];
    if (src.length !== n || !finite(src)) throw invalid('mask must be finite (N,) weights in [0,1]');
    w[name] = Float64Array.from(src);
    if (w[name].some((v) => v < 0 || v > 1)) throw invalid('mask must be finite (N,) weights in [0,1]');
  }
  const scalarCenter = vertices instanceof Float32Array ? Math.fround(cx) : cx;
  const x = Float64Array.from({ length: n }, (_, i) => vertices instanceof Float32Array ? Math.fround(vertices[i * 3] - scalarCenter) : vertices[i * 3] - scalarCenter);
  for (let i = 0; i < n; i++) {
    if ((x[i] <= 0 && w.alar_left[i]) || (x[i] >= 0 && w.alar_right[i])) throw invalid('alar side masks violate declared centerline');
    if (w.bridge[i] * w.tip[i]) throw invalid('bridge and tip masks must have disjoint support');
    if (w.tip[i] * (w.alar_left[i] + w.alar_right[i])) throw invalid('tip mask must keep alar anchors fixed');
    const dx = vertices[i * 3] - pivot[0], dy = vertices[i * 3 + 1] - pivot[1], dz = vertices[i * 3 + 2] - pivot[2];
    if (Math.sqrt(dx * dx + dy * dy + dz * dz) <= 1e-10 && w.tip[i]) throw invalid('tip mask must keep subnasale pivot fixed');
  }
  const fixedInput = input.widthFixedVertices ?? [];
  if (fixedInput instanceof Float32Array || fixedInput instanceof Float64Array) throw invalid('width_fixed_vertices must be integer indices');
  const fixed = Object.freeze(Array.from(fixedInput));
  if (!fixed.every(i => Number.isInteger(i) && i >= 0 && i < n)) throw invalid('width_fixed_vertices must be integer in-range indices');
  const fixedSet = new Set(fixed);
  if (fixedSet.size !== fixed.length) throw invalid('width_fixed_vertices must be unique');
  let pairs: ReadonlyArray<readonly [number, number]> | null = null;
  if (input.widthPairs != null) {
    const seen = new Set<number>();
    pairs = Object.freeze(input.widthPairs.map((pair) => {
      if (pair instanceof Float32Array || pair instanceof Float64Array || pair.length !== 2 || !pair.every(Number.isInteger)) throw invalid('width_pairs must be an integer (K,2) array');
      for (const index of pair) {
        if (index < 0 || index >= n) throw invalid('width pair index out of range');
        if (fixedSet.has(index)) throw invalid('width-fixed vertices cannot also be paired');
        if (seen.has(index)) throw invalid('width pairs must be one-to-one');
        seen.add(index);
      }
      if (x[pair[0]] <= 0 || x[pair[1]] >= 0) throw invalid('width pairs must be declared +X/-X correspondences');
      return Object.freeze([pair[0], pair[1]]) as readonly [number, number];
    }));
    for (const influence of [w.tip, w.bridge, Float64Array.from(x, (_, i) => w.alar_left[i] + w.alar_right[i])]) {
      for (let i = 0; i < n; i++) if (influence[i] > 0 && x[i] !== 0 && !seen.has(i) && !fixedSet.has(i)) throw invalid('width pairs do not cover active lateral vertices');
      for (const [left, right] of pairs) if (Math.abs(influence[left] - influence[right]) > 1e-12) throw invalid('paired width weights must agree');
    }
  }
  const masks: RegionMasks = Object.freeze({
    count: n,
    get weights() { return Object.fromEntries(MASK_NAMES.map((name) => [name, w[name].slice()])) as Record<MaskName, Float64Array>; },
    pivot: Object.freeze([pivot[0], pivot[1], pivot[2]]) as readonly [number, number, number],
    centerlineX: cx, widthFixedVertices: fixed, widthPairs: pairs, widthSymmetryVerified: pairs !== null,
  });
  bindings.set(masks, { baseline: Float64Array.from(vertices), faces: Uint32Array.from(faces), sourceFaces: faces, weights: w });
  return masks;
}

function checkInputs(params: NoseParams, scale: number | null) {
  const known = Object.keys(LIMITS) as Array<keyof NoseParams>;
  if (Object.keys(params).length !== known.length || !known.every((k) => Object.hasOwn(params, k))) throw invalid('all six known parameters required');
  for (const key of known) {
    const value = params[key], [lo, hi] = LIMITS[key];
    if (typeof value !== 'number' || !Number.isFinite(value)) throw invalid('parameters must be finite numbers');
    if (value < lo || value > hi) throw invalid('parameter outside permitted range: ' + key);
  }
  if (scale !== null && (typeof scale !== 'number' || !Number.isFinite(scale) || scale <= 0)) throw invalid('scale must be null or finite positive number');
  if (scale === null && known.some((k) => k.endsWith('_mm') && params[k] !== 0)) throw new ScaleUnavailable();
}

// Same engineering floors as Python; no runtime tolerance or anatomical calibration is added.
export const SAFETY = { centerlineReserve: .20, projectedArea: .20, minEdge: .25, maxEdge: 4, shape: .20 } as const;
type Vec = [number, number, number];
const cross = (a: Vec, b: Vec): Vec => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const neg = (a: Vec): Vec => [-a[0], -a[1], -a[2]];
function edges(v: ArrayLike<number>, f: ArrayLike<number>, offset: number): Vec[] {
  const out: Vec[] = [];
  for (let k = 0; k < 3; k++) {
    const a = f[offset + k] * 3, b = f[offset + (k + 1) % 3] * 3;
    out.push([v[b] - v[a], v[b + 1] - v[a + 1], v[b + 2] - v[a + 2]]);
  }
  return out;
}
class WidthPath {
  readonly a: Float64Array; readonly b: Float64Array; readonly c: Float64Array;
  readonly referenceSq: Float64Array; readonly referenceSum: Float64Array;
  readonly projection: Float64Array; readonly projectionStep: Float64Array;
  constructor(base: Positions, anchor: Float64Array, faces: Uint32Array, lateral: Float64Array) {
    this.a = new Float64Array(faces.length); this.b = new Float64Array(faces.length); this.c = new Float64Array(faces.length);
    this.referenceSq = new Float64Array(faces.length); this.referenceSum = new Float64Array(faces.length / 3);
    this.projection = new Float64Array(faces.length / 3); this.projectionStep = new Float64Array(faces.length / 3);
    for (let i = 0; i < faces.length; i += 3) {
      const ref = edges(base, faces, i), initial = edges(anchor, faces, i);
      const normal = cross(ref[0], neg(ref[2])), normalSq = dot(normal, normal);
      if (!Number.isFinite(normalSq) || normalSq <= 0) throw new UnsafeDeformation('degenerate or unrepresentable baseline triangles');
      const step = [0, 1, 2].map((k): Vec => [lateral[faces[i + (k + 1) % 3]] - lateral[faces[i + k]], 0, 0]);
      const initialNormal = cross(initial[0], neg(initial[2]));
      const s0 = cross(step[0], neg(initial[2])), s1 = cross(initial[0], neg(step[2]));
      const nStep: Vec = [s0[0] + s1[0], s0[1] + s1[1], s0[2] + s1[2]];
      const j = i / 3;
      this.projection[j] = dot(normal, initialNormal) / normalSq;
      this.projectionStep[j] = dot(normal, nStep) / normalSq;
      for (let k = 0; k < 3; k++) {
        const r = dot(ref[k], ref[k]);
        if (!Number.isFinite(r) || r <= 0) throw new UnsafeDeformation('degenerate or unrepresentable baseline triangles');
        this.referenceSq[i + k] = r;
        this.referenceSum[j] += r;
        const dx = step[k][0];
        this.a[i + k] = dx * dx;
        this.b[i + k] = 2 * initial[k][0] * dx;
        this.c[i + k] = dot(initial[k], initial[k]);
      }
      const cSum = this.c[i] + this.c[i + 1] + this.c[i + 2];
      if (![this.projection[j], this.projectionStep[j], this.referenceSum[j], cSum,
        ...this.a.subarray(i, i + 3), ...this.b.subarray(i, i + 3), ...this.c.subarray(i, i + 3)].every(Number.isFinite)) {
        throw new UnsafeDeformation('nonfinite deformation safety calculation');
      }
    }
  }
  safe(factor: number): boolean {
    for (let i = 0; i < this.a.length; i += 3) {
      const j = i / 3;
      const projected = Math.min(this.projection[j], this.projection[j] + factor * this.projectionStep[j]);
      if (!(projected >= SAFETY.projectedArea)) return false;
      let endSum = 0, startSum = 0;
      for (let k = i; k < i + 3; k++) {
        const a = this.a[k], b = this.b[k], c = this.c[k], ref = this.referenceSq[k];
        const end = c + factor * (b + factor * a);
        const turning = Math.max(0, Math.min(factor, a > 0 ? -b / (2 * a) : 0));
        const min = c + turning * (b + turning * a);
        if (!(min >= SAFETY.minEdge ** 2 * ref) || !(Math.max(c, end) <= SAFETY.maxEdge ** 2 * ref)) return false;
        startSum += c; endSum += end;
      }
      if (!(projected * this.referenceSum[j] >= SAFETY.shape * Math.max(startSum, endSum))) return false;
    }
    return true;
  }
}
function converted<T extends Positions>(base: T, values: ArrayLike<number>): T {
  return (base instanceof Float32Array ? Float32Array.from(values) : Float64Array.from(values)) as T;
}
function safeWidthResult<T extends Positions>(base: T, anchor: Float64Array, faces: Uint32Array, lateral: Float64Array): [T, number] {
  const path = new WidthPath(base, anchor, faces, lateral);
  if (!path.safe(0)) throw new UnsafeDeformation('non-width deformation is unsafe; width attenuation cannot repair it');
  let factor = 1;
  if (!path.safe(1)) {
    let low = 0, high = 1;
    for (let iteration = 0; iteration < 32; iteration++) {
      const mid = (low + high) * .5;
      if (path.safe(mid)) low = mid; else high = mid;
    }
    factor = low;
  }
  for (let iteration = 0; iteration < 9; iteration++) {
    const work = anchor.slice();
    for (let i = 0; i < lateral.length; i++) work[i * 3] += factor * lateral[i];
    const candidate = converted(base, work);
    if (!finite(candidate)) throw new UnsafeDeformation('deformation produced nonfinite vertices');
    const actual = Float64Array.from(lateral, (_, i) => candidate[i * 3] - anchor[i * 3]);
    if (new WidthPath(base, anchor, faces, actual).safe(1)) return [candidate, factor];
    factor *= 1 - 1e-6;
  }
  throw new UnsafeDeformation('no representable safe width result');
}

export function applyNoseModificationsWithReport<T extends Positions>(base: T, masks: RegionMasks, params: NoseParams, mmToWorld: number | null): { positions: T; report: WidthSafetyReport } {
  if (!(base instanceof Float32Array || base instanceof Float64Array)) throw invalid('vertices must be a floating (N,3) array');
  const data = bindings.get(masks);
  if (!data) throw invalid('RegionMasks with verified correspondence required');
  validateMesh(base, data.sourceFaces);
  if (!same(base, data.baseline) || !same(data.faces, data.sourceFaces)) throw invalid('baseline topology or vertex order changed');
  checkInputs(params, mmToWorld);
  const report: WidthSafetyReport = {
    requested_width_mm: { tip_width_mm: params.tip_width_mm, alar_width_mm: params.alar_width_mm, bridge_width_mm: params.bridge_width_mm },
    pair_min_fraction: 1, triangle_fraction: 1, attenuated: false,
  };
  const n = base.length / 3;
  if (!Object.values(params).some((v) => v !== 0)) {
    new WidthPath(base, Float64Array.from(base), data.faces, new Float64Array(n));
    return { positions: base.slice() as T, report };
  }
  const widthActive = params.tip_width_mm || params.alar_width_mm || params.bridge_width_mm;
  if (widthActive && !masks.widthSymmetryVerified) throw new SymmetryUnavailable();
  const w = data.weights, scale = mmToWorld ?? 0;
  const angle = -(params.tip_rotation_deg * Math.PI / 180), c = Math.cos(angle), s = Math.sin(angle);
  const work = new Float64Array(base.length);
  for (let i = 0; i < n; i++) {
    const vx = base[i * 3], vy = base[i * 3 + 1], vz = base[i * 3 + 2];
    let dz = scale * (params.dorsal_hump_mm * w.dorsal_hump[i] + params.tip_projection_mm * w.tip[i]);
    const ly = vy - masks.pivot[1], lz = vz - masks.pivot[2];
    const dy = (c * ly - s * lz - ly) * w.tip[i];
    dz += (s * ly + c * lz - lz) * w.tip[i];
    work[i * 3] = vx; work[i * 3 + 1] = vy + dy; work[i * 3 + 2] = vz + dz;
  }
  const anchor = Float64Array.from(converted(base, work));
  if (!finite(anchor)) throw new UnsafeDeformation('non-width deformation produced nonfinite vertices');
  const lateral = new Float64Array(n);
  if (widthActive) {
    for (const [positive, negative] of masks.widthPairs!) {
      let requested = 0;
      for (const [p, wl, wr] of [
        [params.tip_width_mm, w.tip[positive], w.tip[negative]],
        [params.bridge_width_mm, w.bridge[positive], w.bridge[negative]],
        [params.alar_width_mm, w.alar_left[positive] + w.alar_right[positive], w.alar_left[negative] + w.alar_right[negative]],
      ]) requested += .5 * scale * p * Math.min(wl, wr);
      if (!Number.isFinite(requested)) throw new UnsafeDeformation('nonfinite requested width field');
      let applied = requested;
      if (requested < 0) {
        // NumPy 1.26 retains float32 in array-minus-Python-scalar and scalar*radius.
        const single = base instanceof Float32Array;
        const center = single ? Math.fround(masks.centerlineX) : masks.centerlineX;
        const rp = single ? Math.fround(base[positive * 3] - center) : base[positive * 3] - center;
        const rn = single ? Math.fround(center - base[negative * 3]) : center - base[negative * 3];
        const radius = Math.min(rp, rn);
        const budget = single ? Math.fround(Math.fround(1 - SAFETY.centerlineReserve) * radius) : (1 - SAFETY.centerlineReserve) * radius;
        applied = -budget * Math.tanh(-requested / budget);
      }
      if (!Number.isFinite(applied)) throw new UnsafeDeformation('width pair has no representable contraction budget');
      lateral[positive] = applied; lateral[negative] = -applied;
      if (requested !== 0) report.pair_min_fraction = Math.min(report.pair_min_fraction, Math.abs(applied / requested));
    }
  }
  const [positions, factor] = safeWidthResult(base, anchor, data.faces, lateral);
  report.triangle_fraction = factor;
  report.attenuated = report.pair_min_fraction < 1 - 1e-10 || factor < 1;
  return { positions, report };
}

/** Compatibility array API. UI integrations should consume the diagnostic companion instead. */
export function applyNoseModifications<T extends Positions>(base: T, masks: RegionMasks, params: NoseParams, scale: number | null): T {
  const { positions, report } = applyNoseModificationsWithReport(base, masks, params, scale);
  if (report.attenuated) console.warn('WidthAttenuationWarning: requested width attenuated; use applyNoseModificationsWithReport diagnostics.');
  return positions;
}
