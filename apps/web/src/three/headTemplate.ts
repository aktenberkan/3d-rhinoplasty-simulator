// Generic head TEMPLATE (not a person): public/models/head_template.glb + head_template.meta.json.
// Used in mock mode instead of the synthetic demo head once the asset exists. The asset is built
// from ICT-FaceKit (MIT) by scripts/head-template/build_head_template.py (see
// assets/head-template/SOURCE.md); its landmarks and masks are a temporary version to review with
// Person 3. If the files are missing, mock mode keeps using the demo head.
//
// The meta sidecar carries what the editor needs for this ONE mesh:
//   units / mm_to_world / axis   scale for THIS template only (never applied to a FaceVerse model)
//   quad_edges                   original quad edges (flat vertex-index pairs) for the wireframe
//   symmetry_map                 mirror vertex of each vertex across x = 0 (itself on the centerline)
//   landmarks                    named points: vertex index + position (metres)
//   regions                      the five deform.ts masks, sparse { index, weight } with weights in 0..1
// The masks keep geometry/deform.py's names, so the Python-parity deformation runs unchanged.

import type { RegionInput } from './deform';
import { MASK_NAMES, type MaskName } from './deform';

export const TEMPLATE_GLB_URL = '/models/head_template.glb';
export const TEMPLATE_META_URL = '/models/head_template.meta.json';

export const LANDMARK_NAMES = [
  'nasion',
  'rhinion',
  'pronasale',
  'supratip',
  'subnasale',
  'columella',
  'alar_base_L',
  'alar_base_R',
  'alar_crease_L',
  'alar_crease_R',
  'tip_defining_point_L',
  'tip_defining_point_R',
  'endocanthion_L',
  'endocanthion_R',
  'exocanthion_L',
  'exocanthion_R',
  'stomion',
  'pogonion',
  'tragion_L',
  'tragion_R',
] as const;
export type LandmarkName = (typeof LANDMARK_NAMES)[number];

export interface Landmark {
  index: number;
  position: [number, number, number];
}

export interface SparseWeights {
  index: number[];
  weight: number[];
}

export interface HeadTemplateMeta {
  units: 'm';
  mm_to_world: number;
  axis: 'RH_Y_UP_Z_FORWARD';
  vertex_count: number;
  quad_edges: number[];
  symmetry_map: number[];
  landmarks: Record<LandmarkName, Landmark>;
  regions: Record<MaskName, SparseWeights>;
  source?: { name: string; license: string; version?: string };
}

const fail = (msg: string): never => {
  throw new Error('head_template.meta.json: ' + msg);
};

/** Checks the sidecar against the loaded mesh; throws a Turkish-free technical message on mismatch. */
export function validateTemplateMeta(raw: unknown, positions: ArrayLike<number>): HeadTemplateMeta {
  const m = raw as HeadTemplateMeta;
  const n = positions.length / 3;
  if (!m || typeof m !== 'object') fail('not an object');
  if (m.units !== 'm' || m.axis !== 'RH_Y_UP_Z_FORWARD') fail('units must be "m" and axis RH_Y_UP_Z_FORWARD');
  if (!(m.mm_to_world > 0) || !Number.isFinite(m.mm_to_world)) fail('mm_to_world must be a positive number');
  if (m.vertex_count !== n) fail(`vertex_count ${m.vertex_count} ≠ GLB ${n}`);
  const inRange = (i: number) => Number.isInteger(i) && i >= 0 && i < n;
  if (!Array.isArray(m.quad_edges) || m.quad_edges.length % 2 || !m.quad_edges.every(inRange)) fail('quad_edges must be index pairs');
  if (!Array.isArray(m.symmetry_map) || m.symmetry_map.length !== n || !m.symmetry_map.every(inRange)) {
    fail('symmetry_map must hold one vertex index per vertex');
  }
  for (let i = 0; i < n; i++) if (m.symmetry_map[m.symmetry_map[i]] !== i) fail(`symmetry_map is not an involution at ${i}`);
  for (const name of LANDMARK_NAMES) {
    const l = m.landmarks?.[name];
    if (!l || !inRange(l.index) || l.position?.length !== 3) fail(`landmark ${name} missing or invalid`);
  }
  for (const name of MASK_NAMES) {
    const r = m.regions?.[name];
    if (!r || r.index.length !== r.weight.length || !r.index.every(inRange)) fail(`region ${name} missing or invalid`);
    if (!r.weight.every((w) => Number.isFinite(w) && w >= 0 && w <= 1)) fail(`region ${name} weights must be in 0..1`);
  }
  return m;
}

/**
 * The template's masks in deform.ts form. Pivot = the subnasale landmark (tip rotation axis runs
 * through it along X); width pairs = symmetry_map pairs that carry any width weight.
 */
export function templateRegionInput(meta: HeadTemplateMeta, positions: ArrayLike<number>): RegionInput {
  const n = positions.length / 3;
  const weights = Object.fromEntries(
    MASK_NAMES.map((name) => {
      const dense = new Float64Array(n);
      const r = meta.regions[name];
      r.index.forEach((i, k) => (dense[i] = r.weight[k]));
      return [name, dense];
    }),
  ) as Record<MaskName, Float64Array>;
  const widthWeight = (i: number) => weights.tip[i] + weights.bridge[i] + weights.alar_left[i] + weights.alar_right[i];
  const pairs: Array<[number, number]> = [];
  for (let i = 0; i < n; i++) {
    const j = meta.symmetry_map[i];
    if (j === i || positions[i * 3] <= 0) continue; // centerline, or the −X side (taken from its +X twin)
    if (widthWeight(i) > 0 || widthWeight(j) > 0) pairs.push([i, j]);
  }
  return { weights, pivot: meta.landmarks.subnasale.position, centerlineX: 0, widthPairs: pairs };
}

/**
 * Nasolabial angle in degrees, in the sagittal (Y-Z) plane at subnasale: between the columella
 * direction (subnasale → columella) and the upper lip direction (subnasale → stomion). The
 * landmark set has no labrale superius, so stomion stands in for the lip tangent.
 */
export function nasolabialAngle(positions: ArrayLike<number>, landmarks: Pick<Record<LandmarkName, Landmark>, 'subnasale' | 'columella' | 'stomion'>): number {
  const p = (l: Landmark) => [positions[l.index * 3 + 1], positions[l.index * 3 + 2]] as const;
  const [sy, sz] = p(landmarks.subnasale);
  const [cy, cz] = p(landmarks.columella);
  const [ly, lz] = p(landmarks.stomion);
  const a = Math.atan2(cz - sz, cy - sy);
  const b = Math.atan2(lz - sz, ly - sy);
  let d = Math.abs(a - b) * (180 / Math.PI);
  if (d > 180) d = 360 - d;
  return d;
}

/**
 * Fetches the template; null when it is not installed. Vite's dev server answers unknown paths with
 * index.html, so a missing file is recognised by its content, not only by the status code.
 */
export async function fetchTemplate(): Promise<{ bytes: ArrayBuffer; meta: unknown } | null> {
  const metaRes = await fetch(TEMPLATE_META_URL).catch(() => null);
  if (!metaRes?.ok || !(metaRes.headers.get('content-type') ?? '').includes('json')) return null;
  const glbRes = await fetch(TEMPLATE_GLB_URL);
  if (!glbRes.ok) throw new Error(`head_template.glb: HTTP ${glbRes.status}`);
  const bytes = await glbRes.arrayBuffer();
  if (new TextDecoder().decode(bytes.slice(0, 4)) !== 'glTF') throw new Error('head_template.glb is not a binary glTF');
  return { bytes, meta: await metaRes.json() };
}
