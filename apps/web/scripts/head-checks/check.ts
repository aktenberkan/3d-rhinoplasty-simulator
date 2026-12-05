// Acceptance checks for the head mesh + nose tools (npm run check:head).
// Runs on the synthetic demo head always, and on public/models/head_template.glb when installed.
// Uses the Python-parity deformation (src/three/deform.ts), so these are properties of the shipped path.
import { existsSync, readFileSync } from 'node:fs';
import { applyNoseModificationsWithReport, bindRegionMasks, MASK_NAMES, type NoseParams, type RegionMasks } from '../../src/three/deform.ts';
import { buildGeometry, createDemoRegions, DEMO_MM_TO_WORLD } from '../../src/three/demoHead.ts';
import { nasolabialAngle, templateRegionInput, validateTemplateMeta, type Landmark } from '../../src/three/headTemplate.ts';

const ZERO: NoseParams = { dorsal_hump_mm: 0, tip_projection_mm: 0, tip_rotation_deg: 0, tip_width_mm: 0, alar_width_mm: 0, bridge_width_mm: 0 };
// Symmetric request inside every tool's range (technical plan limits).
const MIXED: NoseParams = { dorsal_hump_mm: -1.8, tip_projection_mm: 1, tip_rotation_deg: 6, tip_width_mm: -1, alar_width_mm: -1, bridge_width_mm: -0.5 };

let failed = 0;
let passed = 0;
const check = (ok: boolean, label: string, detail = '') => {
  ok ? passed++ : failed++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? '  ' + detail : ''}`);
};

interface Subject {
  name: string;
  positions: Float32Array;
  index: ArrayLike<number>;
  masks: RegionMasks;
  mm: number;
  /** [i, mirror(i)] for every vertex that has a distinct mirror. */
  mirror: Array<[number, number]>;
  landmarks: { rhinion: number; subnasale: Landmark; columella: Landmark; stomion: Landmark };
}

function run(s: Subject) {
  const { positions: base, index, masks, mm } = s;
  const n = base.length / 3;
  const apply = (p: NoseParams) => applyNoseModificationsWithReport(base, masks, p, mm).positions;
  console.log(`\n== ${s.name}: ${n} vertices, ${index.length / 3} triangles`);

  // 1. All sliders at zero → bit-identical vertices.
  const zero = apply(ZERO);
  check(zero.every((v, i) => Object.is(v, base[i])), 'zero sliders: vertices bit-identical');

  // 2. Mirror symmetry of the displacement (x flips, y/z equal), in metres.
  const out = apply(MIXED);
  let symErr = 0;
  for (const [i, j] of s.mirror) {
    const d = (k: number, a: number) => out[a * 3 + k] - base[a * 3 + k];
    symErr = Math.max(symErr, Math.abs(d(0, i) + d(0, j)), Math.abs(d(1, i) - d(1, j)), Math.abs(d(2, i) - d(2, j)));
  }
  check(symErr < 1e-6, 'left/right displacement mirrored', `max error ${symErr.toExponential(2)} m`);

  // 3. Vertices outside every mask do not move at all.
  let moved = 0;
  let outside = 0;
  for (let i = 0; i < n; i++) {
    if (MASK_NAMES.some((k) => masks.weights[k][i] > 0)) continue;
    outside++;
    if (out[i * 3] !== base[i * 3] || out[i * 3 + 1] !== base[i * 3 + 1] || out[i * 3 + 2] !== base[i * 3 + 2]) moved++;
  }
  check(moved === 0, 'vertices outside the masks unchanged', `${moved} of ${outside} moved`);

  // 4. Dorsal hump −1.8 mm → rhinion moves 1.8 ± 0.1 mm.
  const hump = apply({ ...ZERO, dorsal_hump_mm: -1.8 });
  const r = s.landmarks.rhinion * 3;
  const dist = Math.hypot(hump[r] - base[r], hump[r + 1] - base[r + 1], hump[r + 2] - base[r + 2]) / mm;
  check(Math.abs(dist - 1.8) <= 0.1, 'dorsal hump −1.8 mm moves rhinion 1.8 ± 0.1 mm', `${dist.toFixed(3)} mm`);

  // 5. Tip rotation +6° → nasolabial angle changes 6 ± 0.5°.
  const rot = apply({ ...ZERO, tip_rotation_deg: 6 });
  const before = nasolabialAngle(base, s.landmarks);
  const after = nasolabialAngle(rot, s.landmarks);
  check(Math.abs(Math.abs(after - before) - 6) <= 0.5, 'tip rotation +6° changes nasolabial angle 6 ± 0.5°', `${before.toFixed(2)}° → ${after.toFixed(2)}°`);
}

// ---- Demo head (synthetic). Landmarks here are stand-ins picked from its mock masks. ----
{
  const g = buildGeometry();
  const positions = Float32Array.from(g.attributes.position.array as ArrayLike<number>);
  const index = g.index!.array;
  const input = createDemoRegions(positions);
  const masks = bindRegionMasks(positions, input, index);
  const n = positions.length / 3;
  const at = (i: number): Landmark => ({ index: i, position: [positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]] });
  const centre = (i: number) => positions[i * 3] === 0 && positions[i * 3 + 2] > 0;
  let rhinion = -1;
  let subnasale = -1;
  let columella = -1;
  for (let i = 0; i < n; i++) {
    if (!centre(i)) continue;
    if (rhinion < 0 || masks.weights.dorsal_hump[i] > masks.weights.dorsal_hump[rhinion]) rhinion = i;
    const p = input.pivot;
    if (positions[i * 3 + 1] === p[1] && positions[i * 3 + 2] === p[2]) subnasale = i;
    // Columella stand-in: lowest centerline vertex still fully inside the tip mask.
    if (masks.weights.tip[i] === 1 && (columella < 0 || positions[i * 3 + 1] < positions[columella * 3 + 1])) columella = i;
  }
  // Upper-lip stand-in: centerline vertex ~15 mm below subnasale (outside the tip mask).
  let stomion = -1;
  const target = positions[subnasale * 3 + 1] - 15 * DEMO_MM_TO_WORLD;
  for (let i = 0; i < n; i++) {
    if (centre(i) && (stomion < 0 || Math.abs(positions[i * 3 + 1] - target) < Math.abs(positions[stomion * 3 + 1] - target))) stomion = i;
  }
  const mirror = (input.widthPairs ?? []).map(([a, b]) => [a, b] as [number, number]);
  run({
    name: 'Demo head (synthetic, stand-in landmarks)',
    positions,
    index,
    masks,
    mm: DEMO_MM_TO_WORLD,
    mirror,
    landmarks: { rhinion, subnasale: at(subnasale), columella: at(columella), stomion: at(stomion) },
  });
}

// ---- Head template (when installed). ----
const glbPath = new URL('../../public/models/head_template.glb', import.meta.url);
const metaPath = new URL('../../public/models/head_template.meta.json', import.meta.url);
if (!existsSync(glbPath) || !existsSync(metaPath)) {
  console.log('\nSKIP  head template not installed (public/models/head_template.glb + .meta.json)');
} else {
  const mesh = readGlbMesh(readFileSync(glbPath));
  if (!mesh) {
    console.log('\nSKIP  head template is compressed (meshopt/draco); checks read uncompressed GLB only');
  } else {
    const meta = validateTemplateMeta(JSON.parse(readFileSync(metaPath, 'utf8')), mesh.positions);
    const masks = bindRegionMasks(mesh.positions, templateRegionInput(meta, mesh.positions), mesh.index);
    const mirror = meta.symmetry_map.map((j, i) => [i, j] as [number, number]).filter(([i, j]) => i < j);
    run({
      name: 'Head template',
      positions: mesh.positions,
      index: mesh.index,
      masks,
      mm: meta.mm_to_world,
      mirror,
      landmarks: { rhinion: meta.landmarks.rhinion.index, subnasale: meta.landmarks.subnasale, columella: meta.landmarks.columella, stomion: meta.landmarks.stomion },
    });
  }
}

/** POSITION + indices of the single primitive of an uncompressed GLB; null when compressed. */
function readGlbMesh(buf: Buffer): { positions: Float32Array; index: Uint32Array } | null {
  const jsonLen = buf.readUInt32LE(12);
  const json = JSON.parse(buf.subarray(20, 20 + jsonLen).toString('utf8'));
  const used: string[] = json.extensionsUsed ?? [];
  if (used.some((e) => e.includes('meshopt') || e.includes('draco'))) return null;
  const binStart = 20 + jsonLen + 8;
  const prim = json.meshes[0].primitives[0];
  const read = (accIndex: number) => {
    const acc = json.accessors[accIndex];
    const view = json.bufferViews[acc.bufferView];
    const comps = { SCALAR: 1, VEC3: 3 }[acc.type as 'SCALAR' | 'VEC3'];
    const Type = { 5126: Float32Array, 5125: Uint32Array, 5123: Uint16Array }[acc.componentType as 5126 | 5125 | 5123];
    const start = binStart + (view.byteOffset ?? 0) + (acc.byteOffset ?? 0);
    const stride = view.byteStride ?? comps * Type.BYTES_PER_ELEMENT;
    const out = new Type(acc.count * comps);
    for (let i = 0; i < acc.count; i++) {
      for (let c = 0; c < comps; c++) {
        const o = start + i * stride + c * Type.BYTES_PER_ELEMENT;
        out[i * comps + c] = Type === Float32Array ? buf.readFloatLE(o) : Type === Uint32Array ? buf.readUInt32LE(o) : buf.readUInt16LE(o);
      }
    }
    return out;
  };
  return { positions: read(prim.attributes.POSITION) as Float32Array, index: Uint32Array.from(read(prim.indices)) };
}

console.log(failed ? `\n${failed} check(s) failed, ${passed} passed` : `\nAll ${passed} head checks passed`);
process.exit(failed ? 1 : 0);
