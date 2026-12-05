// "Demo model": a SYNTHETIC head generated in code (no third-party asset, no real person, no
// FLAME/FaceVerse data). It is NOT a reconstruction; it only exercises the editor end to end.
//
// Built like a sculpting base mesh: a quad grid of rings around the vertical axis, from the crown
// pole down to an open neck that is closed with a flat cap. Proportions are rough adult averages
// in millimetres; the GLB stores metres (team contract), so DEMO_MM_TO_WORLD = 0.001.
//
// Deliberately asymmetric so a left/right mirror bug shows up in tests:
//   +X (subject's left, team convention): fuller cheek, ear higher and more prominent, teal mark
//   −X (subject's right)                : deeper eye socket, orange mark
// The nose stays mirror-paired so the demo masks pass the same width-pair checks as real ones.

import {
  BufferAttribute,
  BufferGeometry,
  CanvasTexture,
  MeshStandardMaterial,
  SRGBColorSpace,
  Vector3,
  type Material,
} from 'three';
import type { RegionInput } from './deform';

export const DEMO_MM_TO_WORLD = 0.001; // built in mm, stored in metres

// Grid: vertex index = row * (COLS + 1) + column. Column FRONT faces +Z (front centerline),
// 3·FRONT is the back centerline, column c mirrors to 2·FRONT − c across x = 0.
const COLS = 256;
const ROWS = 240;
const FRONT = COLS / 4;
const STRIDE = COLS + 1;
const GRID_VERTS = (ROWS + 1) * STRIDE;
const V_MAX = 0.98; // texture rows; the strip below is the dark cap colour

const Y_TOP = 118;
const Y_BOTTOM = -186;

const g = (dx: number, dy: number, sx: number, sy: number) => Math.exp(-((dx / sx) ** 2 + (dy / sy) ** 2));
const smooth = (e0: number, e1: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
};

/** Catmull-Rom through [y, value] keys given top → bottom; clamps outside. */
function curve(keys: ReadonlyArray<readonly [number, number]>) {
  return (y: number) => {
    if (y >= keys[0][0]) return keys[0][1];
    const last = keys.length - 1;
    if (y <= keys[last][0]) return keys[last][1];
    let i = 0;
    while (keys[i + 1][0] > y) i++;
    const [y1, p1] = keys[i];
    const [y2, p2] = keys[i + 1];
    const p0 = keys[Math.max(0, i - 1)][1];
    const p3 = keys[Math.min(last, i + 2)][1];
    const t = (y1 - y) / (y1 - y2);
    const t2 = t * t;
    const t3 = t2 * t;
    return 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3);
  };
}

// Cross-section half-width W, front depth F, back depth K and centre offset Zc per height (mm).
const W = curve([[40, 75], [22, 74], [5, 72], [-15, 70], [-32, 65], [-50, 58], [-70, 51], [-88, 43], [-104, 38], [-122, 44], [-150, 48], [-170, 59], [-186, 84]]);
const F = curve([[40, 88], [22, 91], [5, 86], [-15, 88], [-32, 88], [-50, 87], [-70, 84], [-92, 81], [-106, 66], [-118, 48], [-128, 42], [-150, 44], [-170, 52], [-186, 64]]);
const K = curve([[40, 96], [22, 98], [5, 98], [-15, 93], [-32, 85], [-50, 72], [-70, 58], [-92, 53], [-108, 53], [-122, 54], [-150, 56], [-170, 67], [-186, 82]]);
const Zc = curve([[-60, 0], [-92, -4], [-122, -12], [-150, -14], [-186, -14]]);
// Nose ridge height and width along its length.
const NOSE_H = curve([[13, 0], [5, 3], [-5, 9], [-15, 16], [-20, 21], [-24, 19.5], [-28, 11], [-31, 3.5], [-34, 0]]);
const NOSE_W = curve([[12, 9], [0, 7], [-12, 8], [-20, 10], [-26, 13], [-32, 14]]);

// The cranium above y = 40 is a superellipse cap (centre y = 8, semi-height 110, exponent 2.6):
// fuller than an ellipse, so the skull stays wide up to the parietal region before rounding off.
const CAP_Y0 = 8;
const CAP_C = 110;
const CAP_P = 2.6;
const capCurve = (y: number) => Math.pow(Math.max(0, 1 - Math.abs((y - CAP_Y0) / CAP_C) ** CAP_P), 1 / CAP_P);
const capScale = (y: number) => (y <= 40 ? 1 : capCurve(y) / capCurve(40));

/** Forward (z) relief of the face at (x, y); `side` = sign of x for the asymmetric details. */
function faceRelief(x: number, y: number) {
  const ax = Math.abs(x);
  const side = Math.sign(x);
  let d = 0;
  d += 4 * g(ax - 28, y - 20, 20, 6); // brow ridge
  d += 2 * g(x, y - 18, 10, 6); // glabella
  d -= (side < 0 ? 13 : 11) * g(ax - 32, y - 4, 15, 10); // eye socket (−X deeper)
  d += 7.5 * g(ax - 32, y - 3, 10.5, 7.5); // eyeball
  d += 1.5 * g(ax - 32, y - 9.5, 11, 2.5); // upper lid fold
  d -= 2 * g(x, y - 10, 8, 5); // nasal root
  d += NOSE_H(y) * Math.exp(-((x / NOSE_W(y)) ** 2)) * (y < 13 && y > -34 ? 1 : 0); // nose ridge and tip
  d += 7 * g(ax - 15, y + 25, 6.5, 6); // alae
  d -= 2 * g(ax - 19.5, y + 22, 2.5, 7); // alar crease
  d += 4 * g(ax - 42, y + 12, 16, 14); // cheekbones
  if (side > 0) d += 3 * g(ax - 45, y + 25, 14, 14); // +X cheek fuller
  d -= 2.5 * g(ax - 24, y + 42, 5, 13); // nasolabial fold
  d -= 1.2 * g(x, y + 38, 5, 5); // philtrum
  d += 4.5 * g(x, y + 45, 21, 4.5); // upper lip
  d += 5 * g(x, y + 54, 18, 5); // lower lip
  d -= 4 * g(x, y + 49.5, 24, 1.4); // mouth line
  d -= 2 * g(ax - 25, y + 50, 4, 4); // mouth corners
  d -= 3 * g(x, y + 66, 18, 5); // mentolabial sulcus
  d += 6 * g(x, y + 84, 16, 11); // chin
  d += 3 * g(x, y + 132, 8, 8); // laryngeal prominence
  return d;
}

/** Outward (|x|) relief of the ear on each side, in the side's (z, y) plane. */
function earRelief(side: number, y: number, z: number) {
  const yc = side > 0 ? 1 : -2; // +X ear sits higher
  const ey = (y - yc) / 31;
  // Narrower toward the lobe, wider at the helix.
  const ez = (z + 13) / (17 * (1 - 0.22 * smooth(0, -1, ey)));
  const r = Math.hypot(ey, ez);
  if (r > 1.3) return 0;
  // Attached at the front, standing off the skull toward the back edge (auricle angle).
  const stand = 0.35 + 0.65 * smooth(1, -1, ez);
  const body = 14 * smooth(1.08, 0.55, r) * stand;
  const rim = 3 * Math.exp(-(((r - 0.82) / 0.1) ** 2)) * stand;
  const concha = 7 * Math.exp(-((ey + 0.12) ** 2 + (ez - 0.15) ** 2) / 0.09);
  return Math.max(0, body + rim - concha) * (side > 0 ? 1.15 : 1);
}

/** Base surface point for ring height y and angle phi (no ear/face relief), in mm. */
function basePoint(y: number, phi: number) {
  const s = capScale(y);
  const sin = Math.sin(phi);
  const x = -Math.cos(phi) * W(Math.min(y, 40)) * s;
  const z = Zc(y) + sin * (sin >= 0 ? F(Math.min(y, 40)) : K(Math.min(y, 40))) * s;
  return [x, z] as const;
}

/** Rows spaced by arc length along the front, back and side profiles, so quads stay even. */
function rowHeights(): number[] {
  const N = 4000;
  const ys: number[] = [];
  const len: number[] = [0];
  const prof = (y: number) => {
    const [, zf] = basePoint(y, Math.PI / 2);
    const [, zb] = basePoint(y, -Math.PI / 2);
    const [xs] = basePoint(y, Math.PI);
    return [zf + (y < 40 ? faceRelief(0, y) : 0), zb, xs];
  };
  let prev = prof(Y_TOP);
  ys.push(Y_TOP);
  for (let i = 1; i <= N; i++) {
    const y = Y_TOP + ((Y_BOTTOM - Y_TOP) * i) / N;
    const p = prof(y);
    const dy = (Y_TOP - Y_BOTTOM) / N;
    const ds = Math.max(...p.map((v, k) => Math.hypot(dy, v - prev[k])));
    len.push(len[i - 1] + ds);
    ys.push(y);
    prev = p;
  }
  const total = len[N];
  const out: number[] = [];
  let j = 0;
  for (let r = 0; r <= ROWS; r++) {
    const target = (total * r) / ROWS;
    while (j < N && len[j + 1] < target) j++;
    const t = len[j + 1] === len[j] ? 0 : (target - len[j]) / (len[j + 1] - len[j]);
    out.push(ys[j] + (ys[Math.min(N, j + 1)] - ys[j]) * t);
  }
  out[0] = Y_TOP;
  out[ROWS] = Y_BOTTOM;
  return out;
}

/** Geometry only (no canvas texture), also used by the head checks in Node. */
export function buildGeometry(): BufferGeometry {
  const heights = rowHeights();
  const pos = new Float32Array((GRID_VERTS + STRIDE + 1) * 3);
  const uv = new Float32Array((GRID_VERTS + STRIDE + 1) * 2);
  for (let r = 0; r <= ROWS; r++) {
    const y = heights[r];
    for (let c = 0; c <= COLS; c++) {
      const i = r * STRIDE + c;
      const phi = (2 * Math.PI * c) / COLS;
      let [x, z] = basePoint(y, phi);
      if (r === 0) x = z = 0; // crown pole
      const front = smooth(0.2, 0.6, Math.sin(phi));
      z += faceRelief(x, y) * front;
      const sideness = smooth(0.8, 0.93, Math.abs(Math.cos(phi)));
      if (sideness > 0) x += Math.sign(x) * earRelief(Math.sign(x), y, z) * sideness;
      if (c === FRONT || c === 3 * FRONT) x = 0; // exact centerline
      pos.set([x / 1000, y / 1000, z / 1000], i * 3);
      uv.set([c / COLS, 1 - (r / ROWS) * V_MAX], i * 2);
    }
  }
  // Flat cap under the neck: duplicated bottom ring (own normals) + centre vertex.
  const capStart = GRID_VERTS;
  let cx = 0;
  let cz = 0;
  for (let c = 0; c <= COLS; c++) {
    const src = (ROWS * STRIDE + c) * 3;
    pos.set(pos.subarray(src, src + 3), (capStart + c) * 3);
    uv.set([0.5, 0.004], (capStart + c) * 2);
    if (c < COLS) {
      cx += pos[src] / COLS;
      cz += pos[src + 2] / COLS;
    }
  }
  const centre = capStart + STRIDE;
  pos.set([cx, Y_BOTTOM / 1000, cz], centre * 3);
  uv.set([0.5, 0.004], centre * 2);

  const index: number[] = [];
  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) {
      const a = r * STRIDE + c + 1;
      const b = r * STRIDE + c;
      const cc = (r + 1) * STRIDE + c;
      const d = (r + 1) * STRIDE + c + 1;
      if (r !== 0) index.push(a, b, d);
      index.push(b, cc, d);
    }
  }
  for (let c = 0; c < COLS; c++) index.push(capStart + c, centre, capStart + c + 1);

  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(pos, 3));
  geometry.setAttribute('uv', new BufferAttribute(uv, 2));
  geometry.setIndex(index);
  geometry.computeVertexNormals();
  smoothSeams(geometry);
  return geometry;
}

/** The UV seam (column 0 = column COLS) and the crown pole share positions; share their normals too. */
function smoothSeams(geometry: BufferGeometry) {
  const n = geometry.attributes.normal as BufferAttribute;
  const v = new Vector3();
  for (let r = 1; r <= ROWS; r++) {
    const a = r * STRIDE;
    const b = a + COLS;
    v.set(n.getX(a) + n.getX(b), n.getY(a) + n.getY(b), n.getZ(a) + n.getZ(b)).normalize();
    n.setXYZ(a, v.x, v.y, v.z);
    n.setXYZ(b, v.x, v.y, v.z);
  }
  for (let c = 0; c <= COLS; c++) n.setXYZ(c, 0, 1, 0);
  for (let c = 0; c <= COLS + 1; c++) n.setXYZ(GRID_VERTS + c, 0, -1, 0);
}

/** UV of the grid vertex nearest to face point (x, y) in mm, searching the front half. */
function uvNear(geometry: BufferGeometry, x: number, y: number): [number, number] {
  const p = geometry.attributes.position.array as Float32Array;
  const t = geometry.attributes.uv.array as Float32Array;
  let best = 0;
  let bestD = Infinity;
  for (let r = 1; r <= ROWS; r++) {
    for (let c = FRONT - 50; c <= FRONT + 50; c++) {
      const i = r * STRIDE + c;
      const d = (p[i * 3] * 1000 - x) ** 2 + (p[i * 3 + 1] * 1000 - y) ** 2;
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
  }
  return [t[best * 2], t[best * 2 + 1]];
}

/** Painted skin atlas in the grid's UV layout (canvas row 0 = crown, as flipY maps uv.y = 1 there). */
function createDemoTexture(geometry: BufferGeometry): CanvasTexture {
  const S = 1024; // PNG encoding time in GLTFExporter grows with size; 1024 ≈ 2 px/mm on the face
  const canvas = document.createElement('canvas');
  canvas.width = S;
  canvas.height = S;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createLinearGradient(0, 0, 0, S);
  grad.addColorStop(0, '#C9A48C');
  grad.addColorStop(0.35, '#DDB79E');
  grad.addColorStop(0.55, '#E2BEA6');
  grad.addColorStop(0.9, '#D2AC93');
  grad.addColorStop(V_MAX, '#CDA78E');
  grad.addColorStop(V_MAX + 0.001, '#3A3532'); // cap
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, S, S);

  const at = (x: number, y: number) => {
    const [u, v] = uvNear(geometry, x, y);
    return [u * S, (1 - v) * S] as const;
  };
  // Pixels per mm around the face, for sizing strokes.
  const [ax0, ay0] = at(0, 0);
  const [ax1] = at(10, 0);
  const [, ay1] = at(0, -10);
  const px = Math.abs(ax1 - ax0) / 10;
  const py = Math.abs(ay1 - ay0) / 10;
  const ellipse = (x: number, y: number, rx: number, ry: number, fill: string | CanvasGradient, rot = 0) => {
    const [cx, cy] = at(x, y);
    ctx.fillStyle = fill;
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx * px, ry * py, rot, 0, Math.PI * 2);
    ctx.fill();
  };
  const soft = (x: number, y: number, r: number, color: string) => {
    const [cx, cy] = at(x, y);
    const gr = ctx.createRadialGradient(cx, cy, 0, cx, cy, r * px);
    gr.addColorStop(0, color);
    gr.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = gr;
    ctx.fillRect(cx - r * px, cy - r * py * 2, r * px * 2, r * py * 4);
  };

  for (const s of [-1, 1]) {
    soft(s * 42, -18, 16, 'rgba(214,120,110,0.18)'); // cheek blush
    soft(s * 32, 4, 13, 'rgba(110,70,60,0.22)'); // socket shading
    ellipse(s * 32, 3, 9.5, 4.2, '#F2ECE6'); // sclera
    ellipse(s * 31, 3, 4.6, 4.2, '#5B7A86'); // iris
    ellipse(s * 31, 3, 2.1, 2.1, '#1E1A18'); // pupil
    ellipse(s * 32, 7.2, 10, 1.1, '#3A2A22'); // upper lash line
    ellipse(s * 31, 21, 17, 2.6, '#5A4334', s * -0.08); // brow
    ellipse(s * 7, -31, 3.4, 1.8, '#6E4A40'); // nostril
  }
  ellipse(0, -45, 20, 3.6, 'rgba(180,110,100,0.75)'); // upper lip
  ellipse(0, -54, 17, 4.2, 'rgba(190,120,108,0.7)'); // lower lip
  ellipse(0, -49.6, 23, 0.8, '#7C4C45'); // mouth line

  const label = (x: number, y: number, text: string, color: string) => {
    ellipse(x, y, 3.5, 3.5, color);
    const [cx, cy] = at(x, y);
    ctx.font = `bold ${Math.round(5 * px)}px sans-serif`;
    ctx.fillStyle = color;
    ctx.textAlign = 'center';
    ctx.fillText(text, cx, cy + 10 * py);
  };
  label(52, -40, 'SOL +X', '#0F8A8C');
  label(-52, -40, 'SAĞ −X', '#D9731A');

  const tex = new CanvasTexture(canvas);
  tex.colorSpace = SRGBColorSpace;
  return tex;
}

export function createDemoHead(): { geometry: BufferGeometry; material: Material } {
  const geometry = buildGeometry();
  const material = new MeshStandardMaterial({ map: createDemoTexture(geometry), roughness: 0.82, metalness: 0 });
  material.name = 'demo_skin';
  return { geometry, material };
}

/** Python smooth_falloff: 1 inside rInner, smoothstep down to 0 at rOuter. */
function falloff(d: number, rInner: number, rOuter: number) {
  const t = Math.min(1, Math.max(0, (rOuter - d) / (rOuter - rInner)));
  return t * t * (3 - 2 * t);
}

/**
 * MOCK nose masks for the demo head, so the slider → mesh path can be tried without a backend.
 * Real masks come from Person 3 (nose_regions.json + nose_regions.npz); these are hand-placed
 * blobs on a made-up head, not anatomy. Pairs come from the grid's exact mirror columns.
 * Distances in mm; positions are in metres.
 */
export function createDemoRegions(positions: ArrayLike<number>): RegionInput {
  const n = positions.length / 3;
  const w = {
    dorsal_hump: new Float64Array(n),
    tip: new Float64Array(n),
    alar_left: new Float64Array(n),
    alar_right: new Float64Array(n),
    bridge: new Float64Array(n),
  };
  const mm = (i: number, k: number) => positions[i * 3 + k] * 1000;
  const set = (i: number, src: number, col: number, side: 0 | 1 | -1) => {
    if (Math.sin((2 * Math.PI * col) / COLS) < 0.5) return; // front of the face only
    const x = Math.abs(mm(src, 0));
    const y = mm(src, 1);
    w.tip[i] = falloff(Math.hypot(x, y + 21), 3.5, 9.5);
    w.bridge[i] = falloff(Math.hypot(x, y), 3, 8);
    w.dorsal_hump[i] = falloff(x, 2, 7) * falloff(Math.abs(y + 6), 6, 14);
    const alar = falloff(Math.hypot(x - 17, y + 27), 2, 6);
    if (side === 1) w.alar_left[i] = alar;
    if (side === -1) w.alar_right[i] = alar;
  };

  const pairs: Array<[number, number]> = [];
  let pivot = -1; // subnasale stand-in: front centerline vertex nearest y = −31.5 mm
  for (let row = 1; row <= ROWS; row++) {
    const centre = row * STRIDE + FRONT;
    set(centre, centre, FRONT, 0);
    if (pivot < 0 || Math.abs(mm(centre, 1) + 31.5) < Math.abs(mm(pivot, 1) + 31.5)) pivot = centre;
    for (let c = FRONT + 1; c <= 2 * FRONT; c++) {
      const plus = row * STRIDE + c; // +X
      const minus = row * STRIDE + (2 * FRONT - c); // mirrored −X
      // Same source vertex for both sides so paired weights are identical.
      set(plus, plus, c, 1);
      set(minus, plus, c, -1);
      pairs.push([plus, minus]);
    }
  }
  return {
    weights: w,
    pivot: [positions[pivot * 3], positions[pivot * 3 + 1], positions[pivot * 3 + 2]],
    centerlineX: 0,
    widthPairs: pairs,
  };
}
