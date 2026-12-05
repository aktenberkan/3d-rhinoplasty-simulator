// Small mesh helpers for the editor: seam-aware normals and a quad-style wireframe.
import { BufferAttribute, BufferGeometry, type TypedArray } from 'three';

/**
 * Groups of vertices that are the same surface point split for UVs (same position, similar
 * original normal). Hard edges (normals > 60° apart, e.g. the neck cap rim) stay split.
 */
export function seamGroups(positions: ArrayLike<number>, normals: ArrayLike<number> | null): Uint32Array[] {
  const byPos = new Map<string, number[]>();
  for (let i = 0; i < positions.length / 3; i++) {
    const key = `${positions[i * 3]},${positions[i * 3 + 1]},${positions[i * 3 + 2]}`;
    const list = byPos.get(key);
    if (list) list.push(i);
    else byPos.set(key, [i]);
  }
  const groups: Uint32Array[] = [];
  for (const list of byPos.values()) {
    if (list.length < 2) continue;
    if (!normals) {
      groups.push(Uint32Array.from(list));
      continue;
    }
    // Split by normal direction so intentional hard edges survive.
    const pending = [...list];
    while (pending.length) {
      const seed = pending.shift()!;
      const group = [seed];
      for (let k = pending.length - 1; k >= 0; k--) {
        const j = pending[k];
        const dot = normals[seed * 3] * normals[j * 3] + normals[seed * 3 + 1] * normals[j * 3 + 1] + normals[seed * 3 + 2] * normals[j * 3 + 2];
        if (dot > 0.5) group.push(...pending.splice(k, 1));
      }
      if (group.length > 1) groups.push(Uint32Array.from(group));
    }
  }
  return groups;
}

/** computeVertexNormals, then give every vertex of a seam group the same averaged normal. */
export function computeSeamlessNormals(geometry: BufferGeometry, groups: Uint32Array[]) {
  geometry.computeVertexNormals();
  const n = geometry.attributes.normal.array as TypedArray;
  for (const g of groups) {
    let x = 0;
    let y = 0;
    let z = 0;
    for (const i of g) {
      x += n[i * 3];
      y += n[i * 3 + 1];
      z += n[i * 3 + 2];
    }
    const len = Math.hypot(x, y, z) || 1;
    for (const i of g) {
      n[i * 3] = x / len;
      n[i * 3 + 1] = y / len;
      n[i * 3 + 2] = z / len;
    }
  }
  geometry.attributes.normal.needsUpdate = true;
}

/** Preserve file normals for zero edits/reset; recompute seam normals only for changed geometry. */
export function updateEditedGeometry(
  geometry: BufferGeometry,
  baseline: ArrayLike<number>,
  baselineNormals: ArrayLike<number> | null,
  after: Float32Array | null,
  groups: Uint32Array[],
): void {
  const target = geometry.attributes.position;
  const positions = after ?? baseline;
  if (positions.length !== baseline.length || target.array.length !== baseline.length) throw new Error('Edited position count mismatch');
  (target.array as Float32Array).set(positions);
  target.needsUpdate = true;
  let unchanged = true;
  if (after) for (let i = 0; i < baseline.length; i++) {
    if (baseline[i] !== after[i]) { unchanged = false; break; }
  }
  if (unchanged && baselineNormals) {
    geometry.setAttribute('normal', new BufferAttribute(Float32Array.from(baselineNormals), 3));
  } else {
    computeSeamlessNormals(geometry, groups);
  }
  geometry.computeBoundingSphere();
}

/**
 * Edge list for a clean wireframe: drops each quad's diagonal (an edge that is the longest side
 * of both triangles it belongs to). On a triangle-only mesh this keeps most edges.
 */
export function quadEdgeIndex(index: ArrayLike<number>, positions: ArrayLike<number>): BufferAttribute {
  const len2 = (a: number, b: number) =>
    (positions[a * 3] - positions[b * 3]) ** 2 + (positions[a * 3 + 1] - positions[b * 3 + 1]) ** 2 + (positions[a * 3 + 2] - positions[b * 3 + 2]) ** 2;
  const seen = new Map<number, { a: number; b: number; uses: number; longest: number }>();
  const nVerts = positions.length / 3;
  for (let f = 0; f < index.length; f += 3) {
    const v = [index[f], index[f + 1], index[f + 2]];
    const edges = [[v[0], v[1]], [v[1], v[2]], [v[2], v[0]]];
    const lens = edges.map(([a, b]) => len2(a, b));
    const longest = lens.indexOf(Math.max(...lens));
    edges.forEach(([a, b], k) => {
      const lo = Math.min(a, b);
      const hi = Math.max(a, b);
      const key = lo * nVerts + hi;
      const e = seen.get(key) ?? { a: lo, b: hi, uses: 0, longest: 0 };
      e.uses++;
      if (k === longest) e.longest++;
      seen.set(key, e);
    });
  }
  const out: number[] = [];
  for (const e of seen.values()) {
    if (e.uses === 2 && e.longest === 2) continue; // quad diagonal
    if (len2(e.a, e.b) === 0) continue; // collapsed (pole)
    out.push(e.a, e.b);
  }
  return new BufferAttribute(nVerts > 65535 ? Uint32Array.from(out) : Uint16Array.from(out), 1);
}
