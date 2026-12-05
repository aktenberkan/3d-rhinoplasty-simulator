// Modified-model export in the browser, following geometry/export.py (export_modified_glb):
//  1. reject the export if any triangle flips or collapses (same dot-product rule as Python),
//  2. write current positions + recomputed normals, keep index order, UVs, material and texture,
//  3. reopen the produced bytes and check index, positions and UVs survived unchanged.
import { BufferAttribute, Mesh, type BufferGeometry } from 'three';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { computeSeamlessNormals, seamGroups } from './meshTools';
import { sha256Hex, type ModelSource } from './modelSource';

export class ExportError extends Error {}

/** Count of triangles whose orientation flips or collapses (dot(n_before, n_after) <= 0). */
export function countFlippedFaces(before: ArrayLike<number>, after: ArrayLike<number>, index: ArrayLike<number>): number {
  let bad = 0;
  const n = (p: ArrayLike<number>, a: number, b: number, c: number) => {
    const ux = p[b * 3] - p[a * 3], uy = p[b * 3 + 1] - p[a * 3 + 1], uz = p[b * 3 + 2] - p[a * 3 + 2];
    const vx = p[c * 3] - p[a * 3], vy = p[c * 3 + 1] - p[a * 3 + 1], vz = p[c * 3 + 2] - p[a * 3 + 2];
    return [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
  };
  for (let f = 0; f < index.length; f += 3) {
    const a = index[f], b = index[f + 1], c = index[f + 2];
    const p = n(before, a, b, c);
    const q = n(after, a, b, c);
    if (p[0] * q[0] + p[1] * q[1] + p[2] * q[2] <= 0) bad++;
  }
  return bad;
}

function sameArray(a: ArrayLike<number>, b: ArrayLike<number>) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

async function reopenAndCheck(bytes: ArrayBuffer, expected: BufferGeometry) {
  const gltf = await new GLTFLoader().parseAsync(bytes.slice(0), '');
  let mesh: Mesh | null = null;
  gltf.scene.traverse((o) => {
    if (!mesh && (o as Mesh).isMesh) mesh = o as Mesh;
  });
  if (!mesh) throw new ExportError('Dışa aktarılan GLB yeniden açılamadı (mesh yok).');
  const g = (mesh as Mesh).geometry;
  try {
    if (!g.index || !sameArray(g.index.array, expected.index!.array)) throw new ExportError('Dışa aktarma üçgen sırasını değiştirdi.');
    if (!sameArray(g.attributes.position.array, expected.attributes.position.array)) {
      throw new ExportError('Dışa aktarma vertex konumlarını değiştirdi.');
    }
    const uv = expected.attributes.uv;
    if (uv && (!g.attributes.uv || !sameArray(g.attributes.uv.array, uv.array))) throw new ExportError('Dışa aktarma UV sırasını değiştirdi.');
  } finally {
    g.dispose();
  }
}

/** Modified GLB from the immutable baseline + current deformed positions. */
export async function exportModifiedGlb(source: ModelSource, positions: Float32Array): Promise<{ bytes: ArrayBuffer; sha256: string }> {
  const base = source.geometry;
  const index = base.index!.array;
  const flipped = countFlippedFaces(base.attributes.position.array, positions, index);
  if (flipped > 0) {
    throw new ExportError(`${flipped} üçgen ters dönüyor veya çöküyor; bu değerlerle dışa aktarılamaz. Değeri güvenli aralığa çekin.`);
  }
  const geometry = base.clone();
  try {
    geometry.setAttribute('position', new BufferAttribute(Float32Array.from(positions), 3));
    const baseNormals = base.attributes.normal?.array ?? null;
    computeSeamlessNormals(geometry, seamGroups(base.attributes.position.array, baseNormals));
    // Exporter needs the mesh only: identity transform, same material (texture is embedded).
    const mesh = new Mesh(geometry, source.material);
    mesh.name = 'modified_head';
    const bytes = (await new GLTFExporter().parseAsync(mesh, { binary: true })) as ArrayBuffer;
    await reopenAndCheck(bytes, geometry);
    return { bytes, sha256: await sha256Hex(bytes) };
  } finally {
    geometry.dispose();
  }
}

export function downloadBytes(bytes: ArrayBuffer, name: string, type = 'model/gltf-binary') {
  const url = URL.createObjectURL(new Blob([bytes], { type }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
