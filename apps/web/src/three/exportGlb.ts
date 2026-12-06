// Independent export gate remains in place after deformation safety, as in geometry/export.py.
import { ClampToEdgeWrapping, LinearFilter, Matrix4, Mesh, SRGBColorSpace, TextureLoader, type BufferGeometry, type Material, type MeshStandardMaterial, type Texture } from 'three';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { validateMesh } from './deform';
import { assertSelfContainedGlb } from './glbContainer';
import { seamGroups, updateEditedGeometry } from './meshTools';
import { sha256Hex, type ModelSource } from './modelSource';

export class ExportError extends Error {}

/** Nonfinite normals/dots are unsafe too; NaN must not bypass dot <= 0. */
export function countFlippedFaces(before: ArrayLike<number>, after: ArrayLike<number>, index: ArrayLike<number>): number {
  validateMesh(before, index);
  validateMesh(after, index);
  if (before.length !== after.length) throw new ExportError('Vertex sayısı değişti.');
  let bad = 0;
  const normal = (p: ArrayLike<number>, a: number, b: number, c: number) => {
    const ux = p[b * 3] - p[a * 3], uy = p[b * 3 + 1] - p[a * 3 + 1], uz = p[b * 3 + 2] - p[a * 3 + 2];
    const vx = p[c * 3] - p[a * 3], vy = p[c * 3 + 1] - p[a * 3 + 1], vz = p[c * 3 + 2] - p[a * 3 + 2];
    return [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
  };
  for (let f = 0; f < index.length; f += 3) {
    const a = index[f], b = index[f + 1], c = index[f + 2];
    const p = normal(before, a, b, c), q = normal(after, a, b, c);
    const dot = p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
    if (!Number.isFinite(dot) || dot <= 0) bad++;
  }
  return bad;
}
const sameArray = (a: ArrayLike<number>, b: ArrayLike<number>) => a.length === b.length && Array.from(a).every((v, i) => v === b[i]);
function singleMaterial(material: Material | Material[]): Material {
  if (Array.isArray(material)) {
    if (material.length !== 1) throw new ExportError('Tek material/primitive gerekli.');
    return material[0];
  }
  return material;
}
function checkNormals(g: BufferGeometry) {
  const normals = g.attributes.normal;
  if (!normals || normals.count !== g.attributes.position.count) throw new ExportError('Geçerli vertex normalleri gerekli.');
  for (let i = 0; i < normals.count; i++) {
    const x = normals.getX(i), y = normals.getY(i), z = normals.getZ(i);
    if (![x, y, z].every(Number.isFinite) || x * x + y * y + z * z === 0) throw new ExportError('Sıfır veya geçersiz normal.');
  }
}

async function materialSignature(material: Material): Promise<string> {
  const value = material as unknown as Record<string, unknown>;
  const fields: Record<string, unknown> = {};
  for (const key of ['type', 'metalness', 'roughness', 'opacity', 'transparent', 'alphaTest', 'side']) fields[key] = value[key];
  for (const key of ['color', 'emissive']) {
    const color = value[key] as { toArray?(): number[] } | undefined;
    if (color?.toArray) fields[key] = color.toArray();
  }
  for (const key of ['map', 'emissiveMap', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap']) {
    const texture = value[key] as Texture | null | undefined;
    if (!texture) { fields[key] = null; continue; }
    const image = texture.image as CanvasImageSource & { width: number; height: number };
    if (!image || !image.width || !image.height) throw new ExportError('Texture pikselleri doğrulanamıyor.');
    const canvas = document.createElement('canvas');
    canvas.width = image.width; canvas.height = image.height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new ExportError('Texture doğrulaması için canvas gerekli.');
    if (texture.flipY) { ctx.translate(0, canvas.height); ctx.scale(1, -1); }
    ctx.drawImage(image, 0, 0);
    const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    fields[key] = { width: canvas.width, height: canvas.height,
      sha256: await sha256Hex(pixels.slice().buffer), colorSpace: texture.colorSpace,
      minFilter: texture.minFilter, magFilter: texture.magFilter, wrapS: texture.wrapS, wrapT: texture.wrapT };
  }
  return JSON.stringify(fields);
}

async function reopenAndCheck(bytes: ArrayBuffer, expected: BufferGeometry, baseline: BufferGeometry, material: Material) {
  assertSelfContainedGlb(bytes);
  const gltf = await new GLTFLoader().parseAsync(bytes.slice(0), '');
  const meshes: Mesh[] = [];
  gltf.scene.updateMatrixWorld(true);
  gltf.scene.traverse((o) => { if ((o as Mesh).isMesh) meshes.push(o as Mesh); });
  try {
    if (meshes.length !== 1) throw new ExportError('Dışa aktarılan GLB tek mesh içermeli.');
    const mesh = meshes[0], g = mesh.geometry;
    if (!mesh.matrixWorld.equals(new Matrix4())) throw new ExportError('Dışa aktarma baseline dönüşümünü değiştirdi.');
    if (!g.index || !sameArray(g.index.array, expected.index!.array)) throw new ExportError('Dışa aktarma üçgen sırasını değiştirdi.');
    if (!sameArray(g.attributes.position.array, expected.attributes.position.array)) throw new ExportError('Dışa aktarma vertex konumlarını değiştirdi.');
    const uv = expected.attributes.uv;
    if (uv && (!g.attributes.uv || !sameArray(g.attributes.uv.array, uv.array))) throw new ExportError('Dışa aktarma UV sırasını değiştirdi.');
    if (countFlippedFaces(baseline.attributes.position.array, g.attributes.position.array, g.index.array)) throw new ExportError('GLB yeniden açılınca yüz yönü bozuldu.');
    checkNormals(g);
    if (await materialSignature(singleMaterial(mesh.material)) !== await materialSignature(material)) throw new ExportError('Dışa aktarma texture veya material özelliklerini değiştirdi.');
  } finally {
    for (const mesh of meshes) {
      mesh.geometry.dispose();
      for (const m of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
        for (const v of Object.values(m)) if (v && (v as Texture).isTexture) (v as Texture).dispose();
        m.dispose();
      }
    }
  }
}

/** Immutable baseline + current safe positions; no global self-intersection guarantee. */
export async function exportModifiedGlb(source: ModelSource, positions: Float32Array, textureUrl?: string): Promise<{ bytes: ArrayBuffer; sha256: string }> {
  const base = source.geometry;
  if (!base.index || !(positions instanceof Float32Array)) throw new ExportError('İndeksli mesh ve Float32 konumları gerekli.');
  if (base.attributes.position.itemSize !== 3 || positions.length !== base.attributes.position.array.length) throw new ExportError('Vertex sayısı veya biçimi değişti.');
  const index = base.index.array;
  if (countFlippedFaces(base.attributes.position.array, positions, index)) throw new ExportError('Üçgen ters dönüyor veya çöküyor; dışa aktarılamaz.');
  const geometry = base.clone();
  let overrideTexture: Texture | undefined;
  let overrideMaterial: Material | undefined;
  try {
    const baseline = base.attributes.position.array;
    const baselineNormals = base.attributes.normal?.array ?? null;
    updateEditedGeometry(geometry, baseline, baselineNormals, positions, seamGroups(baseline, baselineNormals));
    checkNormals(geometry);
    let material = singleMaterial(source.material);
    if (textureUrl) {
      overrideTexture = await new TextureLoader().loadAsync(textureUrl);
      overrideTexture.flipY = false;
      overrideTexture.colorSpace = SRGBColorSpace;
      overrideTexture.minFilter = LinearFilter;
      overrideTexture.magFilter = LinearFilter;
      overrideTexture.generateMipmaps = false;
      overrideTexture.wrapS = overrideTexture.wrapT = ClampToEdgeWrapping;
      overrideMaterial = material.clone();
      (overrideMaterial as MeshStandardMaterial).map = overrideTexture;
      material = overrideMaterial;
    }
    const mesh = new Mesh(geometry, material); mesh.name = 'modified_head';
    const bytes = await new GLTFExporter().parseAsync(mesh, { binary: true }) as ArrayBuffer;
    await reopenAndCheck(bytes, geometry, base, material);
    return { bytes, sha256: await sha256Hex(bytes) };
  } finally { geometry.dispose(); overrideTexture?.dispose(); overrideMaterial?.dispose(); }
}

export function downloadBytes(bytes: ArrayBuffer, name: string, type = 'model/gltf-binary') {
  const url = URL.createObjectURL(new Blob([bytes], { type }));
  const a = document.createElement('a'); a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
