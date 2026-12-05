// Packs the synthetic "Demo model" into real GLB bytes, so mock mode goes through exactly the same
// path as a backend result: GLB bytes → SHA-256 → GLTFLoader → masks → sliders → export.
import { Mesh, type MeshStandardMaterial } from 'three';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';
import { createDemoHead } from './demoHead';

let cached: Promise<ArrayBuffer> | null = null;

export function createDemoGlb(): Promise<ArrayBuffer> {
  cached ??= (async () => {
    const { geometry, material } = createDemoHead();
    const mesh = new Mesh(geometry, material);
    mesh.name = 'demo_head';
    const out = await new GLTFExporter().parseAsync(mesh, { binary: true });
    geometry.dispose();
    (material as MeshStandardMaterial).map?.dispose();
    material.dispose();
    console.info('[Demo model] Sentetik, asimetrik demo GLB üretildi (gerçek rekonstrüksiyon değil).');
    return out as ArrayBuffer;
  })();
  return cached;
}
