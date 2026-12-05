// One loading path for every model: immutable GLB bytes → SHA-256 → GLTFLoader.parse.
// The bytes are kept untouched for "Orijinal modeli indir"; the parsed geometry is never mutated
// (the editor works on a copy of its position attribute).
import { useEffect, useState } from 'react';
import { Matrix4, type BufferGeometry, type Material, type Mesh } from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { API_MODE, fileUrl } from '../api/client';
import type { ReconstructionResult } from '../types/contracts';
import { createDemoGlb } from './demoGlb';
import { assertSelfContainedGlb } from './glbContainer';
import { validateMesh } from './deform';

export interface ModelSource {
  kind: 'demo' | 'api';
  /** Unmodified GLB as received/generated. Never written to. */
  bytes: ArrayBuffer;
  sha256: string;
  fileName: string;
  geometry: BufferGeometry;
  material: Material | Material[];
}

export type ModelState =
  | { status: 'loading' }
  | { status: 'error'; message: string }
  | { status: 'ready'; source: ModelSource };

export async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
  const d = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(d), (b) => b.toString(16).padStart(2, '0')).join('');
}

/** Contract (docs/ai-backend-handoff.md): one indexed editable primitive, identity node transform. */
export async function parseGlb(bytes: ArrayBuffer, kind: ModelSource['kind'], fileName: string): Promise<ModelSource> {
  assertSelfContainedGlb(bytes);
  const [sha256, gltf] = await Promise.all([sha256Hex(bytes), new GLTFLoader().parseAsync(bytes.slice(0), '')]);
  const meshes: Mesh[] = [];
  gltf.scene.updateMatrixWorld(true);
  gltf.scene.traverse((o) => {
    if ((o as Mesh).isMesh) meshes.push(o as Mesh);
  });
  if (meshes.length !== 1) {
    throw new Error(`GLB tek düzenlenebilir primitive içermeli; ${meshes.length} mesh bulundu. Diğerleri atlanmaz, model reddedildi.`);
  }
  const mesh = meshes[0];
  if (!mesh.matrixWorld.equals(new Matrix4())) {
    throw new Error('GLB düğüm dönüşümü kimlik (identity) değil; maskeler bu konumlarla eşleşmez.');
  }
  if (!mesh.geometry.index) throw new Error('GLB indeksli değil.');
  validateMesh(mesh.geometry.attributes.position.array, mesh.geometry.index.array);
  return { kind, bytes, sha256, fileName, geometry: mesh.geometry, material: mesh.material };
}

async function loadSource(result: ReconstructionResult): Promise<ModelSource> {
  if (API_MODE === 'mock') return parseGlb(await createDemoGlb(), 'demo', 'demo_model_original.glb');
  // API mode never falls back to the demo: a missing or broken result is shown as an error.
  const path = result.artifacts?.baseline_glb ?? result.model?.mesh.url;
  if (!path) throw new Error('Sonuçta baseline_glb yok.');
  const res = await fetch(fileUrl(path));
  if (!res.ok) throw new Error(`GLB indirilemedi (HTTP ${res.status}).`);
  const source = await parseGlb(await res.arrayBuffer(), 'api', 'original.glb');
  const mesh = result.model?.mesh;
  const v = source.geometry.attributes.position.count;
  const f = source.geometry.index!.count / 3;
  if (mesh && (mesh.vertex_count !== v || mesh.face_count !== f)) {
    throw new Error(`GLB, model.json ile uyuşmuyor: ${v}/${f} vertex/yüz, beklenen ${mesh.vertex_count}/${mesh.face_count}.`);
  }
  return source;
}

export function useModelSource(result: ReconstructionResult | null): ModelState {
  const [bound, setBound] = useState<{ result: ReconstructionResult | null; state: ModelState }>({ result: null, state: { status: 'loading' } });
  useEffect(() => {
    if (!result) return;
    const setState = (state: ModelState) => setBound({ result, state });
    let alive = true;
    let loaded: ModelSource | null = null;
    setState({ status: 'loading' });
    loadSource(result)
      .then((source) => {
        loaded = source;
        if (alive) setState({ status: 'ready', source });
        else disposeSource(source);
      })
      .catch((e: Error) => alive && setState({ status: 'error', message: e.message }));
    return () => {
      alive = false;
      if (loaded) disposeSource(loaded);
    };
  }, [result]);
  // Result identity changes invalidate the old source before effects/fetches complete.
  return result !== null && bound.result === result ? bound.state : { status: 'loading' };
}

function disposeSource(s: ModelSource) {
  s.geometry.dispose();
  for (const m of Array.isArray(s.material) ? s.material : [s.material]) {
    for (const v of Object.values(m)) if (v && (v as { isTexture?: boolean }).isTexture) (v as { dispose(): void }).dispose();
    m.dispose();
  }
}
