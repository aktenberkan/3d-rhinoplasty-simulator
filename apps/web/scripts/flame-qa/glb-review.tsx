// Read-only private QA entry point. It never calls reconstruct or publishes API readiness.
import { useEffect, useMemo, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { HeadViewer, type Shading, type ViewLayout } from '../../src/three/HeadViewer';
import { CAMERA_PRESETS, type CameraKey } from '../../src/three/cameraPresets';
import { parseGlb, type ModelSource } from '../../src/three/modelSource';
import { exportModifiedGlb } from '../../src/three/exportGlb';
import { meshIdentity } from '../../src/three/fingerprint';

function Review() {
  const [source, setSource] = useState<ModelSource | null>(null);
  const [error, setError] = useState('');
  const [zeroBuffer, setZeroBuffer] = useState(false);
  const zeroPositions = useMemo(() => zeroBuffer && source ? Float32Array.from(source.geometry.attributes.position.array) : null, [source, zeroBuffer]);
  const [camera, setCamera] = useState({ value: 'front' as CameraKey, nonce: 0 });
  const [shading, setShading] = useState<Shading>('texture');
  const [layout, setLayout] = useState<ViewLayout>('single');
  useEffect(() => {
    let current = true;
    fetch('/private-qa/asset.glb').then(r => {
      if (!r.ok) throw new Error('Private GLB unavailable');
      return r.arrayBuffer();
    }).then(b => parseGlb(b, 'template', 'UNVERIFIED_private_fit.glb')).then(s => {
      if (current) setSource(s);
    }).catch(e => { if (current) setError(String(e)); });
    return () => { current = false; };
  }, []);
  useEffect(() => {
    if (!source) return;
    const g = source.geometry;
    (window as any).flameReview = {
      camera: (value: CameraKey) => setCamera(c => ({ value, nonce: c.nonce + 1 })),
      shading: setShading, layout: setLayout, zeroBuffer: setZeroBuffer,
      inspect: async () => {
        const [vertex_order_hash, topology_id] = await meshIdentity(g.attributes.position.array, g.index!.array);
        const material = (Array.isArray(source.material) ? source.material[0] : source.material) as any;
        const image = material.map?.image;
        return { sha256: source.sha256, vertices: g.attributes.position.count,
          faces: g.index!.count / 3, vertex_order_hash, topology_id,
          uv_count: g.attributes.uv?.count, normal_count: g.attributes.normal?.count,
          texture: image ? { width: image.width, height: image.height, minFilter: material.map.minFilter, magFilter: material.map.magFilter, wrapS: material.map.wrapS, wrapT: material.map.wrapT } : null,
          review_status: 'unverified', mm_to_world: null, production_allowed: false };
      },
      exportBaseline: async () => {
        const before = new Float32Array(g.attributes.position.array);
        const result = await exportModifiedGlb(source, before);
        if (!before.every((v, i) => v === g.attributes.position.array[i])) throw new Error('Baseline mutated');
        const roundtrip = await parseGlb(result.bytes, 'template', 'roundtrip_UNVERIFIED.glb');
        const normals = roundtrip.geometry.attributes.normal.array;
        if (!Array.from(g.attributes.normal.array).every((v, i) => v === normals[i])) throw new Error('Unchanged export changed normals');
        roundtrip.geometry.dispose();
        return { bytes: Array.from(new Uint8Array(result.bytes)), sha256: result.sha256, unchanged_normals_preserved: true };
      },
    };
    return () => { delete (window as any).flameReview; };
  }, [source]);
  return <><header><strong>UNVERIFIED private FLAME inspection</strong>
    <p id="warning">Photo fit / template QA only. Anatomy, likeness and physical scale are unapproved. Controls below inspect views; no production reconstruction or calibrated edits.</p>
    {CAMERA_PRESETS.map(p => <button key={p.key} onClick={() => setCamera(c => ({ value: p.key, nonce: c.nonce + 1 }))}>{p.key}</button>)}
    <select aria-label="Shading" value={shading} onChange={e => setShading(e.target.value as Shading)}>{['texture', 'clay', 'wire'].map(s => <option key={s}>{s}</option>)}</select>
    <select aria-label="Comparison" value={layout} onChange={e => setLayout(e.target.value as ViewLayout)}>{['single', 'split', 'curtain'].map(s => <option key={s}>{s}</option>)}</select>
    <span>{camera.value} | {shading} | unchanged baseline comparison</span></header>
    {error && <pre role="alert">{error}</pre>}
    <div id="viewer">{source && <HeadViewer model={source} afterPositions={zeroPositions} layout={layout} shading={shading} camera={camera} zoom={{ value: 0, nonce: 0 }} />}</div>
  </>;
}
createRoot(document.getElementById('root')!).render(<Review />);
