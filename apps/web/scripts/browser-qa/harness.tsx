// Test-only browser entrypoint. Real assets, when explicitly requested, stay on local routes.
import { useEffect, useMemo, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { BufferAttribute, BufferGeometry, CanvasTexture, Mesh, MeshStandardMaterial, SRGBColorSpace, Scene } from 'three';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';
import { SimulationProvider, useSimulation } from '../../src/state/simulationStore';
import { CORE_KEYS } from '../../src/studio/tools';
import type { ReconstructionResult } from '../../src/types/contracts';
import { ToolPanel } from '../../src/pages/studio/ToolPanel';
import { ExportModal } from '../../src/pages/studio/ExportModal';
import { applyNoseModificationsWithReport, bindRegionMasks, type NoseParams } from '../../src/three/deform';
import { createLocalBridge } from '../../src/three/DeformationBridge';
import { exportModifiedGlb } from '../../src/three/exportGlb';
import { parseGlb, sha256Hex, useModelSource, type ModelSource } from '../../src/three/modelSource';
import { createDemoHead, createDemoRegions, DEMO_MM_TO_WORLD } from '../../src/three/demoHead';
import { useDeformationBridge } from '../../src/three/useDeformationBridge';

const fixtures = await fetch('/scripts/deform-parity/fixture.json').then((r) => r.json());
const near = fixtures.geometries.find((g: any) => g.name === 'SYNTHETIC_near_centerline_float32');
const rotation = fixtures.geometries.find((g: any) => g.name === 'SYNTHETIC_rotation_anchor_float32');
const zero = Object.fromEntries(CORE_KEYS.map((k) => [k, 0])) as NoseParams;
const same = (a: ArrayLike<number>, b: ArrayLike<number>) => a.length === b.length && Array.from(a).every((v, i) => v === b[i]);
function assert(value: boolean, message: string) { if (!value) throw new Error(message); }
function bind(g: any, source: ModelSource) {
  return bindRegionMasks(source.geometry.attributes.position.array, {
    weights: g.weights, pivot: g.pivot, centerlineX: g.centerline_x, widthPairs: g.width_pairs,
  }, source.geometry.index!.array);
}
async function makeSource(g: any): Promise<ModelSource> {
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(Float32Array.from(g.vertices), 3));
  geometry.setIndex(g.faces);
  geometry.setAttribute('uv', new BufferAttribute(Float32Array.from({ length: g.vertices.length / 3 * 2 }, (_, i) => ((i * 7) % 17) / 16), 2));
  geometry.computeVertexNormals();
  const canvas = document.createElement('canvas'); canvas.width = canvas.height = 16;
  const ctx = canvas.getContext('2d')!;
  for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) {
    ctx.fillStyle = `rgb(${x * 16},${y * 16},${(x + y) % 16 * 16})`; ctx.fillRect(x, y, 1, 1);
  }
  const texture = new CanvasTexture(canvas); texture.colorSpace = SRGBColorSpace;
  const material = new MeshStandardMaterial({ map: texture, roughness: .8, metalness: 0 });
  const bytes = await new GLTFExporter().parseAsync(new Mesh(geometry, material), { binary: true }) as ArrayBuffer;
  return parseGlb(bytes, 'demo', 'synthetic-parity.glb');
}
const source = await makeSource(near);
const baseline = Float32Array.from(source.geometry.attributes.position.array);
const masks = bind(near, source);
const rotationMasks = bind(rotation, source);
const syntheticResult = (scale: number | null): ReconstructionResult => ({
  job_id: 'SYNTHETIC_QA_' + String(scale), status: 'ready', elapsed_ms: 0,
  model: { schema_version: '1.0', model_id: 'SYNTHETIC_TEST_ONLY', subject_id: 'synthetic',
    coordinate_system: 'RH_Y_UP_Z_FORWARD', mesh: { url: '/synthetic', vertex_count: near.vertices.length / 3, face_count: near.faces.length / 3 },
    texture: { url: null, source: 'provided_texture' }, landmarks: { url: null },
    scale: { unit: 'mm_estimated', mm_to_world: scale, source: scale === null ? 'pending_calibration' : 'other', notes: 'SYNTHETIC TEST COORDINATES ONLY, never production calibration' } },
});
let current: any = null;
let hookCurrent: any = null;
let probeCurrent: any = null;
let setProbe: (which: string) => void;
let setHook: (which: string) => void;

function Host() {
  const state = useSimulation();
  const coefficient = state.result?.model?.scale.mm_to_world ?? null;
  const bridge = useMemo(() => createLocalBridge(masks, coefficient, 'mock'), [coefficient]);
  const core = Object.fromEntries(CORE_KEYS.map((k) => [k, state.params[k]])) as NoseParams;
  let output: ReturnType<typeof bridge.deformWithReport> = null, error: string | null = null;
  try { output = bridge.deformWithReport(baseline, core); } catch (e) { error = String(e); }
  useEffect(() => { current = { ...state, coefficient, output, error }; });
  return <>
    <button id="calibrated" onClick={() => state.setResult(syntheticResult(.1))}>Synthetic test scale</button>
    <button id="uncalibrated" onClick={() => state.setResult(syntheticResult(null))}>Production null-scale policy</button>
    <button id="programmatic-blocked-mm" onClick={() => state.setParam('tip_width_mm', -3)}>Attempt blocked state</button>
    <ToolPanel bridge={bridge} deformError={error} safetyReport={output?.report ?? null} onActivate={() => {}} onCompare={() => {}} />
    <ExportModal open onClose={() => {}} bridge={bridge} source={source} afterPositions={output?.positions ?? null} deformError={error} safetyReport={output?.report ?? null} />
  </>;
}
function HookHost() {
  const [which, select] = useState<string | null>(null);
  const spec = useMemo(() => {
    if (!which) return null;
    return { baseline: { positions: baseline.slice(), index: source.geometry.index!.array },
      result: { ...syntheticResult(null), job_id: which, artifacts: {
        nose_regions: `${location.origin}/qa-data/hook${which}/regions.json`, masks: `${location.origin}/qa-data/hook${which}/masks.npz`,
      } } };
  }, [which]);
  const bridge = useDeformationBridge(spec?.result ?? null, spec?.baseline ?? null, false);
  useEffect(() => { setHook = select; hookCurrent = { which, bridge, spec }; });
  return <div data-testid="hook-state">{which ?? 'none'}:{bridge.available ? 'ready' : 'pending'}</div>;
}
function ModelProbe() {
  const [which, select] = useState<string | null>(null);
  const result = useMemo(() => which ? { ...syntheticResult(null), artifacts: { baseline_glb: `${location.origin}/qa-data/model${which}.glb` } } : null, [which]);
  const model = useModelSource(result);
  useEffect(() => { setProbe = select; probeCurrent = { which, status: model.status }; });
  return <div data-testid="model-state">{which ?? 'none'}:{model.status}</div>;
}
const root = createRoot(document.getElementById('root')!);
root.render(<SimulationProvider><Host /><HookHost /><ModelProbe /></SimulationProvider>);

const qa = {
  modelProbe(which: string) { setProbe(which); },
  modelInspect() { return probeCurrent; },
  syntheticAsset() { return { bytes: Array.from(new Uint8Array(source.bytes)), result: syntheticResult(null) }; },
  async benchmark() {
    const benchmarkUrl = '/qa-data/b-engine.js';
    const b = await import(/* @vite-ignore */ benchmarkUrl);
    const demo = createDemoHead();
    const base = Float32Array.from(demo.geometry.attributes.position.array), faces = demo.geometry.index!.array;
    const input = createDemoRegions(base);
    const aMasks = bindRegionMasks(base, input, faces), bMasks = b.bindRegionMasks(base, input);
    const params = { ...zero, tip_width_mm: -2, alar_width_mm: 1, bridge_width_mm: -1, tip_rotation_deg: 2 };
    const functions = {
      combined: () => applyNoseModificationsWithReport(base, aMasks, params, DEMO_MM_TO_WORLD),
      b_reference: () => b.applyNoseModificationsWithReport(base, faces, bMasks, params, DEMO_MM_TO_WORLD),
    };
    const timings: Record<string, unknown> = {};
    for (const [name, fn] of Object.entries(functions)) {
      for (let i = 0; i < 5; i++) fn();
      const ms = [];
      for (let i = 0; i < 20; i++) { const start = performance.now(); fn(); ms.push(performance.now() - start); }
      const sorted = [...ms].sort((a, b) => a - b);
      timings[name] = { iterations: ms.length, median_ms: (sorted[9] + sorted[10]) / 2, min_ms: sorted[0], p95_ms: sorted[18], mean_ms: ms.reduce((a, b) => a + b) / ms.length };
    }
    const a = functions.combined(), other = functions.b_reference();
    let error = 0; for (let i = 0; i < base.length; i++) error = Math.max(error, Math.abs(a.positions[i] - other.positions[i]));
    demo.geometry.dispose(); demo.material.dispose();
    return { vertices: base.length / 3, triangles: faces.length / 3, warmups: 5, params, test_only_mm_to_world: DEMO_MM_TO_WORLD, timings, b_position_max_difference: error };
  },
  inspect() { return { params: current?.params, coefficient: current?.coefficient, report: current?.output?.report, error: current?.error, canUndo: current?.canUndo }; },
  hook(which: string) { setHook(which); },
  hookInspect() {
    const value = hookCurrent;
    let error = null;
    if (value?.bridge.available) { try { value.bridge.deformWithReport(value.spec.baseline.positions, { ...zero, tip_rotation_deg: 15 }); } catch (e) { error = String(e); } }
    return { which: value?.which, available: value?.bridge.available, rotationBlock: value?.bridge.toolBlock('tip_rotation_deg'), error };
  },
  async exportCase(name: string, rotationCase = false) {
    const g = rotationCase ? rotation : near;
    const c = g.cases.find((item: any) => item.name === name);
    assert(!!c?.expected, 'Expected accepted Python fixture missing: ' + name);
    const originalBytes = await sha256Hex(source.bytes);
    const { positions, report } = applyNoseModificationsWithReport(baseline, rotationCase ? rotationMasks : masks, c.params, c.mm_to_world);
    assert(positions.every((v, i) => v === Math.fround(c.expected.positions[i])), 'Browser numerical result differs from Python');
    const output = await exportModifiedGlb(source, positions);
    assert(same(source.geometry.attributes.position.array, baseline), 'Export mutated source positions');
    assert(await sha256Hex(source.bytes) === originalBytes, 'Export mutated original GLB bytes');
    return { name, bytes: output.bytes.byteLength, report, preserved: true };
  },
  async rejectExports() {
    const results: Record<string, boolean> = {};
    const index = source.geometry.index!.array;
    for (const name of ['flipped', 'collapsed', 'nan', 'inf', 'length']) {
      let bad = baseline.slice();
      if (name === 'length') bad = bad.slice(0, -3);
      if (name === 'nan') bad[0] = NaN;
      if (name === 'inf') bad[0] = Infinity;
      if (name === 'collapsed') bad.set(bad.subarray(index[0] * 3, index[0] * 3 + 3), index[1] * 3);
      if (name === 'flipped') {
        const a = bad.slice(index[0] * 3, index[0] * 3 + 3);
        bad.set(bad.subarray(index[1] * 3, index[1] * 3 + 3), index[0] * 3); bad.set(a, index[1] * 3);
      }
      try { await exportModifiedGlb(source, bad); results[name] = false; } catch { results[name] = true; }
    }
    const scene = new Scene(); scene.add(new Mesh(source.geometry, source.material)); scene.add(new Mesh(source.geometry, source.material));
    const multi = await new GLTFExporter().parseAsync(scene, { binary: true }) as ArrayBuffer;
    try { await parseGlb(multi, 'demo', 'multiple.glb'); results.multiple_meshes = false; } catch { results.multiple_meshes = true; }
    const doc = new TextEncoder().encode(JSON.stringify({ asset: { version: '2.0' }, buffers: [{ uri: 'https://invalid.example/private.bin', byteLength: 1 }] }));
    const jsonSize = Math.ceil(doc.length / 4) * 4;
    const bytes = new ArrayBuffer(20 + jsonSize), view = new DataView(bytes);
    view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, bytes.byteLength, true);
    view.setUint32(12, jsonSize, true); view.setUint32(16, 0x4e4f534a, true);
    new Uint8Array(bytes, 20).fill(32); new Uint8Array(bytes, 20, doc.length).set(doc);
    try { await parseGlb(bytes, 'demo', 'external.glb'); results.external_resources = false; } catch { results.external_resources = true; }
    return results;
  },
  async runReal() {
    const fx = await fetch('/qa-data/real-fixture.json').then((r) => r.json());
    const realSource = await parseGlb(await fetch('/qa-data/real-original.glb').then((r) => r.arrayBuffer()), 'api', 'original.glb');
    const g = fx.geometries.find((item: any) => item.dtype === 'float32');
    const realMasks = bind(g, realSource), base = Float32Array.from(realSource.geometry.attributes.position.array);
    const result = { accepted: 0, expected_scale_errors: 0, exported: 0, maximum_position_error: 0 };
    for (const c of g.cases) {
      try {
        const actual = applyNoseModificationsWithReport(base, realMasks, c.params, null);
        assert(!c.error, 'Unexpected real-mm acceptance');
        result.maximum_position_error = Math.max(result.maximum_position_error, ...actual.positions.map((v, i) => Math.abs(v - c.expected.positions[i])));
        await exportModifiedGlb(realSource, actual.positions);
        result.accepted++; result.exported++;
      } catch (e) {
        if (c.error?.class === 'ScaleUnavailable' && (e as Error).name === 'ScaleUnavailable') result.expected_scale_errors++;
        else throw e;
      }
    }
    return result;
  },
};
Object.assign(window, { qa });
