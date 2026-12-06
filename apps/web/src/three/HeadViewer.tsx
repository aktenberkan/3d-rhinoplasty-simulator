import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { useEffect, useLayoutEffect, useMemo, useRef } from 'react';
import {
  BufferAttribute,
  BufferGeometry,
  Color,
  Mesh,
  MeshBasicMaterial,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  PMREMGenerator,
  Spherical,
  Vector3,
  type InterleavedBufferAttribute,
  type Material,
  type PerspectiveCamera,
  type Texture,
} from 'three';
import { LineMaterial } from 'three/examples/jsm/lines/LineMaterial.js';
import { LineSegments2 } from 'three/examples/jsm/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/examples/jsm/lines/LineSegmentsGeometry.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { computeSeamlessNormals, quadEdgeIndex, seamGroups } from './meshTools';
import { PRESET_BY_KEY, type CameraKey } from './cameraPresets';

export interface Request<T> {
  value: T;
  /** Changes on every request so the same value can be requested twice. */
  nonce: number;
}

/**
 * single = "after" only; split = before | after halves; curtain = both in the SAME full viewport,
 * before clipped to the left of the divider and after to the right (plan B: curtain compare).
 */
export type ViewLayout = 'single' | 'split' | 'curtain';

/** texture = photo atlas; clay = plain matte surface; wire = clay + quad wireframe (geometry check). */
export type Shading = 'texture' | 'clay' | 'wire';

export interface HeadMeshData {
  geometry: BufferGeometry;
  material: Material | Material[];
  /** Template sidecar: its original quad edges are drawn as the wireframe when present. */
  template?: { quad_edges: number[] };
  /** Optional static hair mesh (not edited), drawn with each head in texture mode. */
  hair?: { geometry: BufferGeometry; material: Material | Material[] };
}

/** The unedited mesh as loaded: positions and triangle indices in GLB order (mask binding needs both). */
export interface BaselineMesh {
  positions: Float32Array;
  index: ArrayLike<number> | null;
}

interface ViewerProps {
  /** Parsed model (see modelSource.ts). Never mutated here. */
  model: HeadMeshData;
  /** Deformed positions for the "after" mesh; null = identical to baseline. */
  afterPositions: Float32Array | null;
  layout: ViewLayout;
  /** Curtain divider position, 0..1 of the canvas width (only used by layout 'curtain'). */
  curtain?: number;
  shading: Shading;
  camera: Request<CameraKey>;
  /** Multiply the camera distance (zoom buttons); value 0 = reset distance. */
  zoom: Request<number>;
  onBaseline?(mesh: BaselineMesh): void;
  /** Per-vertex weight (0..1) of the selected tool's region, tinted on the "after" mesh; null = none. */
  highlight?: Float32Array | null;
  /** Colour the "after" mesh by how far each vertex moved; value = model units for full red, null = off. */
  heatFull?: number | null;
  /** Preview-only exaggeration of the edit (after = base + boost·Δ); 1 = true size. Never exported. */
  boost?: number;
}

const HIGHLIGHT = new Color('#168F91');
const HIGHLIGHT_OPACITY = 0.45;

const DEFAULT_DISTANCE = 3;
const MIN_DISTANCE = 1.4;
const MAX_DISTANCE = 7;
const TRANSITION_MS = 300;
const ORIGIN = new Vector3(0, 0, 0);

/** Head height used for framing, in head widths (X extent): crown to just below the chin. */
const HEAD_HEIGHT_IN_WIDTHS = 1.5;

/**
 * Center and scale via the parent transform only (vertex data and order stay untouched). Framing
 * uses the head box: the bounding box clipped to HEAD_HEIGHT_IN_WIDTHS × its width below the
 * crown, so a long neck cut does not push the face out of the shot.
 */
function useNormalisation(geometry: BufferGeometry) {
  return useMemo(() => {
    geometry.computeBoundingBox();
    const box = geometry.boundingBox!;
    const width = box.max.x - box.min.x;
    const bottom = Math.max(box.min.y, box.max.y - HEAD_HEIGHT_IN_WIDTHS * width);
    const head = box.clone();
    head.min.y = bottom;
    const center = head.getCenter(new Vector3());
    const radius = head.getSize(new Vector3()).length() / 2;
    const scale = radius > 0 ? 1 / radius : 1;
    return { scale, offset: center.multiplyScalar(-scale) };
  }, [geometry]);
}

/**
 * Wireframe as screen-space fat lines (LineSegments2) over the clay surface: every edge drawn
 * once, from the given edge list. Positions follow the live (deformed) buffer.
 */
function FatWire({ positions, version, edges }: { positions: Float32Array; version: unknown; edges: ArrayLike<number> }) {
  const size = useThree((s) => s.size);
  const { line, segments } = useMemo(() => {
    const geom = new LineSegmentsGeometry();
    const segs = new Float32Array(edges.length * 3);
    geom.setPositions(segs);
    const mat = new LineMaterial({ color: 0x1f2a30, linewidth: 1, transparent: true, opacity: 0.5, depthWrite: false });
    const l = new LineSegments2(geom, mat);
    l.frustumCulled = false;
    l.renderOrder = 1;
    return { line: l, segments: segs };
  }, [edges]);
  useEffect(
    () => () => {
      line.geometry.dispose();
      (line.material as LineMaterial).dispose();
    },
    [line],
  );
  useLayoutEffect(() => {
    for (let e = 0; e < edges.length; e++) {
      const v = edges[e] * 3;
      segments[e * 3] = positions[v];
      segments[e * 3 + 1] = positions[v + 1];
      segments[e * 3 + 2] = positions[v + 2];
    }
    const start = line.geometry.attributes.instanceStart as InterleavedBufferAttribute;
    start.data.needsUpdate = true;
    line.geometry.computeBoundingSphere();
  }, [line, segments, positions, version, edges]);
  useLayoutEffect(() => {
    (line.material as LineMaterial).resolution.set(size.width, size.height);
  }, [line, size]);
  return <primitive object={line} />;
}

/** Teal tint of the selected tool's region, drawn just in front of the surface. */
function RegionTint({ geometry, weights }: { geometry: BufferGeometry; weights: Float32Array }) {
  const tint = useMemo(() => {
    const g = new BufferGeometry();
    g.setAttribute('position', geometry.attributes.position);
    g.setIndex(geometry.index);
    const rgba = new Float32Array(weights.length * 4);
    for (let i = 0; i < weights.length; i++) {
      rgba[i * 4] = HIGHLIGHT.r;
      rgba[i * 4 + 1] = HIGHLIGHT.g;
      rgba[i * 4 + 2] = HIGHLIGHT.b;
      rgba[i * 4 + 3] = weights[i] * HIGHLIGHT_OPACITY;
    }
    g.setAttribute('color', new BufferAttribute(rgba, 4));
    return g;
  }, [geometry, weights]);
  const material = useMemo(
    () =>
      new MeshBasicMaterial({
        vertexColors: true,
        transparent: true,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -1,
        polygonOffsetUnits: -1,
      }),
    [],
  );
  useEffect(() => () => tint.dispose(), [tint]);
  useEffect(() => () => material.dispose(), [material]);
  return <mesh geometry={tint} material={material} renderOrder={2} frustumCulled={false} />;
}

/** Displacement heat map: transparent where unchanged, yellow → red up to `full` model units. */
function DiffHeat({ geometry, baseline, full }: { geometry: BufferGeometry; baseline: Float32Array; full: number }) {
  const position = geometry.attributes.position;
  const heat = useMemo(() => {
    const g = new BufferGeometry();
    g.setAttribute('position', position);
    g.setIndex(geometry.index);
    g.setAttribute('color', new BufferAttribute(new Float32Array((baseline.length / 3) * 4), 4));
    return g;
  }, [geometry, position, baseline]);
  useLayoutEffect(() => {
    const p = position.array as Float32Array;
    const c = heat.attributes.color.array as Float32Array;
    for (let i = 0; i < baseline.length / 3; i++) {
      const dx = p[i * 3] - baseline[i * 3], dy = p[i * 3 + 1] - baseline[i * 3 + 1], dz = p[i * 3 + 2] - baseline[i * 3 + 2];
      const t = Math.min(1, Math.sqrt(dx * dx + dy * dy + dz * dz) / full);
      c[i * 4] = 1;
      c[i * 4 + 1] = 0.85 * (1 - t);
      c[i * 4 + 2] = 0.1;
      c[i * 4 + 3] = t < 0.02 ? 0 : 0.25 + 0.6 * t;
    }
    heat.attributes.color.needsUpdate = true;
  });
  const material = useMemo(
    () => new MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 }),
    [],
  );
  useEffect(() => () => heat.dispose(), [heat]);
  useEffect(() => () => material.dispose(), [material]);
  return <mesh geometry={heat} material={material} renderOrder={3} frustumCulled={false} />;
}

/** Skin look for texture mode: the file's maps on a physical material with a soft sheen, no clearcoat. */
function useSkinMaterial(source: Material | Material[]) {
  const skin = useMemo(() => {
    const src = (Array.isArray(source) ? source[0] : source) as MeshStandardMaterial;
    const map = (src as { map?: Texture | null }).map ?? null;
    const m = new MeshPhysicalMaterial({
      map,
      normalMap: src.normalMap ?? null,
      aoMap: src.aoMap ?? null,
      color: map ? new Color('#FFFFFF') : (src.color?.clone() ?? new Color('#D9B8A6')),
      vertexColors: src.vertexColors,
      roughness: 0.62,
      metalness: 0,
      sheen: 0.35,
      sheenRoughness: 0.75,
      sheenColor: new Color('#F2C9B6'),
      clearcoat: 0,
    });
    m.name = 'skin_physical';
    return m;
  }, [source]);
  // Textures belong to the loaded model (disposed with it); only the wrapper is ours.
  useEffect(() => () => skin.dispose(), [skin]);
  return skin;
}

/** Local studio lighting: a PMREM room environment (no network HDRI) plus soft key/fill/rim lights. */
function StudioLights() {
  const gl = useThree((s) => s.gl);
  const scene = useThree((s) => s.scene);
  useEffect(() => {
    const pmrem = new PMREMGenerator(gl);
    const env = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = env;
    scene.environmentIntensity = 0.3;
    pmrem.dispose();
    return () => {
      scene.environment = null;
      env.dispose();
    };
  }, [gl, scene]);
  return (
    <>
      <hemisphereLight args={['#FFFFFF', '#AEB8BE', 0.2]} />
      <directionalLight position={[2.4, 2.4, 3.6]} intensity={1.5} />
      <directionalLight position={[-3.2, 0.8, 2]} intensity={0.35} />
      <directionalLight position={[0, 2.5, -3.5]} intensity={0.45} />
    </>
  );
}

function HeadPair({ data, afterPositions: edited, shading, onBaseline, splitRefs, highlight, heatFull, boost }: {
  data: HeadMeshData;
  afterPositions: Float32Array | null;
  heatFull: number | null;
  boost: number;
  shading: Shading;
  highlight: Float32Array | null;
  onBaseline?(mesh: BaselineMesh): void;
  splitRefs: { before: React.RefObject<Mesh>; after: React.RefObject<Mesh> };
}) {
  const { scale, offset } = useNormalisation(data.geometry);
  const baseline = useMemo(
    () => Float32Array.from(data.geometry.attributes.position.array as ArrayLike<number>),
    [data.geometry],
  );
  const afterPositions = useMemo(() => {
    if (!edited || boost === 1) return edited;
    const out = new Float32Array(edited.length);
    for (let i = 0; i < out.length; i++) out[i] = baseline[i] + boost * (edited[i] - baseline[i]);
    return out;
  }, [edited, boost, baseline]);
  // Independent copy for "after"; the loaded geometry stays the untouched "before".
  const afterGeometry = useMemo(() => data.geometry.clone(), [data.geometry]);
  useEffect(() => () => afterGeometry.dispose(), [afterGeometry]);
  const baselineNormals = useMemo(
    () => (data.geometry.attributes.normal ? Float32Array.from(data.geometry.attributes.normal.array as ArrayLike<number>) : null),
    [data.geometry],
  );
  const groups = useMemo(() => seamGroups(baseline, baselineNormals), [baseline, baselineNormals]);
  // Template: its original quad edges; otherwise quads rebuilt from triangle pairs.
  const quadEdges = data.template?.quad_edges ?? null;
  const edges = useMemo<ArrayLike<number> | null>(
    () =>
      shading !== 'wire'
        ? null
        : quadEdges
          ? Uint32Array.from(quadEdges)
          : data.geometry.index
            ? (quadEdgeIndex(data.geometry.index.array, baseline).array as ArrayLike<number>)
            : null,
    [shading, quadEdges, data.geometry, baseline],
  );
  // Polygon offset pushes the surface back a little so wire lines are not z-fighting with it.
  const clay = useMemo(
    () => new MeshStandardMaterial({ color: '#D4D6D8', roughness: 0.88, metalness: 0, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }),
    [],
  );
  useEffect(() => () => clay.dispose(), [clay]);
  const skin = useSkinMaterial(data.material);
  const material = shading === 'texture' ? skin : clay;
  // Hair hides the scalp shape, so clay/wire (geometry checks) show the bare head.
  const hair = shading === 'texture' && data.hair ? data.hair : null;

  useEffect(
    () => onBaseline?.({ positions: baseline, index: data.geometry.index?.array ?? null }),
    [baseline, data.geometry, onBaseline],
  );

  // Always recompute "after" from the immutable baseline (never cumulative).
  useLayoutEffect(() => {
    const attr = afterGeometry.attributes.position;
    (attr.array as Float32Array).set(afterPositions ?? baseline);
    attr.needsUpdate = true;
    if (!afterPositions && baselineNormals) {
      // Unchanged: reuse the file's normals so before and after shade identically.
      (afterGeometry.attributes.normal.array as Float32Array).set(baselineNormals);
      afterGeometry.attributes.normal.needsUpdate = true;
    } else {
      // Changed: recompute, then join UV-seam duplicates so no seam line appears.
      computeSeamlessNormals(afterGeometry, groups);
    }
    afterGeometry.computeBoundingSphere();
  }, [afterGeometry, afterPositions, baseline, baselineNormals, groups]);

  return (
    <group scale={scale} position={offset}>
      <mesh ref={splitRefs.before} geometry={data.geometry} material={material}>
        {edges && <FatWire positions={baseline} version={null} edges={edges} />}
        {hair && <mesh geometry={hair.geometry} material={hair.material} />}
      </mesh>
      <mesh ref={splitRefs.after} geometry={afterGeometry} material={material}>
        {edges && <FatWire positions={afterPositions ?? baseline} version={afterPositions} edges={edges} />}
        {highlight && highlight.length === baseline.length / 3 && <RegionTint geometry={afterGeometry} weights={highlight} />}
        {heatFull && afterPositions && <DiffHeat geometry={afterGeometry} baseline={baseline} full={heatFull * boost} />}
        {hair && <mesh geometry={hair.geometry} material={hair.material} />}
      </mesh>
    </group>
  );
}

/**
 * Animates to camera presets along the sphere (no pass through the model) and handles zoom.
 * With pan enabled the orbit target can move off the origin: presets bring it back to the
 * centre, zoom keeps it and only changes the distance to it.
 */
/** Orbit target for a camera distance: the head centre when far, sliding to the nose tip when close. */
function focusFor(distance: number, focus: Vector3 | null): Vector3 {
  if (!focus) return ORIGIN.clone();
  const k = Math.min(1, Math.max(0, (DEFAULT_DISTANCE - distance) / (DEFAULT_DISTANCE - MIN_DISTANCE)));
  return focus.clone().multiplyScalar(k);
}

function CameraRig({ camera: camReq, zoom, focus = null }: { camera: Request<CameraKey>; zoom: Request<number>; focus?: Vector3 | null }) {
  const camera = useThree((s) => s.camera) as PerspectiveCamera;
  const controls = useThree((s) => s.controls) as unknown as { target: Vector3; update(): void } | null;
  const anim = useRef<{ from: Spherical; to: Spherical; fromTarget: Vector3; toTarget: Vector3; start: number } | null>(null);

  // True between a preset request and the next frame, so a zoom reset from the same click
  // adjusts that animation instead of replacing it.
  const presetJustStarted = useRef(false);
  const target = () => controls?.target ?? ORIGIN;

  const startTo = (dir: Vector3, distance: number, toTarget: Vector3) => {
    const fromTarget = target().clone();
    const from = new Spherical().setFromVector3(camera.position.clone().sub(fromTarget));
    const to = new Spherical().setFromVector3(dir.clone().normalize().multiplyScalar(distance));
    // Shortest way around the vertical axis.
    let dTheta = to.theta - from.theta;
    if (dTheta > Math.PI) dTheta -= 2 * Math.PI;
    if (dTheta < -Math.PI) dTheta += 2 * Math.PI;
    to.theta = from.theta + dTheta;
    anim.current = { from, to, fromTarget, toTarget: toTarget.clone(), start: performance.now() };
  };

  useEffect(() => {
    const preset = PRESET_BY_KEY[camReq.value];
    const distance = camera.position.distanceTo(target()) || DEFAULT_DISTANCE;
    startTo(new Vector3(...preset.position), distance, focusFor(distance, focus));
    presetJustStarted.current = true;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [camReq.nonce]);

  useEffect(() => {
    if (zoom.nonce === 0) return;
    const a = anim.current;
    if (zoom.value === 0 && a && presetJustStarted.current) {
      // "Centre" also asked for a preset in the same click: keep its direction, reset the distance.
      a.to.radius = DEFAULT_DISTANCE;
      return;
    }
    // Zoom during a running preset/zoom animation keeps that animation's end direction
    // (otherwise the camera stops half-way between two views).
    const offset = a ? new Vector3().setFromSpherical(a.to) : camera.position.clone().sub(target());
    const d = Math.min(MAX_DISTANCE, Math.max(MIN_DISTANCE, zoom.value === 0 ? DEFAULT_DISTANCE : offset.length() * zoom.value));
    // Zooming in slides the orbit target towards the nose tip, zooming out back to the head centre.
    startTo(offset, d, zoom.value === 0 ? ORIGIN : focusFor(d, focus));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [zoom.nonce]);

  useFrame(() => {
    presetJustStarted.current = false;
    const a = anim.current;
    if (!a) return;
    const t = Math.min(1, (performance.now() - a.start) / TRANSITION_MS);
    const e = 1 - (1 - t) ** 3;
    const s = new Spherical(
      a.from.radius + (a.to.radius - a.from.radius) * e,
      a.from.phi + (a.to.phi - a.from.phi) * e,
      a.from.theta + (a.to.theta - a.from.theta) * e,
    );
    const tgt = a.fromTarget.clone().lerp(a.toTarget, e);
    camera.position.setFromSpherical(s).add(tgt);
    camera.lookAt(tgt);
    if (controls) {
      controls.target.copy(tgt);
      controls.update();
    }
    if (t >= 1) anim.current = null;
  });
  return null;
}

/**
 * Takes over rendering. Every layout uses the SAME camera, so before and after always match in
 * angle and zoom (also while orbiting).
 *  single:  "after" full width.
 *  split:   "before" left half, "after" right half (each half has its own narrower viewport).
 *  curtain: one full-width viewport; a scissor at the divider shows "before" on the left and
 *           "after" on the right, so both are pixel-aligned and only the clip edge moves.
 */
const SPLIT_ZOOM = 0.72;

function LayoutRenderer({ layout, curtain, before, after }: {
  layout: ViewLayout;
  curtain: number;
  before: React.RefObject<Mesh>;
  after: React.RefObject<Mesh>;
}) {
  useFrame(({ gl, scene, camera, size }) => {
    const cam = camera as PerspectiveCamera;
    const b = before.current;
    const a = after.current;
    gl.autoClear = false;
    gl.setScissorTest(false);
    gl.setViewport(0, 0, size.width, size.height);
    gl.clear();
    if (!b || !a) return;
    const draw = (mesh: Mesh, other: Mesh, x: number, w: number) => {
      if (w <= 0) return;
      gl.setScissor(x, 0, w, size.height);
      mesh.visible = true;
      other.visible = false;
      gl.render(scene, cam);
    };
    if (layout === 'single') {
      cam.aspect = size.width / size.height;
      cam.zoom = 1;
      cam.updateProjectionMatrix();
      b.visible = false;
      a.visible = true;
      gl.render(scene, cam);
      return;
    }
    gl.setScissorTest(true);
    if (layout === 'curtain') {
      cam.aspect = size.width / size.height;
      cam.zoom = 1;
      cam.updateProjectionMatrix();
      const x = Math.round(Math.min(1, Math.max(0, curtain)) * size.width);
      draw(b, a, 0, x);
      draw(a, b, x, size.width - x);
    } else {
      const half = size.width / 2;
      cam.aspect = half / size.height;
      // Each half is narrow; widen the shot so a profile view still fits. Both halves share it.
      cam.zoom = SPLIT_ZOOM;
      cam.updateProjectionMatrix();
      for (const [x, mesh, other] of [[0, b, a], [half, a, b]] as const) {
        gl.setViewport(x, 0, half, size.height);
        draw(mesh, other, x, half);
      }
    }
    gl.setScissorTest(false);
  }, 1);
  return null;
}

export function HeadViewer({ model, afterPositions, layout, curtain = 0.5, shading, camera, zoom, onBaseline, highlight = null, heatFull = null, boost = 1 }: ViewerProps) {
  const before = useRef<Mesh>(null);
  const after = useRef<Mesh>(null);
  // Nose tip (most forward vertex) in the normalised view space: the zoom focus.
  const { scale, offset } = useNormalisation(model.geometry);
  const focus = useMemo(() => {
    const p = model.geometry.attributes.position;
    let best = 0;
    for (let i = 1; i < p.count; i++) if (p.getZ(i) > p.getZ(best)) best = i;
    return new Vector3(p.getX(best), p.getY(best), p.getZ(best)).multiplyScalar(scale).add(offset);
  }, [model.geometry, scale, offset]);

  return (
    <Canvas
      className="head-canvas"
      camera={{ position: [0, 0, DEFAULT_DISTANCE], fov: 32, near: 0.05, far: 50 }}
      gl={{ alpha: true, antialias: true, preserveDrawingBuffer: true }}
      dpr={[1, 2]}
    >
      <StudioLights />
      <HeadPair data={model} afterPositions={afterPositions} shading={shading} onBaseline={onBaseline} splitRefs={{ before, after }} highlight={highlight} heatFull={heatFull} boost={boost} />
      {/* Pan: right drag / two-finger drag (TASK_PACKAGE_B). Camera presets re-centre the target. */}
      <OrbitControls makeDefault enablePan screenSpacePanning minDistance={MIN_DISTANCE} maxDistance={MAX_DISTANCE} />
      <CameraRig camera={camera} zoom={zoom} focus={focus} />
      <LayoutRenderer layout={layout} curtain={curtain} before={before} after={after} />
    </Canvas>
  );
}
