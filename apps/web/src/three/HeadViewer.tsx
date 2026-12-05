import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { useEffect, useLayoutEffect, useMemo, useRef } from 'react';
import {
  Box3,
  BufferGeometry,
  Mesh,
  MeshStandardMaterial,
  Spherical,
  Sphere,
  Vector3,
  type Material,
  type PerspectiveCamera,
} from 'three';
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
}

const DEFAULT_DISTANCE = 3;
const MIN_DISTANCE = 1.4;
const MAX_DISTANCE = 7;
const TRANSITION_MS = 300;
const ORIGIN = new Vector3(0, 0, 0);

/** Center and scale to radius 1 via the parent transform only: vertex data and order stay untouched. */
function useNormalisation(geometry: BufferGeometry) {
  return useMemo(() => {
    geometry.computeBoundingBox();
    const box = geometry.boundingBox ?? new Box3();
    const sphere = box.getBoundingSphere(new Sphere());
    const scale = sphere.radius > 0 ? 1 / sphere.radius : 1;
    return { scale, offset: sphere.center.clone().multiplyScalar(-scale) };
  }, [geometry]);
}

/** Wireframe drawn from the mesh's own (live) position attribute, so it follows the deformation. */
function Wire({ geometry, edges }: { geometry: BufferGeometry; edges: ReturnType<typeof quadEdgeIndex> }) {
  const lines = useMemo(() => {
    const g = new BufferGeometry();
    g.setAttribute('position', geometry.attributes.position);
    g.setIndex(edges);
    return g;
  }, [geometry, edges]);
  useEffect(() => () => lines.dispose(), [lines]);
  return (
    <lineSegments geometry={lines} frustumCulled={false} renderOrder={1}>
      <lineBasicMaterial color="#1F2A30" transparent opacity={0.28} depthWrite={false} />
    </lineSegments>
  );
}

function HeadPair({ data, afterPositions, shading, onBaseline, splitRefs }: {
  data: HeadMeshData;
  afterPositions: Float32Array | null;
  shading: Shading;
  onBaseline?(mesh: BaselineMesh): void;
  splitRefs: { before: React.RefObject<Mesh>; after: React.RefObject<Mesh> };
}) {
  const { scale, offset } = useNormalisation(data.geometry);
  const baseline = useMemo(
    () => Float32Array.from(data.geometry.attributes.position.array as ArrayLike<number>),
    [data.geometry],
  );
  // Independent copy for "after"; the loaded geometry stays the untouched "before".
  const afterGeometry = useMemo(() => data.geometry.clone(), [data.geometry]);
  useEffect(() => () => afterGeometry.dispose(), [afterGeometry]);
  const baselineNormals = useMemo(
    () => (data.geometry.attributes.normal ? Float32Array.from(data.geometry.attributes.normal.array as ArrayLike<number>) : null),
    [data.geometry],
  );
  const groups = useMemo(() => seamGroups(baseline, baselineNormals), [baseline, baselineNormals]);
  const edges = useMemo(
    () => (shading === 'wire' && data.geometry.index ? quadEdgeIndex(data.geometry.index.array, baseline) : null),
    [shading, data.geometry, baseline],
  );
  // Polygon offset pushes the surface back a little so wire lines are not z-fighting with it.
  const clay = useMemo(
    () => new MeshStandardMaterial({ color: '#D4D6D8', roughness: 0.88, metalness: 0, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }),
    [],
  );
  useEffect(() => () => clay.dispose(), [clay]);
  const material = shading === 'texture' ? data.material : clay;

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
        {edges && <Wire geometry={data.geometry} edges={edges} />}
      </mesh>
      <mesh ref={splitRefs.after} geometry={afterGeometry} material={material}>
        {edges && <Wire geometry={afterGeometry} edges={edges} />}
      </mesh>
    </group>
  );
}

/**
 * Animates to camera presets along the sphere (no pass through the model) and handles zoom.
 * With pan enabled the orbit target can move off the origin: presets bring it back to the
 * centre, zoom keeps it and only changes the distance to it.
 */
function CameraRig({ camera: camReq, zoom }: { camera: Request<CameraKey>; zoom: Request<number> }) {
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
    startTo(new Vector3(...preset.position), distance, ORIGIN);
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
    const offset = camera.position.clone().sub(target());
    const d = zoom.value === 0 ? DEFAULT_DISTANCE : offset.length() * zoom.value;
    startTo(offset, Math.min(MAX_DISTANCE, Math.max(MIN_DISTANCE, d)), zoom.value === 0 ? ORIGIN : target());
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

export function HeadViewer({ model, afterPositions, layout, curtain = 0.5, shading, camera, zoom, onBaseline }: ViewerProps) {
  const before = useRef<Mesh>(null);
  const after = useRef<Mesh>(null);

  return (
    <Canvas
      className="head-canvas"
      camera={{ position: [0, 0, DEFAULT_DISTANCE], fov: 32, near: 0.05, far: 50 }}
      gl={{ alpha: true, antialias: true, preserveDrawingBuffer: true }}
      dpr={[1, 2]}
    >
      <hemisphereLight args={['#FFFFFF', '#B8C2C8', 0.35]} />
      <ambientLight intensity={0.35} />
      <directionalLight position={[2, 3, 4]} intensity={1.0} />
      <directionalLight position={[-3, 1, 2]} intensity={0.45} />
      <directionalLight position={[0, -3, 1]} intensity={0.2} />
      <HeadPair data={model} afterPositions={afterPositions} shading={shading} onBaseline={onBaseline} splitRefs={{ before, after }} />
      {/* Pan: right drag / two-finger drag (TASK_PACKAGE_B). Camera presets re-centre the target. */}
      <OrbitControls makeDefault enablePan screenSpacePanning minDistance={MIN_DISTANCE} maxDistance={MAX_DISTANCE} />
      <CameraRig camera={camera} zoom={zoom} />
      <LayoutRenderer layout={layout} curtain={curtain} before={before} after={after} />
    </Canvas>
  );
}
