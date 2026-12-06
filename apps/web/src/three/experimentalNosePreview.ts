/**
 * Local-only experimental nose visual preview deformer built strictly from reconstructed
 * baseline vertices and the subject's unverified 13-point nasal landmark positions.
 *
 * Uses normalized demonstration magnitudes proportional to the reconstructed inter-alar span.
 * Never claims physical millimeter calibration (mmToWorld stays null) and never modifies
 * non-nasal facial vertices.
 */
import type { CoreKey, ToolParams } from '../studio/tools';
import type { DeformationBridge } from './DeformationBridge';
import type { BaselineMesh } from './HeadViewer';
import { LIMITS, type WidthSafetyReport } from './deform';
import { countFlippedFaces } from './exportGlb';

export interface ExperimentalLandmarkEntry {
  xyz: [number, number, number];
  review_status?: string;
}

export interface ExperimentalLandmarksJson {
  coordinate_system?: string;
  review_status?: string;
  production_allowed?: boolean;
  landmarks?: Record<string, ExperimentalLandmarkEntry>;
}

const REQUIRED_NOSE_KEYS = ['nasion', 'pronasale', 'subnasale', 'alare_left', 'alare_right'] as const;

type Vec3 = [number, number, number];

function readPt(doc: ExperimentalLandmarksJson, key: string): Vec3 | null {
  const row = doc.landmarks?.[key];
  if (!row || !Array.isArray(row.xyz) || row.xyz.length !== 3) return null;
  const [x, y, z] = row.xyz;
  if (![x, y, z].every((v) => typeof v === 'number' && Number.isFinite(v))) return null;
  return [x, y, z];
}

function smoothFalloff(dist: number, radius: number): number {
  if (radius <= 1e-8 || dist >= radius) return 0;
  const t = dist / radius;
  const c = 1 - t * t;
  return c * c;
}

function normSigned(val: number, key: keyof typeof LIMITS): number {
  const [lo, hi] = LIMITS[key];
  const scale = Math.max(Math.abs(lo), Math.abs(hi), 1e-6);
  return Math.max(-1, Math.min(1, val / scale));
}

function rotatePitchAround(px: number, py: number, pz: number, pivot: Vec3, rad: number): Vec3 {
  const ry = py - pivot[1];
  const rz = pz - pivot[2];
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  // Positive rotation lifts nasal tip (+Y, slight +Z pivot rotation around subnasale X-axis).
  return [px, pivot[1] + ry * c + rz * s, pivot[2] - ry * s + rz * c];
}

export function createExperimentalPreviewBridge(
  baseline: BaselineMesh,
  doc: ExperimentalLandmarksJson,
): DeformationBridge {
  const pts: Record<string, Vec3> = {};
  for (const key of REQUIRED_NOSE_KEYS) {
    const pt = readPt(doc, key);
    if (!pt) throw new Error(`eksik burun noktası: ${key}`);
    pts[key] = pt;
  }
  const nasion = pts.nasion;
  const pronasale = pts.pronasale;
  const subnasale = pts.subnasale;
  const alarLeft = pts.alare_left;
  const alarRight = pts.alare_right;
  const rhinion = readPt(doc, 'nose_rhinion') ?? [
    0.5 * (nasion[0] + pronasale[0]),
    0.55 * nasion[1] + 0.45 * pronasale[1],
    0.55 * nasion[2] + 0.45 * pronasale[2],
  ];
  const dorsumLower = readPt(doc, 'nose_dorsum_lower') ?? [
    0.5 * (rhinion[0] + pronasale[0]),
    0.5 * (rhinion[1] + pronasale[1]),
    0.5 * (rhinion[2] + pronasale[2]),
  ];
  const tipApex = readPt(doc, 'nose_tip_apex') ?? pronasale;
  const wingLeft = readPt(doc, 'alar_wing_left') ?? alarLeft;
  const wingRight = readPt(doc, 'alar_wing_right') ?? alarRight;

  const noseSpan = Math.max(
    Math.hypot(alarLeft[0] - alarRight[0], alarLeft[1] - alarRight[1], alarLeft[2] - alarRight[2]),
    0.015,
  );
  const noseHeight = Math.max(nasion[1] - subnasale[1], 0.02);
  const centerX = 0.5 * (alarLeft[0] + alarRight[0]);
  const minZ = Math.min(alarLeft[2], alarRight[2], subnasale[2]) - 0.18 * noseSpan;

  const pos = baseline.positions;
  const nVerts = Math.floor(pos.length / 3);

  const wDorsal = new Float32Array(nVerts);
  const wTip = new Float32Array(nVerts);
  const wAlarLeft = new Float32Array(nVerts);
  const wAlarRight = new Float32Array(nVerts);
  const wBridge = new Float32Array(nVerts);

  const rDorsal = Math.max(0.55 * noseHeight, 0.72 * noseSpan);
  const rTip = Math.max(0.46 * noseSpan, 0.30 * noseHeight);
  const rAlar = Math.max(0.38 * noseSpan, 0.24 * noseHeight);
  const rBridge = Math.max(0.48 * noseHeight, 0.65 * noseSpan);

  for (let i = 0; i < nVerts; i++) {
    const x = pos[i * 3];
    const y = pos[i * 3 + 1];
    const z = pos[i * 3 + 2];
    const dxCenter = Math.abs(x - centerX);
    if (
      dxCenter > 0.72 * noseSpan ||
      y > nasion[1] + 0.08 * noseHeight ||
      y < subnasale[1] - 0.10 * noseHeight ||
      z < minZ
    ) {
      continue;
    }

    // Strict perimeter envelope ensures zero displacement at orbital rims, lips, and cheeks.
    const envX = Math.max(0, 1 - Math.pow(dxCenter / (0.72 * noseSpan), 2));
    const envYTop = y <= nasion[1] ? 1 : Math.max(0, 1 - (y - nasion[1]) / (0.08 * noseHeight));
    const envYBot = y >= subnasale[1] ? 1 : Math.max(0, 1 - (subnasale[1] - y) / (0.10 * noseHeight));
    const envZ = Math.min(1, Math.max(0, (z - minZ) / (0.28 * noseSpan)));
    const envelope = envX * envYTop * envYBot * envZ;
    if (envelope <= 1e-4) continue;

    // Dorsal segment: segment-to-point distance from rhinion..dorsumLower.
    const sy = dorsumLower[1] - rhinion[1];
    const sz = dorsumLower[2] - rhinion[2];
    const sLen2 = sy * sy + sz * sz + 1e-8;
    const proj = Math.max(0, Math.min(1, ((y - rhinion[1]) * sy + (z - rhinion[2]) * sz) / sLen2));
    const cy = rhinion[1] + proj * sy;
    const cz = rhinion[2] + proj * sz;
    const distDorsal = Math.hypot((x - centerX) * 1.15, y - cy, (z - cz) * 0.75);
    const tipExclusion = smoothFalloff(Math.hypot(x - pronasale[0], y - pronasale[1], z - pronasale[2]), 0.30 * noseSpan);
    wDorsal[i] = Math.min(1, smoothFalloff(distDorsal, rDorsal) * envelope * (1 - 0.65 * tipExclusion));

    // Tip weight pinned to zero at subnasale pivot.
    const pivotDist = Math.hypot(x - subnasale[0], y - subnasale[1], z - subnasale[2]);
    const tipDist = Math.min(
      Math.hypot((x - pronasale[0]) * 1.1, y - pronasale[1], z - pronasale[2]),
      Math.hypot((x - tipApex[0]) * 1.1, y - tipApex[1], z - tipApex[2]),
    );
    const pivotRamp = Math.min(1, pivotDist / (0.14 * noseSpan));
    wTip[i] = Math.min(1, smoothFalloff(tipDist, rTip) * envelope * pivotRamp);

    // Alar wings (+X left, -X right in RH_Y_UP_Z_FORWARD), zero across centerline.
    const sideGate = Math.min(1, Math.max(0, (dxCenter - 0.10 * noseSpan) / (0.22 * noseSpan)));
    if (x > centerX) {
      const dL = Math.min(
        Math.hypot(x - alarLeft[0], y - alarLeft[1], z - alarLeft[2]),
        Math.hypot(x - wingLeft[0], y - wingLeft[1], z - wingLeft[2]),
      );
      wAlarLeft[i] = Math.min(1, smoothFalloff(dL, rAlar) * envelope * sideGate);
    } else if (x < centerX) {
      const dR = Math.min(
        Math.hypot(x - alarRight[0], y - alarRight[1], z - alarRight[2]),
        Math.hypot(x - wingRight[0], y - wingRight[1], z - wingRight[2]),
      );
      wAlarRight[i] = Math.min(1, smoothFalloff(dR, rAlar) * envelope * sideGate);
    }

    // Bridge sidewalls along nasion..rhinion..dorsumLower (disjoint from tip support).
    const bridgeProj = Math.max(0, Math.min(1, (y - dorsumLower[1]) / Math.max(nasion[1] - dorsumLower[1], 1e-4)));
    const by = dorsumLower[1] + bridgeProj * (nasion[1] - dorsumLower[1]);
    const bz = dorsumLower[2] + bridgeProj * (nasion[2] - dorsumLower[2]);
    const distBridge = Math.hypot((x - centerX) * 0.9, y - by, z - bz);
    wBridge[i] = Math.min(
      1,
      smoothFalloff(distBridge, rBridge) * envelope * sideGate * Math.max(0, 1 - 1.2 * wTip[i]),
    );
  }

  const regionCache = new Map<CoreKey, Float32Array>();
  const toolWeight = (key: CoreKey): Float32Array => {
    const hit = regionCache.get(key);
    if (hit) return hit;
    let out: Float32Array;
    if (key === 'dorsal_hump_mm') out = Float32Array.from(wDorsal);
    else if (key === 'tip_projection_mm' || key === 'tip_rotation_deg' || key === 'tip_width_mm') {
      out = Float32Array.from(wTip);
    } else if (key === 'bridge_width_mm') out = Float32Array.from(wBridge);
    else {
      out = new Float32Array(nVerts);
      for (let i = 0; i < nVerts; i++) out[i] = Math.min(1, wAlarLeft[i] + wAlarRight[i]);
    }
    regionCache.set(key, out);
    return out;
  };

  const evaluate = (base: Float32Array, params: Pick<ToolParams, CoreKey>, alpha: number): Float32Array => {
    const out = Float32Array.from(base);
    const fHump = normSigned(params.dorsal_hump_mm, 'dorsal_hump_mm') * alpha;
    const fProj = normSigned(params.tip_projection_mm, 'tip_projection_mm') * alpha;
    const rotRad = ((params.tip_rotation_deg * 0.75 * alpha) * Math.PI) / 180;
    const fTipW = normSigned(params.tip_width_mm, 'tip_width_mm') * alpha;
    const fAlarW = normSigned(params.alar_width_mm, 'alar_width_mm') * alpha;
    const fBridgeW = normSigned(params.bridge_width_mm, 'bridge_width_mm') * alpha;

    const maxHump = 0.14 * noseSpan;
    const maxProj = 0.16 * noseSpan;
    const maxTipW = 0.10 * noseSpan;
    const maxAlarW = 0.12 * noseSpan;
    const maxBridgeW = 0.08 * noseSpan;

    for (let i = 0; i < nVerts; i++) {
      const wd = wDorsal[i];
      const wt = wTip[i];
      const wal = wAlarLeft[i] + wAlarRight[i];
      const wb = wBridge[i];
      if (wd === 0 && wt === 0 && wal === 0 && wb === 0) continue;

      let x = base[i * 3];
      let y = base[i * 3 + 1];
      let z = base[i * 3 + 2];

      if (wt > 0 && Math.abs(rotRad) > 1e-6) {
        [x, y, z] = rotatePitchAround(x, y, z, subnasale, rotRad * wt);
      }
      z += maxProj * fProj * wt + maxHump * fHump * wd;
      y += 0.18 * maxHump * fHump * wd;

      const latSign = x > centerX ? 1 : x < centerX ? -1 : 0;
      if (latSign !== 0) {
        x += latSign * (maxTipW * fTipW * wt + maxAlarW * fAlarW * wal + maxBridgeW * fBridgeW * wb);
      }
      out[i * 3] = x;
      out[i * 3 + 1] = y;
      out[i * 3 + 2] = z;
    }
    return out;
  };

  const reason =
    'Deneysel yerel önizleme: 13 burun referans noktasıyla sınırlı normalize simülasyon (mm_to_world=null · cerrahi tahmin değildir).';

  return {
    available: true,
    source: 'experimental_preview',
    mmToWorld: null,
    reason,
    toolBlock: () => null,
    regionWeights: toolWeight,
    deformWithReport(base, params) {
      if (base.length !== nVerts * 3) throw new Error('Temel mesh vertex sayısı uyuşmuyor.');
      const changed =
        params.dorsal_hump_mm !== 0 ||
        params.tip_projection_mm !== 0 ||
        params.tip_rotation_deg !== 0 ||
        params.tip_width_mm !== 0 ||
        params.alar_width_mm !== 0 ||
        params.bridge_width_mm !== 0;
      if (!changed) return null;

      let alpha = 1.0;
      let candidate = evaluate(base, params, alpha);
      if (baseline.index && countFlippedFaces(base, candidate, baseline.index) > 0) {
        let lo = 0;
        let hi = 1;
        for (let step = 0; step < 12; step++) {
          const mid = 0.5 * (lo + hi);
          if (countFlippedFaces(base, evaluate(base, params, mid), baseline.index) === 0) {
            lo = mid;
          } else {
            hi = mid;
          }
        }
        alpha = lo;
        candidate = evaluate(base, params, alpha);
      }
      const report: WidthSafetyReport = {
        requested_width_mm: {
          tip_width_mm: params.tip_width_mm,
          alar_width_mm: params.alar_width_mm,
          bridge_width_mm: params.bridge_width_mm,
        },
        pair_min_fraction: alpha,
        triangle_fraction: alpha,
        attenuated: alpha < 0.999,
      };
      return { positions: candidate, report };
    },
    deform(base, params) {
      return this.deformWithReport(base, params)?.positions ?? null;
    },
  };
}
