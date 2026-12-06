// Seam between the slider UI and the nose deformation.
//
// docs/frontend-backend-handoff.md: there is no HTTP deformation endpoint; Person 2 ports the
// Python formulas (geometry/deform.py) into this bridge and checks them against Python output.
// The port lives in deform.ts and is checked by `npm run parity`. Masks, pivot, centerline and
// width pairs come from Person 3's artifacts (nose_regions.json + nose_regions.npz); the frontend
// never invents anatomy for a real model.

import type { CoreKey, ToolParams } from '../studio/tools';
import { applyNoseModifications, applyNoseModificationsWithReport, type MaskName, type RegionMasks, type WidthSafetyReport } from './deform';

export interface DeformationBridge {
  /** Masks are bound: slider values change the "after" mesh. */
  readonly available: boolean;
  readonly mmToWorld: number | null;
  /** Turkish note for the panel: why it is unavailable, or what it is running on. */
  readonly reason: string;
  /** 'mock' = demo head with hand-placed demo masks; 'template' = template sidecar; 'api' = real artifacts. */
  readonly source: 'mock' | 'template' | 'api' | 'experimental_preview' | null;
  /** Why a single tool cannot be moved right now (null = usable). */
  toolBlock(key: CoreKey): string | null;
  /** Per-vertex weight (0..1) of the region a tool moves, for the on-model highlight; null = unknown. */
  regionWeights(key: CoreKey): Float32Array | null;
  /**
   * Deformed positions recomputed from the immutable baseline with all six values (never
   * cumulative). Null = show the baseline unchanged. Throws DeformError on invalid input.
   */
  deform(baseline: Float32Array, params: Pick<ToolParams, CoreKey>): Float32Array | null;
  deformWithReport(baseline: Float32Array, params: Pick<ToolParams, CoreKey>): { positions: Float32Array; report: WidthSafetyReport } | null;
}

export function pendingBridge(reason: string): DeformationBridge {
  return { available: false, reason, source: null, mmToWorld: null, toolBlock: () => reason, regionWeights: () => null, deform: () => null, deformWithReport: () => null };
}

const WIDTH_KEYS: readonly CoreKey[] = ['tip_width_mm', 'alar_width_mm', 'bridge_width_mm'];

/** Which deform.ts masks each tool moves (same mapping as geometry/deform.py). */
const TOOL_MASKS: Record<CoreKey, readonly MaskName[]> = {
  dorsal_hump_mm: ['dorsal_hump'],
  tip_projection_mm: ['tip'],
  tip_rotation_deg: ['tip'],
  tip_width_mm: ['tip'],
  alar_width_mm: ['alar_left', 'alar_right'],
  bridge_width_mm: ['bridge'],
};

export function createLocalBridge(
  masks: RegionMasks,
  mmToWorld: number | null,
  source: 'mock' | 'template' | 'api',
): DeformationBridge {
  const reason =
    source === 'mock'
      ? 'Mock: demo kafa ve elle yerleştirilmiş demo maskeler. Gerçek burun bölgeleri değil.'
      : source === 'template'
        ? 'Şablon model: genel bir kafa şablonu ve onun burun bölgeleri. Kişiye özgü değil; ölçek yalnızca bu şablon için geçerli.'
        : 'Burun maskeleri bağlandı (nose_regions). Değerler orijinal modelden yeniden hesaplanır.';
  const regionCache = new Map<CoreKey, Float32Array>();
  return {
    available: true,
    reason,
    source,
    mmToWorld,
    toolBlock(key) {
      // Handoff: "Disable nonzero mm edits when coefficient is null"; rotation is degree-only.
      if (key.endsWith('_mm') && (mmToWorld === null || !Number.isFinite(mmToWorld) || mmToWorld <= 0)) return 'Ölçek kalibre edilmedi (mm_to_world yok): mm araçları kapalı.';
      if (WIDTH_KEYS.includes(key) && !masks.widthSymmetryVerified) return 'Sağ/sol eş vertex çiftleri (width_pairs) yok: genişlik araçları kapalı.';
      return null;
    },
    regionWeights(key) {
      const cached = regionCache.get(key);
      if (cached) return cached;
      const w = masks.weights; // defensive copies: read once per tool, then cached
      const out = new Float32Array(masks.count);
      for (const name of TOOL_MASKS[key]) {
        const m = w[name];
        for (let i = 0; i < out.length; i++) out[i] = Math.min(1, out[i] + m[i]);
      }
      regionCache.set(key, out);
      return out;
    },
    deform: (baseline, params) => applyNoseModifications(baseline, masks, params, mmToWorld),
    deformWithReport: (baseline, params) => applyNoseModificationsWithReport(baseline, masks, params, mmToWorld),
  };
}
