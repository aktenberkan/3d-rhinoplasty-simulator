// Seam between the slider UI and the nose deformation.
//
// docs/frontend-backend-handoff.md: there is no HTTP deformation endpoint; Person 2 ports the
// Python formulas (geometry/deform.py) into this bridge and checks them against Python output.
// The port lives in deform.ts and is checked by `npm run parity`. Masks, pivot, centerline and
// width pairs come from Person 3's artifacts (nose_regions.json + nose_regions.npz); the frontend
// never invents anatomy for a real model.

import type { CoreKey, ToolParams } from '../studio/tools';
import { applyNoseModifications, applyNoseModificationsWithReport, type RegionMasks, type WidthSafetyReport } from './deform';

export interface DeformationBridge {
  /** Masks are bound: slider values change the "after" mesh. */
  readonly available: boolean;
  readonly mmToWorld: number | null;
  /** Turkish note for the panel: why it is unavailable, or what it is running on. */
  readonly reason: string;
  /** 'mock' = demo head with hand-placed demo masks; 'api' = real artifacts. */
  readonly source: 'mock' | 'api' | null;
  /** Why a single tool cannot be moved right now (null = usable). */
  toolBlock(key: CoreKey): string | null;
  /**
   * Deformed positions recomputed from the immutable baseline with all six values (never
   * cumulative). Null = show the baseline unchanged. Throws DeformError on invalid input.
   */
  deform(baseline: Float32Array, params: Pick<ToolParams, CoreKey>): Float32Array | null;
  deformWithReport(baseline: Float32Array, params: Pick<ToolParams, CoreKey>): { positions: Float32Array; report: WidthSafetyReport } | null;
}

export function pendingBridge(reason: string): DeformationBridge {
  return { available: false, reason, source: null, mmToWorld: null, toolBlock: () => reason, deform: () => null, deformWithReport: () => null };
}

const WIDTH_KEYS: readonly CoreKey[] = ['tip_width_mm', 'alar_width_mm', 'bridge_width_mm'];

export function createLocalBridge(
  masks: RegionMasks,
  mmToWorld: number | null,
  source: 'mock' | 'api',
): DeformationBridge {
  const reason =
    source === 'mock'
      ? 'Mock: demo kafa ve elle yerleştirilmiş demo maskeler. Gerçek burun bölgeleri değil.'
      : 'Burun maskeleri bağlandı (nose_regions). Değerler orijinal modelden yeniden hesaplanır.';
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
    deform: (baseline, params) => applyNoseModifications(baseline, masks, params, mmToWorld),
    deformWithReport: (baseline, params) => applyNoseModificationsWithReport(baseline, masks, params, mmToWorld),
  };
}
