// Seam between the slider UI and the nose deformation.
//
// docs/frontend-backend-handoff.md: there is no HTTP deformation endpoint; Person 2 ports the
// Python method (geometry/deform.py, including the width-safety stage) into this bridge and checks
// it against Python output. The port lives in deform.ts and is checked by `npm run parity`. Masks, pivot, centerline and
// width pairs come from Person 3's artifacts (nose_regions.json + nose_regions.npz); the frontend
// never invents anatomy for a real model.

import type { CoreKey, ToolParams } from '../studio/tools';
import { applyNoseModificationsWithReport, type DeformReport, type RegionMasks } from './deform';

export interface DeformResult {
  positions: Float32Array;
  /** Width safety diagnostics: nominal request vs. what was applied. */
  report: DeformReport;
}

export interface DeformationBridge {
  /** Masks are bound: slider values change the "after" mesh. */
  readonly available: boolean;
  /** Turkish note for the panel: why it is unavailable, or what it is running on. */
  readonly reason: string;
  /** 'mock' = demo head with hand-placed demo masks; 'api' = real artifacts. */
  readonly source: 'mock' | 'api' | null;
  /** World units per mm; null = not calibrated (mm tools locked, rotation only). */
  readonly mmToWorld: number | null;
  /** Why a single tool cannot be moved right now (null = usable). */
  toolBlock(key: CoreKey): string | null;
  /**
   * Deformed positions recomputed from the immutable baseline with all six values (never
   * cumulative), with the width-safety report. Null = show the baseline unchanged.
   * Throws DeformError (scale_unavailable, symmetry_unavailable, unsafe_deformation, invalid).
   */
  deform(baseline: Float32Array, params: Pick<ToolParams, CoreKey>): DeformResult | null;
}

export function pendingBridge(reason: string): DeformationBridge {
  return { available: false, reason, source: null, mmToWorld: null, toolBlock: () => null, deform: () => null };
}

const WIDTH_KEYS: readonly CoreKey[] = ['tip_width_mm', 'alar_width_mm', 'bridge_width_mm'];

export function createLocalBridge(
  masks: RegionMasks,
  /** Triangle indices in GLB order (the safety stage checks every face). */
  faces: ArrayLike<number>,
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
      if (key.endsWith('_mm') && mmToWorld === null) return 'Ölçek kalibre edilmedi (mm_to_world yok): mm araçları kapalı.';
      if (WIDTH_KEYS.includes(key) && !masks.widthSymmetryVerified) return 'Sağ/sol eş vertex çiftleri (width_pairs) yok: genişlik araçları kapalı.';
      return null;
    },
    deform: (baseline, params) => applyNoseModificationsWithReport(baseline, faces, masks, params, mmToWorld),
  };
}
