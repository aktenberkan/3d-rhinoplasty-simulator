// One place that turns (result, params) into what both the studio and the compare page show:
// the loaded model, its deformation bridge and the current "after" positions. Mounted once in the
// app shell, so switching pages does not reload or re-hash the model.
import { useMemo } from 'react';
import { useSimulation } from '../state/simulationStore';
import { BONUS_KEYS, CORE_KEYS, type BonusKey, type CoreKey } from '../studio/tools';
import { applyBonus, buildBonusField, hasBonus, trianglesSafe, type BonusField } from './bonusTools';
import type { DeformationBridge } from './DeformationBridge';
import { DeformError, UnsafeDeformation, type WidthSafetyReport } from './deform';
import { buildSoftTissue, type SoftTissue } from './softTissue';
import type { BaselineMesh } from './HeadViewer';
import { LOCAL_MODEL_LABEL, useModelSource, type ModelSource, type ModelState } from './modelSource';
import { useDeformationBridge } from './useDeformationBridge';

export interface EditedModel {
  model: ModelState;
  source: ModelSource | null;
  /** Not a reconstruction of the user (demo head or template): always labelled as such. */
  isDemo: boolean;
  /** Badge text for that case ("Demo model • sentetik" / "Şablon model • kişiye özgü değil"). */
  localLabel: string | null;
  bridge: DeformationBridge;
  /** Deformed positions; null = same as baseline (no change, or deformation blocked). */
  afterPositions: Float32Array | null;
  /** Python-compatible error (scale_unavailable, symmetry_unavailable, …) for the current values. */
  deformError: string | null;
  safetyReport: (WidthSafetyReport & { whole_edit_fraction?: number }) | null;
}

export function useEditedModel(): EditedModel {
  const { result, params, softTissue } = useSimulation();
  const model = useModelSource(result);
  const source = model.status === 'ready' ? model.source : null;
  const isDemo = source?.kind === 'demo' || source?.kind === 'template';
  const localLabel = source ? LOCAL_MODEL_LABEL[source.kind] : null;

  // Baseline straight from the parsed (never mutated) geometry, in GLB vertex order.
  const baseline = useMemo<BaselineMesh | null>(
    () =>
      source
        ? {
            positions: Float32Array.from(source.geometry.attributes.position.array as ArrayLike<number>),
            index: source.geometry.index?.array ?? null,
          }
        : null,
    [source],
  );
  const bridge = useDeformationBridge(result, baseline, source);

  // The six contract tools go through deform.ts; the six bonus tools add preview fields on top.
  const coreKey = CORE_KEYS.map((k) => params[k]).join('|');
  const coreParams = useMemo(
    () => Object.fromEntries(CORE_KEYS.map((k) => [k, params[k]])) as Record<CoreKey, number>,
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [coreKey],
  );
  const bonusKey = BONUS_KEYS.map((k) => params[k]).join('|');
  const bonusParams = useMemo(
    () => Object.fromEntries(BONUS_KEYS.map((k) => [k, params[k]])) as Record<BonusKey, number>,
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [bonusKey],
  );
  const bonusField = useMemo<BonusField | null>(() => {
    if (!baseline || !bridge.available) return null;
    const dorsal = bridge.regionWeights('dorsal_hump_mm'), tip = bridge.regionWeights('tip_projection_mm');
    const alar = bridge.regionWeights('alar_width_mm'), br = bridge.regionWeights('bridge_width_mm');
    if (!dorsal || !tip || !alar || !br) return null;
    return buildBonusField(baseline.positions, { dorsal, tip, alar, bridge: br }, bridge.mmToWorld);
  }, [baseline, bridge]);

  // Skin around the nose (built once per model): needs the nose masks, triangles and a mm scale.
  const tissue = useMemo<SoftTissue | null>(() => {
    if (!baseline?.index || !bridge.available || !bridge.mmToWorld) return null;
    const nose = new Float32Array(baseline.positions.length / 3);
    for (const key of ['dorsal_hump_mm', 'tip_projection_mm', 'alar_width_mm', 'bridge_width_mm'] as const) {
      const w = bridge.regionWeights(key);
      if (!w) return null;
      for (let i = 0; i < nose.length; i++) nose[i] = Math.min(1, nose[i] + w[i]);
    }
    return buildSoftTissue(baseline.positions, baseline.index, nose, bridge.mmToWorld);
  }, [baseline, bridge]);

  // Recomputed from the baseline + full parameter set on every change (never cumulative).
  // A combination the mesh guard rejects is not dropped: the whole edit is scaled down to the
  // largest fraction the guard accepts (bisection), and the fraction is reported.
  const { afterPositions, deformError, safetyReport } = useMemo(() => {
    if (!baseline) return { afterPositions: null, deformError: null, safetyReport: null };
    const scaled = (f: number) => Object.fromEntries(CORE_KEYS.map((k) => [k, coreParams[k] * f])) as Record<CoreKey, number>;
    try {
      let fraction = 1;
      let deformed: ReturnType<typeof bridge.deformWithReport>;
      try {
        deformed = bridge.deformWithReport(baseline.positions, coreParams);
      } catch (e) {
        if (!(e instanceof UnsafeDeformation)) throw e;
        let lo = 0, hi = 1, best: ReturnType<typeof bridge.deformWithReport> = null;
        for (let it = 0; it < 12; it++) {
          const mid = (lo + hi) / 2;
          try { best = bridge.deformWithReport(baseline.positions, scaled(mid)); lo = mid; } catch { hi = mid; }
        }
        if (!best || lo <= 0) throw e;
        deformed = best; fraction = lo;
      }
      let positions = deformed?.positions ?? null;
      if (bonusField && hasBonus(bonusParams) && baseline.index) {
        const from = positions ?? baseline.positions;
        let f = 1, out = applyBonus(from, bonusField, bonusParams, 1);
        if (!trianglesSafe(baseline.positions, out, baseline.index)) {
          let lo = 0, hi = 1;
          for (let it = 0; it < 10; it++) {
            const mid = (lo + hi) / 2;
            if (trianglesSafe(baseline.positions, applyBonus(from, bonusField, bonusParams, mid), baseline.index)) lo = mid; else hi = mid;
          }
          f = lo; out = applyBonus(from, bonusField, bonusParams, f);
        }
        positions = out; fraction = Math.min(fraction, f);
      }
      if (positions && softTissue && tissue) positions = tissue.apply(baseline.positions, positions);
      const base = deformed?.report ?? { requested_width_mm: { tip_width_mm: 0, alar_width_mm: 0, bridge_width_mm: 0 }, pair_min_fraction: 1, triangle_fraction: 1, attenuated: false };
      const report = fraction < 1 ? { ...base, attenuated: true, whole_edit_fraction: fraction } : deformed?.report ?? null;
      return { afterPositions: positions, deformError: null, safetyReport: report };
    } catch (e) {
      const msg = e instanceof DeformError ? `${e.code}: ${e.message}` : String(e);
      return { afterPositions: null, deformError: msg, safetyReport: null };
    }
  }, [bridge, baseline, coreParams, bonusParams, bonusField, softTissue, tissue]);

  return { model, source, isDemo, localLabel, bridge, afterPositions, deformError, safetyReport };
}
