// One place that turns (result, params) into what both the studio and the compare page show:
// the loaded model, its deformation bridge and the current "after" positions. Mounted once in the
// app shell, so switching pages does not reload or re-hash the model.
import { useMemo } from 'react';
import { useSimulation } from '../state/simulationStore';
import { CORE_KEYS, type CoreKey } from '../studio/tools';
import type { DeformationBridge } from './DeformationBridge';
import { DeformError, type WidthSafetyReport } from './deform';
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
  safetyReport: WidthSafetyReport | null;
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

  // Only the six contract tools deform the mesh; bonus tools are UI-only for now.
  const coreKey = CORE_KEYS.map((k) => params[k]).join('|');
  const coreParams = useMemo(
    () => Object.fromEntries(CORE_KEYS.map((k) => [k, params[k]])) as Record<CoreKey, number>,
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [coreKey],
  );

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
  const { afterPositions, deformError, safetyReport } = useMemo(() => {
    if (!baseline) return { afterPositions: null, deformError: null, safetyReport: null };
    try {
      const deformed = bridge.deformWithReport(baseline.positions, coreParams);
      const positions = deformed && softTissue && tissue ? tissue.apply(baseline.positions, deformed.positions) : deformed?.positions;
      return { afterPositions: positions ?? null, deformError: null, safetyReport: deformed?.report ?? null };
    } catch (e) {
      const msg = e instanceof DeformError ? `${e.code}: ${e.message}` : String(e);
      return { afterPositions: null, deformError: msg, safetyReport: null };
    }
  }, [bridge, baseline, coreParams, softTissue, tissue]);

  return { model, source, isDemo, localLabel, bridge, afterPositions, deformError, safetyReport };
}
