// One place that turns (result, params) into what both the studio and the compare page show:
// the loaded model, its deformation bridge and the current "after" positions. Mounted once in the
// app shell, so switching pages does not reload or re-hash the model.
import { useMemo } from 'react';
import { useSimulation } from '../state/simulationStore';
import { CORE_KEYS, type CoreKey } from '../studio/tools';
import type { DeformationBridge } from './DeformationBridge';
import { DeformError, type DeformReport } from './deform';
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
  /** Python-compatible error (scale_unavailable, symmetry_unavailable, unsafe_deformation, …). */
  deformError: string | null;
  /** Width-safety diagnostics of the current "after" mesh (null when nothing was deformed). */
  deformReport: DeformReport | null;
}

export function useEditedModel(): EditedModel {
  const { result, params } = useSimulation();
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

  // Recomputed from the baseline + full parameter set on every change (never cumulative).
  const { afterPositions, deformError, deformReport } = useMemo(() => {
    const none = { afterPositions: null, deformError: null, deformReport: null };
    if (!baseline) return none;
    try {
      const r = bridge.deform(baseline.positions, coreParams);
      return r ? { afterPositions: r.positions, deformError: null, deformReport: r.report } : none;
    } catch (e) {
      // Same codes as Python; the "after" mesh then stays the unchanged baseline.
      const msg = e instanceof DeformError ? `${e.code}: ${e.message}` : String(e);
      return { afterPositions: null, deformError: msg, deformReport: null };
    }
  }, [bridge, baseline, coreParams]);

  return { model, source, isDemo, localLabel, bridge, afterPositions, deformError, deformReport };
}
