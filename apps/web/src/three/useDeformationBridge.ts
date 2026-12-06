import { useEffect, useState } from 'react';
import { fileUrl } from '../api/client';
import type { ReconstructionResult } from '../types/contracts';
import { createLocalBridge, pendingBridge, type DeformationBridge } from './DeformationBridge';
import { createDemoRegions, DEMO_MM_TO_WORLD } from './demoHead';
import { bindRegionMasks, MASK_NAMES } from './deform';
import { createExperimentalPreviewBridge, type ExperimentalLandmarksJson } from './experimentalNosePreview';
import { meshIdentity } from './fingerprint';
import type { BaselineMesh } from './HeadViewer';
import { templateRegionInput } from './headTemplate';
import type { ModelSource } from './modelSource';
import { readNpz } from './npz';

const LOADING = pendingBridge('Model yükleniyor…');

async function fetchOk(path: string) {
  const res = await fetch(fileUrl(path));
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return res;
}

/** nose_regions.json as written by the AI adapter (docs/ai-backend-handoff.md). */
interface NoseRegionsJson {
  coordinate_system: string;
  vertex_order_hash: string;
  topology_id: string;
  pivot: number[];
  centerline_x: number;
  width_pairs?: Array<[number, number]> | null;
  width_fixed_vertices?: number[];
}

async function loadApiBridge(result: ReconstructionResult, baseline: BaselineMesh): Promise<DeformationBridge> {
  const regionsPath = result.artifacts?.nose_regions;
  const masksPath = result.artifacts?.masks;
  if (!regionsPath || !masksPath) return pendingBridge('Sonuçta burun maskeleri yok (nose_regions / masks). Model değiştirilemez.');
  if (!baseline.index) return pendingBridge('Model indeksli değil; maskeler bağlanamaz.');

  const [regions, npz] = await Promise.all([
    fetchOk(regionsPath).then((r) => r.json() as Promise<NoseRegionsJson>),
    fetchOk(masksPath).then((r) => r.arrayBuffer()).then(readNpz),
  ]);
  if (regions.coordinate_system !== 'RH_Y_UP_Z_FORWARD') throw new Error('nose_regions: unexpected coordinate_system');
  // The masks are only valid for the exact buffers they were bound to (same check as Python).
  const [vh, th] = await meshIdentity(baseline.positions, baseline.index);
  if (vh !== regions.vertex_order_hash || th !== regions.topology_id) {
    throw new Error('GLB tepe sırası/topolojisi maskelerle eşleşmiyor (vertex_order_hash / topology_id)');
  }
  const weights = Object.fromEntries(
    MASK_NAMES.map((k) => {
      if (!npz[k]) throw new Error(`nose_regions.npz: ${k} eksik`);
      return [k, npz[k]];
    }),
  );
  const masks = bindRegionMasks(baseline.positions, {
    weights,
    pivot: regions.pivot,
    centerlineX: regions.centerline_x,
    widthPairs: regions.width_pairs ?? null,
    widthFixedVertices: regions.width_fixed_vertices,
  }, baseline.index);
  return createLocalBridge(masks, result.model?.scale.mm_to_world ?? null, 'api');
}

/**
 * Builds the bridge once the baseline mesh is loaded: the template sidecar or demo masks in mock
 * mode, artifacts in API mode.
 */
export function useDeformationBridge(
  result: ReconstructionResult | null,
  baseline: BaselineMesh | null,
  source: ModelSource | null,
): DeformationBridge {
  const kind = source?.kind ?? null;
  const template = source?.template ?? null;
  const [state, setState] = useState<{ baseline: BaselineMesh | null; result: ReconstructionResult | null; source: ModelSource | null; bridge: DeformationBridge }>({ baseline: null, result: null, source: null, bridge: LOADING });

  useEffect(() => {
    const setBridge = (bridge: DeformationBridge) => setState({ baseline, result, source, bridge });
    if (!baseline) {
      setBridge(LOADING);
      return;
    }
    if (kind === 'template' && template) {
      try {
        if (!baseline.index) throw new Error('template is not indexed');
        const masks = bindRegionMasks(baseline.positions, templateRegionInput(template, baseline.positions), baseline.index);
        // The sidecar's scale is valid for this template only, never for a reconstruction.
        setBridge(createLocalBridge(masks, template.mm_to_world, 'template'));
      } catch (e) {
        setBridge(pendingBridge('Şablon maskeleri bağlanamadı: ' + (e as Error).message));
      }
      return;
    }
    if (kind === 'demo') {
      if (!baseline.index) { setBridge(pendingBridge('İndeksli baseline gerekli.')); return; }
      try {
        setBridge(createLocalBridge(bindRegionMasks(baseline.positions, createDemoRegions(baseline.positions), baseline.index!), DEMO_MM_TO_WORLD, 'mock'));
      } catch (e) {
        setBridge(pendingBridge('Demo maskeleri bağlanamadı: ' + (e as Error).message));
      }
      return;
    }
    if (!result) return;
    if (result.experimental) {
      const lmPath = result.artifacts?.landmarks;
      if (!lmPath) {
        setBridge(
          pendingBridge(
            result.experimental.readonly_reason ??
              'Deneysel önizleme salt-okunurdur: burun referans noktaları yok.',
          ),
        );
        return;
      }
      let alive = true;
      setBridge(pendingBridge('Deneysel burun önizleme noktaları yükleniyor…'));
      fetchOk(lmPath)
        .then((r) => r.json() as Promise<ExperimentalLandmarksJson>)
        .then((doc) => alive && setBridge(createExperimentalPreviewBridge(baseline, doc)))
        .catch((e: Error) => alive && setBridge(pendingBridge('Burun önizlemesi başlatılamadı: ' + e.message)));
      return () => {
        alive = false;
      };
    }
    if (result.capabilities?.editable_mesh === false) {
      setBridge(
        pendingBridge('Model salt-okunurdur: onaylı burun maskeleri yok.'),
      );
      return;
    }
    let alive = true;
    setBridge(pendingBridge('Burun maskeleri yükleniyor…'));
    loadApiBridge(result, baseline)
      .then((b) => alive && setBridge(b))
      .catch((e: Error) => alive && setBridge(pendingBridge('Maskeler bağlanamadı: ' + e.message)));
    return () => {
      alive = false;
    };
  }, [result, baseline, source, kind, template]);

  // Effects run after render: never expose masks from a previous model for even one frame.
  return state.baseline === baseline && state.result === result && state.source === source ? state.bridge : LOADING;
}
