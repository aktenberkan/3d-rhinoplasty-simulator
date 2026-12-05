import { Camera, FlaskConical, GitCompareArrows, Info, Lock, RefreshCw, RotateCcw, TriangleAlert, Unplug } from 'lucide-react';
import { useState } from 'react';
import { useSimulation } from '../../state/simulationStore';
import {
  BONUS_KEYS,
  CORE_KEYS,
  TOOL_BY_KEY,
  TOOLS,
  formatValue,
  isNearLimit,
  safeRange,
  type ToolDef,
  type CoreKey,
  type ToolKey,
} from '../../studio/tools';
import type { CameraKey } from '../../three/cameraPresets';
import { PRESET_BY_KEY } from '../../three/cameraPresets';
import type { DeformationBridge } from '../../three/DeformationBridge';
import { AttenuationNote, DeformErrorNote } from '../../components/DeformNotes';
import type { WidthSafetyReport } from '../../three/deform';
import type { SourceKind } from '../../three/modelSource';

/** Whose nose the sliders start from, by model kind. */
const START_TEXT: Record<SourceKind, string> = {
  api: 'kişinin kendi burnu',
  template: 'şablon modelin burnu (kişiye özgü değil)',
  demo: 'demo modelin burnu (sentetik)',
};

function ToolSlider({ tool, onActivate, onSelect, blocked }: {
  tool: ToolDef;
  onActivate(cam: CameraKey): void;
  onSelect?(key: ToolKey | null): void;
  blocked: string | null;
}) {
  const { params, setParam, commitSnapshot } = useSimulation();
  const v = params[tool.key];
  const near = isNearLimit(tool, v);
  const safe = safeRange(tool);
  const pct = (x: number) => ((x - tool.min) / (tool.max - tool.min)) * 100;
  const cls = ['slider-item', v !== 0 && 'modified', near && 'near-limit', blocked && 'blocked'].filter(Boolean).join(' ');

  // One undo snapshot per gesture, and jump to the tool's reference view.
  const begin = () => {
    commitSnapshot();
    onActivate(tool.refCam);
  };

  return (
    <div className={cls}>
      <div className="slider-top">
        <label htmlFor={'tool-' + tool.key}>{tool.label}</label>
        <span className="slider-ref-cam" title={`Referans görünüm: ${tool.refLabel}`}>
          <Camera aria-hidden /> {tool.refLabel}
        </span>
        <span className="slider-val-badge">{formatValue(tool, v)}</span>
      </div>
      <div className="slider-row">
        <span className="slider-limit">{formatValue(tool, tool.min)}</span>
        <div className="slider-track">
          <input
            id={'tool-' + tool.key}
            type="range"
            min={tool.min}
            max={tool.max}
            step={tool.step}
            value={v}
            disabled={!!blocked}
            title={blocked ?? undefined}
            onPointerDown={begin}
            onFocus={() => onSelect?.(tool.key)}
            // Window switches also blur; keep the highlight then, clear it only when focus moves on in the page.
            onBlur={() => document.hasFocus() && onSelect?.(null)}
            onKeyDown={(e) => {
              if (!e.repeat && (e.key.startsWith('Arrow') || ['Home', 'End', 'PageUp', 'PageDown'].includes(e.key))) begin();
            }}
            onChange={(e) => setParam(tool.key, Number(e.target.value))}
          />
          {!tool.noGuard && (
            <div
              className="slider-safe-band"
              title={`Önerilen aralık: ${formatValue(tool, safe.min)} … ${formatValue(tool, safe.max)}`}
            >
              <span style={{ left: pct(safe.min) + '%', right: 100 - pct(safe.max) + '%' }} />
              {tool.min < 0 && tool.max > 0 && <i className="slider-zero" style={{ left: pct(0) + '%' }} />}
            </div>
          )}
        </div>
        <span className="slider-limit">{formatValue(tool, tool.max)}</span>
      </div>
      {blocked && (
        <div className="slider-blocked">
          <Lock aria-hidden />
          <span>{blocked}</span>
        </div>
      )}
      <div className="slider-warn">
        <TriangleAlert aria-hidden />
        <span>{tool.safeNote ?? 'Aralığın ucunda: makul anatomi için referans görünümde kontrol edin.'}</span>
      </div>
    </div>
  );
}

const HOW_IT_WORKS =
  'Genişlik araçları sağ ve sol tarafa aynı anda, simetrik uygulanır. Her değişiklik orijinal modelden yeniden hesaplanır; değerler üst üste binmez.';

/** Deck: "Kemer −8,3 mm: kemer alındı, burun sırtı düzleşti." */
function ChangeCaption({ modelKind }: { modelKind: SourceKind }) {
  const { params, lastChanged } = useSimulation();
  const changed = TOOLS.filter((t) => params[t.key] !== 0);
  if (!changed.length) {
    return (
      <div className="change-caption idle">
        <Info aria-hidden />
        <span>
          <strong>Başlangıç:</strong> {START_TEXT[modelKind]}. Öncesi ve sonrası aynı.
        </span>
      </div>
    );
  }
  const tool = lastChanged && params[lastChanged] !== 0 ? TOOL_BY_KEY[lastChanged] : changed[changed.length - 1];
  const v = params[tool.key];
  return (
    <div className="change-caption">
      <Info aria-hidden />
      <span>
        <strong>
          {tool.short} {formatValue(tool, v)}:
        </strong>{' '}
        {v < 0 ? tool.down : tool.up}.{' '}
        <span className="caption-muted">
          İstenen değerdir, ölçüm değildir; {PRESET_BY_KEY[tool.refCam].short} görünümünde kontrol edin
          {changed.length > 1 && ` • +${changed.length - 1} değişiklik daha`}.
        </span>
      </span>
    </div>
  );
}

export function ToolPanel({
  bridge,
  deformError,
  safetyReport,
  onActivate,
  onSelect,
  onCompare,
  modelKind = 'api',
}: {
  bridge: DeformationBridge;
  deformError: string | null;
  safetyReport: WidthSafetyReport | null;
  onActivate(cam: CameraKey): void;
  /** The focused tool (its region is tinted on the model); null when none. */
  onSelect?(key: ToolKey | null): void;
  onCompare(): void;
  /** Model the sliders start from; only changes wording. */
  modelKind?: SourceKind;
}) {
  const { params, undo, reset, canUndo } = useSimulation();
  const [tab, setTab] = useState<'core' | 'bonus'>('core');
  const keys: readonly ToolKey[] = tab === 'core' ? CORE_KEYS : BONUS_KEYS;
  const modified = TOOLS.filter((t) => params[t.key] !== 0).length;
  const nearCount = TOOLS.filter((t) => isNearLimit(t, params[t.key])).length;

  return (
    <aside className="editor-card">
      <div className="editor-head">
        <h3>
          Burun Düzenleme
          <span
            className="info-dot"
            tabIndex={0}
            role="img"
            aria-label={HOW_IT_WORKS}
            title={HOW_IT_WORKS}
          >
            <Info aria-hidden />
          </span>
        </h3>
        <span className="active-mod-count">{modified} Değişiklik</span>
      </div>

      <div className="tool-tabs">
        <button className={'tab-btn' + (tab === 'core' ? ' active' : '')} onClick={() => setTab('core')}>
          6 Temel Araç
        </button>
        <button className={'tab-btn' + (tab === 'bonus' ? ' active' : '')} onClick={() => setTab('bonus')}>
          6 Ek Araç (Bonus)
        </button>
      </div>

      {nearCount > 0 && (
        <div className="anatomy-row">
          <span className="anatomy-badge warn">
            <TriangleAlert aria-hidden /> {nearCount} araç sınırda
          </span>
        </div>
      )}

      {(!bridge.available || bridge.source === 'mock') && (
        <div className={'bridge-note' + (bridge.source === 'mock' ? ' mock' : '')}>
          {bridge.available ? <FlaskConical aria-hidden /> : <Unplug aria-hidden />}
          <span>{bridge.reason}</span>
        </div>
      )}
      <DeformErrorNote error={deformError} />
      <AttenuationNote report={safetyReport} />
      {tab === 'bonus' && (
        <div className="bridge-note">
          <Info aria-hidden />
          <span>Ek araçlar şimdilik yalnızca arayüzde: modeli değiştirmez, değerleri ayrı bir dosyada dışa aktarılır.</span>
        </div>
      )}

      <div className="sliders-scroll">
        <div className="tool-panel active">
          {keys.map((k) => (
            <ToolSlider
              key={k}
              tool={TOOL_BY_KEY[k]}
              onActivate={onActivate}
              onSelect={onSelect}
              blocked={(CORE_KEYS as readonly ToolKey[]).includes(k) ? bridge.toolBlock(k as CoreKey) : null}
            />
          ))}
        </div>
      </div>

      <div className="editor-footer">
        <ChangeCaption modelKind={modelKind} />
        <div className="undo-reset-row">
          <button className="action-sec-btn" onClick={undo} disabled={!canUndo}>
            <RotateCcw aria-hidden /> Geri Al (Undo)
          </button>
          <button className="action-sec-btn" onClick={reset} disabled={modified === 0}>
            <RefreshCw aria-hidden /> Sıfırla (Reset)
          </button>
        </div>
        <button className="compare-cta" onClick={onCompare}>
          <GitCompareArrows aria-hidden />
          <span>Öncesi / Sonrası Karşılaştır</span>
        </button>
        {/* The sidebar (and its disclaimer) is collapsed on narrow screens; keep the notice visible. */}
        <p className="panel-disclaimer">Estetik önizlemedir; gerçek cerrahi sonucu garanti etmez.</p>
      </div>
    </aside>
  );
}
