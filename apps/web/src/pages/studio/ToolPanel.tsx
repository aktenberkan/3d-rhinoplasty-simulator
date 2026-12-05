import { Camera, FlaskConical, GitCompareArrows, Info, Lock, RefreshCw, RotateCcw, TriangleAlert, Undo2, Unplug } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { useSimulation } from '../../state/simulationStore';
import {
  BONUS_KEYS,
  CORE_KEYS,
  TOOL_BY_KEY,
  TOOLS,
  formatValue,
  isNearLimit,
  parseToolValue,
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
  const warnText = tool.safeNote ?? 'Aralığın ucunda: makul anatomi için referans görünümde kontrol edin.';
  const [editing, setEditing] = useState(false);
  const cancelled = useRef(false);

  // Typed value: one undo step, same clamping and step as the slider. Esc leaves it unchanged.
  const commitTyped = (text: string) => {
    setEditing(false);
    if (cancelled.current) {
      cancelled.current = false;
      return;
    }
    const next = parseToolValue(tool, text);
    if (next === null || next === v) return;
    commitSnapshot();
    setParam(tool.key, next);
  };
  const resetOne = () => {
    commitSnapshot();
    setParam(tool.key, 0);
  };

  // One undo snapshot per gesture, and jump to the tool's reference view.
  const begin = () => {
    commitSnapshot();
    onActivate(tool.refCam);
  };

  return (
    <div className={cls}>
      <div className="slider-top">
        <label htmlFor={'tool-' + tool.key}>{tool.label}</label>
        {near && (
          <span className="slider-warn-icon" tabIndex={0} role="img" aria-label={warnText} title={warnText}>
            <TriangleAlert aria-hidden />
          </span>
        )}
        <span className="slider-ref-cam" title={`Referans görünüm: ${tool.refLabel}`}>
          <Camera aria-hidden /> {tool.refLabel}
        </span>
        {editing ? (
          <input
            className="slider-val-input"
            autoFocus
            inputMode="decimal"
            defaultValue={String(v).replace('.', ',')}
            aria-label={`${tool.label} değeri (${formatValue(tool, tool.min)} … ${formatValue(tool, tool.max)})`}
            onFocus={(e) => e.currentTarget.select()}
            onBlur={(e) => commitTyped(e.currentTarget.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') e.currentTarget.blur();
              if (e.key === 'Escape') {
                cancelled.current = true;
                e.currentTarget.blur();
              }
            }}
          />
        ) : (
          <button
            type="button"
            className="slider-val-badge"
            disabled={!!blocked}
            title="Değeri yazmak için tıklayın"
            aria-label={`${tool.label}: ${formatValue(tool, v)}. Değeri yazmak için tıklayın`}
            onClick={() => setEditing(true)}
          >
            {formatValue(tool, v)}
          </button>
        )}
        {v !== 0 && !blocked && (
          <button type="button" className="slider-reset" title="Bu aracı sıfırla" aria-label={`${tool.label} aracını sıfırla`} onClick={resetOne}>
            <Undo2 aria-hidden />
          </button>
        )}
      </div>
      <div className="slider-track">
        <input
          id={'tool-' + tool.key}
          type="range"
          min={tool.min}
          max={tool.max}
          step={tool.step}
          value={v}
          aria-valuetext={formatValue(tool, v)}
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
      <div className="slider-limits" aria-hidden>
        <span>{formatValue(tool, tool.min)}</span>
        <span>{formatValue(tool, tool.max)}</span>
      </div>
      {blocked && (
        <div className="slider-blocked">
          <Lock aria-hidden />
          <span>{blocked}</span>
        </div>
      )}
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
      <div className="change-caption idle" title={`Başlangıç: ${START_TEXT[modelKind]}. Öncesi ve sonrası aynı.`}>
        <Info aria-hidden />
        <span>
          <strong>Başlangıç:</strong> {START_TEXT[modelKind]}. Öncesi ve sonrası aynı.
        </span>
      </div>
    );
  }
  const tool = lastChanged && params[lastChanged] !== 0 ? TOOL_BY_KEY[lastChanged] : changed[changed.length - 1];
  const v = params[tool.key];
  const more = changed.length > 1 ? ` • +${changed.length - 1} değişiklik daha` : '';
  const full = `${tool.short} ${formatValue(tool, v)}: ${v < 0 ? tool.down : tool.up}. İstenen değerdir, ölçüm değildir; ${PRESET_BY_KEY[tool.refCam].short} görünümünde kontrol edin${more}.`;
  return (
    <div className="change-caption" title={full}>
      <Info aria-hidden />
      <span>
        <strong>
          {tool.short} {formatValue(tool, v)}:
        </strong>{' '}
        {v < 0 ? tool.down : tool.up}.{' '}
        <span className="caption-muted">
          İstenen değerdir, ölçüm değildir; {PRESET_BY_KEY[tool.refCam].short} görünümünde kontrol edin{more}.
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
  const modifiedIn = (list: readonly ToolKey[]) => list.filter((k) => params[k] !== 0).length;

  // Ctrl/⌘+Z undoes the last change, unless the user is typing in a text field.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key.toLowerCase() !== 'z' || !(e.metaKey || e.ctrlKey) || e.shiftKey || e.altKey) return;
      const t = e.target as HTMLElement | null;
      const typing = t?.isContentEditable || t?.tagName === 'TEXTAREA' || (t?.tagName === 'INPUT' && (t as HTMLInputElement).type !== 'range');
      if (typing || !canUndo) return;
      e.preventDefault();
      undo();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [undo, canUndo]);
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
        <span className="editor-head-chips">
          {nearCount > 0 && (
            <span className="anatomy-badge warn" title={`${nearCount} araç önerilen aralığın dışında`}>
              <TriangleAlert aria-hidden /> {nearCount}
              <span className="chip-word"> sınırda</span>
            </span>
          )}
          <span className="active-mod-count" title={`${modified} değişiklik`}>
            {modified}
            <span className="chip-word"> Değişiklik</span>
          </span>
        </span>
      </div>

      <div className="tool-tabs">
        <button className={'tab-btn' + (tab === 'core' ? ' active' : '')} aria-pressed={tab === 'core'} onClick={() => setTab('core')}>
          6 Temel Araç
          {modifiedIn(CORE_KEYS) > 0 && <span className="tab-count">{modifiedIn(CORE_KEYS)}</span>}
        </button>
        <button className={'tab-btn' + (tab === 'bonus' ? ' active' : '')} aria-pressed={tab === 'bonus'} onClick={() => setTab('bonus')}>
          6 Ek Araç
          {modifiedIn(BONUS_KEYS) > 0 && <span className="tab-count">{modifiedIn(BONUS_KEYS)}</span>}
        </button>
      </div>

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
          <button className="action-sec-btn" onClick={undo} disabled={!canUndo} title="Son değişikliği geri al (Ctrl/⌘ + Z)">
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
