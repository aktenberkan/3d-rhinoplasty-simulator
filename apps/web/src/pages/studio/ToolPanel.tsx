import { Camera, FlaskConical, GitCompareArrows, Info, Layers, Lock, RefreshCw, RotateCcw, Scale, TriangleAlert, Unplug } from 'lucide-react';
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
        <div className="slider-label-wrap">
          <label htmlFor={'tool-' + tool.key}>{tool.label}</label>
          <span className="slider-ref-cam">
            <Camera aria-hidden /> Ref: {tool.refLabel}
          </span>
        </div>
        <span className="slider-val-badge">{formatValue(tool, v)}</span>
      </div>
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
        </div>
      )}
      <div className="slider-limits">
        <span>{formatValue(tool, tool.min)}</span>
        <span>{tool.min < 0 ? '0' : formatValue(tool, (tool.min + tool.max) / 2)}</span>
        <span>{formatValue(tool, tool.max)}</span>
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

/** Deck: "Kemer −8,3 mm: kemer alındı, burun sırtı düzleşti." */
function ChangeCaption() {
  const { params, lastChanged } = useSimulation();
  const changed = TOOLS.filter((t) => params[t.key] !== 0);
  if (!changed.length) {
    return (
      <div className="change-caption idle">
        <Info aria-hidden />
        <span>
          <strong>Başlangıç:</strong> kişinin kendi burnu. Öncesi ve sonrası aynı.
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
          Talep: {tool.short} {formatValue(tool, v)}:
        </strong>{' '}
        Geometrik sonuç görünümde kontrol edilmelidir; bu değer gerçekleşmiş ölçüm değildir.{' '}
        <span style={{ color: 'var(--muted)' }}>
          Kontrol: {PRESET_BY_KEY[tool.refCam].short}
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
}: {
  bridge: DeformationBridge;
  deformError: string | null;
  safetyReport: WidthSafetyReport | null;
  onActivate(cam: CameraKey): void;
  /** The focused tool (its region is tinted on the model); null when none. */
  onSelect?(key: ToolKey | null): void;
  onCompare(): void;
}) {
  const { params, undo, reset, canUndo, softTissue, setSoftTissue } = useSimulation();
  const [tab, setTab] = useState<'core' | 'bonus'>('core');
  const keys: readonly ToolKey[] = tab === 'core' ? CORE_KEYS : BONUS_KEYS;
  const modified = TOOLS.filter((t) => params[t.key] !== 0).length;
  const nearCount = TOOLS.filter((t) => isNearLimit(t, params[t.key])).length;

  return (
    <aside className="editor-card">
      <div className="editor-head">
        <h3>Burun Düzenleme</h3>
        <span className="active-mod-count">{modified} Değişiklik</span>
      </div>

      <div className="tool-tabs">
        <button className={'tab-btn' + (tab === 'core' ? ' active' : '')} onClick={() => setTab('core')}>
          6 Temel Araç (Zorunlu)
        </button>
        <button className={'tab-btn' + (tab === 'bonus' ? ' active' : '')} onClick={() => setTab('bonus')}>
          6 Ek Araç (Bonus)
        </button>
      </div>

      <div className="anatomy-row">
        <span
          className="anatomy-badge"
          title="Genişlik araçları sağ/sol eş vertex çiftlerine aynı anda uygulanır (FaceVerse symm eşlemesi)"
        >
          <Scale aria-hidden /> Eş vertex doğrulaması
        </span>
        <span className="anatomy-badge info" title="Her değişiklik orijinal modelden yeniden hesaplanır; değerler üst üste binmez">
          <Layers aria-hidden /> Tabandan hesap
        </span>
        {nearCount > 0 && (
          <span className="anatomy-badge warn">
            <TriangleAlert aria-hidden /> {nearCount} araç sınırda
          </span>
        )}
      </div>

      {(!bridge.available || bridge.source === 'mock') && (
        <div className={'bridge-note' + (bridge.source === 'mock' ? ' mock' : '')}>
          {bridge.available ? <FlaskConical aria-hidden /> : <Unplug aria-hidden />}
          <span>{bridge.reason}</span>
        </div>
      )}
      {bridge.available && bridge.mmToWorld !== null && (
        <label className="soft-tissue-toggle" title="Burundaki değişiklik komşu yumuşak dokuyu (üst dudak, burun kanadı tabanı, kök) yumuşak bir azalmayla birlikte taşır. Görsel yaklaşım; klinik/biyomekanik model değildir.">
          <input type="checkbox" checked={softTissue} onChange={(e) => setSoftTissue(e.target.checked)} />
          <span>Çevre doku etkisi (yaklaşık)</span>
        </label>
      )}
      <DeformErrorNote error={deformError} />
      <AttenuationNote report={safetyReport} />
      {tab === 'bonus' && (
        <div className="bridge-note">
          <Info aria-hidden />
          <span>Ek araçlar 3B önizlemede modele uygulanır (aynı burun maskeleriyle); ortak değişiklik sözleşmesinde (changes.schema.json) henüz yok, değerleri ayrı dosyada dışa aktarılır.</span>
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
        <ChangeCaption />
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
      </div>
    </aside>
  );
}
