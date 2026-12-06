import { Camera, FlaskConical, GitCompareArrows, Info, Layers, Lock, RefreshCw, RotateCcw, Scale, TriangleAlert, Undo2, Unplug } from 'lucide-react';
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
import type { PreviewExperimentalInfo, PreviewMetadata } from '../../types/contracts';

function ToolSlider({ tool, onActivate, onSelect, blocked, normalized }: {
  tool: ToolDef;
  onActivate(cam: CameraKey): void;
  onSelect?(key: ToolKey | null): void;
  blocked: string | null;
  normalized?: boolean;
}) {
  const { params, setParam, commitSnapshot } = useSimulation();
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState('');
  const valInput = useRef<HTMLInputElement>(null);
  const v = params[tool.key];
  const near = isNearLimit(tool, v);
  const safe = safeRange(tool);
  const pct = (x: number) => ((x - tool.min) / (tool.max - tool.min)) * 100;
  const cls = ['slider-item', v !== 0 && 'modified', near && 'near-limit', blocked && 'blocked'].filter(Boolean).join(' ');

  useEffect(() => {
    if (editing) valInput.current?.select();
  }, [editing]);

  // One undo snapshot per gesture, and jump to the tool's reference view.
  const begin = () => {
    commitSnapshot();
    onActivate(tool.refCam);
  };

  const openEdit = () => {
    if (blocked) return;
    setDraft(String(v).replace('.', ','));
    setEditing(true);
    onSelect?.(tool.key);
  };
  const commitEdit = () => {
    const parsed = parseToolValue(tool, draft);
    if (parsed !== null && parsed !== v) {
      begin();
      setParam(tool.key, parsed);
    }
    setEditing(false);
  };
  const cancelEdit = () => setEditing(false);
  const resetOne = () => {
    if (blocked || v === 0) return;
    begin();
    setParam(tool.key, 0);
  };

  const formattedVal = formatValue(tool, v, normalized);

  return (
    <div className={cls}>
      <div className="slider-top">
        <div className="slider-label-wrap">
          <label htmlFor={'tool-' + tool.key}>{tool.label}</label>
          <span className="slider-ref-cam">
            <Camera aria-hidden /> Ref: {tool.refLabel}
          </span>
        </div>
        <div className="slider-top-right">
          {near && (
            <span
              className="slider-warn-icon"
              title={tool.safeNote ?? 'Aralığın ucunda: makul anatomi için referans görünümde kontrol edin.'}
            >
              <TriangleAlert aria-hidden />
            </span>
          )}
          {v !== 0 && !blocked && (
            <button
              type="button"
              className="slider-reset"
              title="Bu aracı sıfırla"
              aria-label={`${tool.label} değerini sıfırla`}
              onClick={resetOne}
            >
              <Undo2 aria-hidden />
            </button>
          )}
          {editing ? (
            <input
              ref={valInput}
              type="text"
              inputMode="decimal"
              className="slider-val-input"
              value={draft}
              aria-label={`${tool.label} değeri`}
              onChange={(e) => setDraft(e.target.value)}
              onBlur={commitEdit}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  commitEdit();
                } else if (e.key === 'Escape') {
                  cancelEdit();
                }
              }}
            />
          ) : blocked ? (
            <span className="slider-val-badge">{formattedVal}</span>
          ) : (
            <button type="button" className="slider-val-badge" title="Değer yazmak için tıklayın" onClick={openEdit}>
              {formattedVal}
            </button>
          )}
        </div>
      </div>
      <input
        id={'tool-' + tool.key}
        type="range"
        min={tool.min}
        max={tool.max}
        step={tool.step}
        value={v}
        aria-valuetext={formattedVal}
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
          title={`Önerilen aralık: ${formatValue(tool, safe.min, normalized)} … ${formatValue(tool, safe.max, normalized)}`}
        >
          <span style={{ left: pct(safe.min) + '%', right: 100 - pct(safe.max) + '%' }} />
          {tool.min < 0 && <i className="slider-zero" style={{ left: pct(0) + '%' }} aria-hidden />}
        </div>
      )}
      <div className="slider-limits">
        <span>{formatValue(tool, tool.min, normalized)}</span>
        <span>{tool.min < 0 ? '0' : formatValue(tool, (tool.min + tool.max) / 2, normalized)}</span>
        <span>{formatValue(tool, tool.max, normalized)}</span>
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
function ChangeCaption({ normalized }: { normalized?: boolean }) {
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
          Talep: {tool.short} {formatValue(tool, v, normalized)}:
        </strong>{' '}
        {normalized
          ? 'Deneysel normalize görsel önizleme; cerrahi tahmin veya milimetre ölçümü değildir.'
          : 'Geometrik sonuç görünümde kontrol edilmelidir; bu değer gerçekleşmiş ölçüm değildir.'}{' '}
        <span style={{ color: 'var(--muted)' }}>
          Kontrol: {PRESET_BY_KEY[tool.refCam].short}
          {changed.length > 1 && ` • +${changed.length - 1} değişiklik daha`}.
        </span>
      </span>
    </div>
  );
}

function ExperimentalMetadataCard({
  experimental,
  metadata,
  normalized,
}: {
  experimental: PreviewExperimentalInfo;
  metadata: PreviewMetadata | null;
  normalized?: boolean;
}) {
  const skippedEntries = Object.entries(metadata?.skipped_views ?? {});
  const observedPct =
    typeof metadata?.texture?.observed_fraction === 'number'
      ? `%${(metadata.texture.observed_fraction * 100).toFixed(1)}`
      : typeof metadata?.texture?.photo_fraction === 'number'
        ? `%${(metadata.texture.photo_fraction * 100).toFixed(1)}`
        : '—';
  const syntheticPct =
    typeof metadata?.texture?.synthetic_fraction === 'number'
      ? `%${(metadata.texture.synthetic_fraction * 100).toFixed(1)}`
      : '—';
  const contourLabel = metadata?.contour_refinement?.applied
    ? 'Aktif (burun korumalı)'
    : 'Kapalı (taban)';
  const totalSec =
    typeof metadata?.timings?.total_backend_ms === 'number'
      ? `${(metadata.timings.total_backend_ms / 1000).toFixed(2)} sn`
      : '—';
  const fitSec =
    typeof metadata?.timings?.multiview_fit_ms === 'number'
      ? `${(metadata.timings.multiview_fit_ms / 1000).toFixed(2)} sn`
      : '—';
  const texSec =
    typeof metadata?.timings?.texture_ms === 'number'
      ? `${(metadata.timings.texture_ms / 1000).toFixed(2)} sn`
      : '—';
  const collapsed = metadata?.mesh_integrity?.collapsed_faces ?? 0;
  const inverted = metadata?.mesh_integrity?.inverted_relative_to_reference ?? 0;
  const atlasDims = metadata?.texture?.atlas_dimensions ?? metadata?.texture_completion?.atlas_dimensions;
  const atlasLabel = atlasDims ? `${atlasDims[0]}×${atlasDims[1]}` : '—';
  return (
    <div className="preview-meta-card" data-testid="experimental-metadata-card">
      <div className="preview-meta-head">
        <strong>{experimental.banner}</strong>
        <span>{normalized ? 'Onaysız • Normalize Önizleme' : 'Onaysız • Salt-Okunur'}</span>
      </div>
      <div className="preview-meta-grid">
        <div>
          <span>Kanıt düzeyi / Evidence</span>
          <strong>{metadata?.quality_tier === 'nose_profile_supported'
            ? 'Profil destekli • anatomik doğrulama bekliyor'
            : 'Hızlı önizleme • burun profili çıkarımsal'}</strong>
        </div>
        <div>
          <span>Yüklenmeyen Açılar</span>
          <strong>{metadata?.not_provided_views?.join(', ') || '—'}</strong>
        </div>
        <div>
          <span>Kullanılan Açılar</span>
          <strong>{metadata?.source_views?.join(', ') || 'Yükleniyor…'}</strong>
        </div>
        <div>
          <span>Atlanan Açılar</span>
          <strong>
            {skippedEntries.length
              ? skippedEntries.map(([k, v]) => `${k} (${v.issues?.join(', ') || 'atlandı'})`).join('; ')
              : 'Yok'}
          </strong>
        </div>
        <div>
          <span>Cihaz / Model SHA</span>
          <strong>
            {metadata?.device ?? '—'} • {metadata?.weights_sha256?.slice(0, 12) ?? '—'}
          </strong>
        </div>
        <div>
          <span>Aşama Süreleri</span>
          <strong>
            Toplam {totalSec} (Fit {fitSec} · Doku {texSec})
          </strong>
        </div>
        <div>
          <span>Gözlenen doku</span>
          <strong>{observedPct} (ölçülen fotoğraf alanı)</strong>
        </div>
        {typeof metadata?.texture?.synthetic_fraction === 'number' && (
          <div>
            <span>Sentetik tamamlanan alan</span>
            <strong>{syntheticPct} (görsel yaklaşım)</strong>
          </div>
        )}
        <div>
          <span>Yüz kontur uyumu</span>
          <strong>{contourLabel}</strong>
        </div>
        <div>
          <span>Atlas Çözünürlüğü</span>
          <strong>{atlasLabel}</strong>
        </div>
        <div>
          <span>Mesh Bütünlüğü</span>
          <strong>
            {metadata?.mesh?.vertex_count ?? '—'}v / {metadata?.mesh?.face_count ?? '—'}f • Çöken:{collapsed} Ters:{inverted}
          </strong>
        </div>
        <div>
          <span>Kişisel Uyum / Ölçek</span>
          <strong>
            Görsel uyum incelemesi bekleniyor • mm_to_world=null
          </strong>
        </div>
      </div>
      <details className="preview-view-evidence" data-testid="view-evidence-details">
        <summary>Açı ve gözlem kalitesi / View evidence</summary>
        {Object.entries(metadata?.view_validations ?? {}).map(([role, view]) => (
          <p key={role}>
            <strong>{role}</strong>: {view.accepted ? 'Kabul edildi' : 'Atlandı'}
            {' · '}Yaw {typeof view.yaw_deg === 'number' ? `${view.yaw_deg.toFixed(1)}°` : 'ölçülemedi'}
            {' · '}Gözlem {view.visible_landmarks ?? '—'} (burun {view.visible_nose_points ?? '—'})
            {' · '}Netlik {typeof view.sharpness === 'number' ? view.sharpness.toFixed(0) : '—'}
          </p>
        ))}
        <small>Gözlem sayıları şablon görünürlüğüne dayanır; dedektör güveni veya anatomik onay değildir.</small>
      </details>
    </div>
  );
}

export function ToolPanel({
  bridge,
  deformError,
  safetyReport,
  experimental,
  previewMetadata,
  onActivate,
  onSelect,
  onCompare,
}: {
  bridge: DeformationBridge;
  deformError: string | null;
  safetyReport: WidthSafetyReport | null;
  experimental?: PreviewExperimentalInfo;
  previewMetadata?: PreviewMetadata | null;
  onActivate(cam: CameraKey): void;
  /** The focused tool (its region is tinted on the model); null when none. */
  onSelect?(key: ToolKey | null): void;
  onCompare(): void;
}) {
  const { params, undo, reset, canUndo } = useSimulation();
  const [tab, setTab] = useState<'core' | 'bonus'>('core');
  const keys: readonly ToolKey[] = tab === 'core' ? CORE_KEYS : BONUS_KEYS;
  const modified = TOOLS.filter((t) => params[t.key] !== 0).length;
  const nearCount = TOOLS.filter((t) => isNearLimit(t, params[t.key])).length;
  const modifiedIn = (list: readonly ToolKey[]) => list.filter((k) => params[k] !== 0).length;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey) || e.shiftKey || e.altKey || e.key.toLowerCase() !== 'z') return;
      const el = document.activeElement as HTMLInputElement | null;
      if (el && (el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || (el.tagName === 'INPUT' && el.type !== 'range'))) return;
      if (!canUndo) return;
      e.preventDefault();
      undo();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [undo, canUndo]);

  const normalized = bridge.source === 'experimental_preview';

  return (
    <aside className="editor-card">
      <div className="editor-head">
        <h3>Burun Düzenleme</h3>
        <span className="active-mod-count" data-testid="active-mod-count">{modified} Değişiklik</span>
      </div>

      <div className="tool-tabs">
        <button className={'tab-btn' + (tab === 'core' ? ' active' : '')} aria-pressed={tab === 'core'} onClick={() => setTab('core')}>
          6 Temel Araç (Zorunlu)
          {modifiedIn(CORE_KEYS) > 0 && <span className="tab-count" aria-hidden="true">{modifiedIn(CORE_KEYS)}</span>}
        </button>
        <button className={'tab-btn' + (tab === 'bonus' ? ' active' : '')} aria-pressed={tab === 'bonus'} onClick={() => setTab('bonus')}>
          6 Ek Araç (Bonus)
          {modifiedIn(BONUS_KEYS) > 0 && <span className="tab-count" aria-hidden="true">{modifiedIn(BONUS_KEYS)}</span>}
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

      {(!bridge.available || bridge.source === 'mock' || normalized) && (
        <div className={'bridge-note' + (bridge.source === 'mock' || normalized ? ' mock' : '')} data-testid="bridge-mode-note">
          {bridge.available ? <FlaskConical aria-hidden /> : <Unplug aria-hidden />}
          <span>{bridge.reason}</span>
        </div>
      )}
      <DeformErrorNote error={deformError} />
      <AttenuationNote report={safetyReport} />
      {tab === 'bonus' && (
        <div className="bridge-note">
          <Info aria-hidden />
          <span>Ek araçlar ortak değişiklik sözleşmesinde (changes.schema.json) henüz yok; ayrı dosyada dışa aktarılır.</span>
        </div>
      )}

      <div className="sliders-scroll">
        {experimental && (
          <ExperimentalMetadataCard experimental={experimental} metadata={previewMetadata ?? null} normalized={normalized} />
        )}
        <div className="tool-panel active">
          {keys.map((k) => {
            const isCore = (CORE_KEYS as readonly ToolKey[]).includes(k);
            const blocked = experimental
              ? normalized && isCore
                ? bridge.toolBlock(k as CoreKey)
                : normalized
                  ? 'Deneysel yerel önizlemede yalnızca 6 temel burun kontrolü desteklenir.'
                  : experimental.readonly_reason
              : isCore
                ? bridge.toolBlock(k as CoreKey)
                : null;
            return (
              <ToolSlider
                key={k}
                tool={TOOL_BY_KEY[k]}
                normalized={normalized}
                onActivate={onActivate}
                onSelect={onSelect}
                blocked={blocked}
              />
            );
          })}
        </div>
      </div>

      <div className="editor-footer">
        <ChangeCaption normalized={normalized} />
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
        {/* Sidebar (and its disclaimer) is collapsed below 1080 px; keep the clinical notice visible. */}
        <p className="panel-disclaimer">Estetik önizlemedir; gerçek cerrahi sonucu garanti etmez.</p>
      </div>
    </aside>
  );
}
