// Step 3 — before/after comparison, ported from pro-sicht-design/03-karsilastirma.html.
// Both modes render the original and the simulated mesh in ONE canvas with ONE camera, so the six
// angle buttons, orbit and zoom always stay in sync (TASK_PACKAGE_B: side-by-side + curtain).
import { ArrowLeftRight, Columns2, FileOutput, FlaskConical, Grid2x2, Link2, Printer, SlidersHorizontal, UserCheck } from 'lucide-react';
import { useCallback, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';
import { Topbar } from '../../components/Topbar';
import { ViewerErrorBoundary, ViewerOverlay } from '../../components/ViewerStatus';
import { AttenuationNote, DeformErrorNote, attenuationSummary } from '../../components/DeformNotes';
import { useSimulation } from '../../state/simulationStore';
import { TOOLS, TOOL_BY_KEY, formatValue } from '../../studio/tools';
import { CAMERA_PRESETS, PRESET_BY_KEY, type CameraKey } from '../../three/cameraPresets';
import { HeadViewer, type Request } from '../../three/HeadViewer';
import type { EditedModel } from '../../three/useEditedModel';
import { ExportModal } from '../studio/ExportModal';
import '../../styles/studio.css';
import '../../styles/compare.css';

type Mode = 'sbs' | 'curtain' | 'sheet';

const KEY_STEP = 0.02;

/** Draggable divider: pointer (mouse/touch/pen) on the handle, arrow keys when focused. */
function CurtainDivider({ value, onChange }: { value: number; onChange(v: number): void }) {
  const dragging = useRef(false);
  const clamp = (v: number) => Math.min(1, Math.max(0, v));

  const moveTo = (e: PointerEvent<HTMLDivElement>) => {
    const stage = e.currentTarget.parentElement!.getBoundingClientRect();
    onChange(clamp((e.clientX - stage.left) / stage.width));
  };
  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? KEY_STEP * 5 : KEY_STEP;
    const next =
      e.key === 'ArrowLeft' ? value - step
      : e.key === 'ArrowRight' ? value + step
      : e.key === 'Home' ? 0
      : e.key === 'End' ? 1
      : null;
    if (next === null) return;
    e.preventDefault();
    onChange(clamp(next));
  };

  return (
    <div
      className="curtain-divider"
      style={{ left: `${value * 100}%` }}
      role="slider"
      tabIndex={0}
      aria-label="Öncesi / sonrası perde konumu"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(value * 100)}
      aria-valuetext={`Solda %${Math.round(value * 100)} öncesi`}
      onKeyDown={onKey}
      onPointerDown={(e) => {
        // Capture so the drag keeps working outside the handle and never reaches OrbitControls.
        e.currentTarget.setPointerCapture(e.pointerId);
        dragging.current = true;
        e.stopPropagation();
      }}
      onPointerMove={(e) => dragging.current && moveTo(e)}
      onPointerUp={(e) => {
        dragging.current = false;
        e.currentTarget.releasePointerCapture(e.pointerId);
      }}
      onPointerCancel={() => (dragging.current = false)}
      onDoubleClick={() => onChange(0.5)}
      title="Sürükleyin (çift tık: ortala)"
    >
      <div className="curtain-handle">
        <ArrowLeftRight aria-hidden />
      </div>
    </div>
  );
}

// Six fixed views for the sheet; each cell is its own small before/after canvas.
const SHEET_CAMERAS: Request<CameraKey>[] = CAMERA_PRESETS.map((p) => ({ value: p.key, nonce: 1 }));
const SHEET_ZOOM: Request<number> = { value: 1, nonce: 0 };

export function ComparePage({ edit }: { edit: EditedModel }) {
  const { params, setStep } = useSimulation();
  const { model, source, isDemo, localLabel, bridge, afterPositions, deformError, safetyReport } = edit;
  const [mode, setMode] = useState<Mode>('sbs');
  const [camera, setCamera] = useState<Request<CameraKey>>({ value: 'front', nonce: 1 });
  const [curtain, setCurtain] = useState(0.5);
  const [exportOpen, setExportOpen] = useState(false);
  const goCamera = useCallback((key: CameraKey) => setCamera((c) => ({ value: key, nonce: c.nonce + 1 })), []);
  // Zoom is wheel/pinch only here; a fixed request keeps HeadViewer's API unchanged.
  const zoom = useRef<Request<number>>({ value: 1, nonce: 0 }).current;

  // Contract tools and bonus tools both change the preview mesh.
  const changed = TOOLS.map((t) => t.key).filter((k) => params[k] !== 0);
  // A zero parameter set reproduces the baseline exactly, so it is not labelled as a simulation.
  const simulated = afterPositions !== null && changed.length > 0;
  const attenuated = attenuationSummary(safetyReport) !== null;
  const WIDTH = ['tip_width_mm', 'alar_width_mm', 'bridge_width_mm'];
  const afterLabel = simulated ? 'SONRASI • SİMÜLASYON ÖNİZLEMESİ' : 'SONRASI • değişiklik uygulanmadı';
  const angleLabel = PRESET_BY_KEY[camera.value].label;

  return (
    <>
      <Topbar
        title="3. Öncesi / Sonrası Karşılaştırma"
        actions={
          <>
            <button className="ghost-btn" onClick={() => setStep('studio')}>
              <SlidersHorizontal aria-hidden /> Düzenlemeye Dön
            </button>
            <button className="ghost-btn" onClick={() => window.print()} title="Tarayıcının yazdırma penceresi; PDF olarak kaydedebilirsiniz">
              <Printer style={{ color: 'var(--primary)' }} aria-hidden /> Yazdır / PDF
            </button>
            <button className="primary-btn" onClick={() => setExportOpen(true)}>
              <FileOutput aria-hidden /> Dışa Aktar (GLB · JSON)
            </button>
          </>
        }
      />

      <section className="compare-header">
        <div>
          <div className="eyebrow">ADIM 3 / 3 • DOKULU MODEL KARŞILAŞTIRMA</div>
          <h1>
            Öncesi / Sonrası Simülasyon Sonucu <span className="subject-pill">K1</span>
            {localLabel && (
              <span className="demo-pill compare-demo" title="Kullanıcının fotoğraflarından üretilmedi: gerçek rekonstrüksiyon değil">
                <FlaskConical aria-hidden /> {localLabel}
              </span>
            )}
          </h1>
        </div>
        <div className="mode-switch" role="tablist" aria-label="Karşılaştırma modu">
          <button role="tab" aria-selected={mode === 'sbs'} className={'mode-btn' + (mode === 'sbs' ? ' active' : '')} onClick={() => setMode('sbs')}>
            <Columns2 aria-hidden /> Yan Yana
          </button>
          <button role="tab" aria-selected={mode === 'curtain'} className={'mode-btn' + (mode === 'curtain' ? ' active' : '')} onClick={() => setMode('curtain')}>
            <ArrowLeftRight aria-hidden /> Perde (Slider)
          </button>
          <button role="tab" aria-selected={mode === 'sheet'} className={'mode-btn' + (mode === 'sheet' ? ' active' : '')} onClick={() => setMode('sheet')}>
            <Grid2x2 aria-hidden /> 6 Görünümlü Pafta
          </button>
          <button className="mode-btn" disabled title="Tasarımda var; zorunlu kapsam tamamlanınca eklenecek">
            <UserCheck aria-hidden /> Fotoğrafla Doğrula
          </button>
        </div>
      </section>

      <div className="angle-strip" hidden={mode === 'sheet'}>
        <div className="angle-buttons">
          {CAMERA_PRESETS.map((p) => (
            <button key={p.key} className={'angle-btn' + (camera.value === p.key ? ' active' : '')} onClick={() => goCamera(p.key)}>
              {p.short}
            </button>
          ))}
        </div>
        <span className="sync-note">
          <Link2 aria-hidden /> Kamera açıları senkronize • {angleLabel}
        </span>
      </div>

      {mode === 'sheet' && source && (
        <div className="sheet-grid">
          {SHEET_CAMERAS.map((cam) => (
            <div className="sheet-cell" key={cam.value}>
              <ViewerErrorBoundary resetKey={(source?.sha256 ?? 'none') + cam.value}>
                <HeadViewer model={source} afterPositions={afterPositions} layout="split" shading="texture" camera={cam} zoom={SHEET_ZOOM} />
              </ViewerErrorBoundary>
              <span className="sheet-label">{PRESET_BY_KEY[cam.value].label}</span>
              <span className="sheet-sub">öncesi • sonrası</span>
            </div>
          ))}
        </div>
      )}
      <div className={'compare-card' + (mode === 'curtain' ? ' curtain' : '')} hidden={mode === 'sheet'}>
        <div className="compare-stage">
          {model.status === 'loading' && <ViewerOverlay />}
          {model.status === 'error' && <ViewerOverlay error={model.message} />}
          <ViewerErrorBoundary resetKey={source?.sha256 ?? 'none'}>
            {source && (
              <HeadViewer
                model={source}
                afterPositions={afterPositions}
                layout={mode === 'sbs' ? 'split' : 'curtain'}
                curtain={curtain}
                shading="texture"
                camera={camera}
                zoom={zoom}
              />
            )}
          </ViewerErrorBoundary>

          {mode === 'sbs' ? (
            <>
              <div className="sbs-divider" />
              <span className="state-tag stage-tag left">ÖNCESİ • ORİJİNAL 3D MODEL</span>
              <span className={'state-tag stage-tag right' + (simulated ? ' after' : '')}>{afterLabel}</span>
            </>
          ) : (
            <>
              <span className="curtain-label left">ÖNCESİ (ORİJİNAL)</span>
              <span className={'curtain-label right' + (simulated ? '' : ' muted')}>
                {simulated ? 'SONRASI (SİMÜLASYON)' : 'SONRASI (değişiklik yok)'}
              </span>
              <CurtainDivider value={curtain} onChange={setCurtain} />
            </>
          )}
        </div>
      </div>

      <div className="delta-card">
        <div className="delta-head">
          <h3>Uygulanan Estetik Parametre Özeti</h3>
          <span className="delta-meta">
            {localLabel && <span className="demo-note">{localLabel.split(' • ')[0]} • </span>}
            {bridge.source === 'api' && bridge.mmToWorld === null
              ? 'Ölçek kalibre edilmedi (yalnızca rotasyon)'
              : isDemo
                ? `Ölçek: mm (${source?.kind === 'template' ? 'şablon' : 'demo'} ölçeği)`
                : 'Ölçek: mm (tahmini)'}{' '}
            • Sabit mesh topolojisi
          </span>
        </div>
        {deformError ? (
          <DeformErrorNote error={deformError} className="bridge-note error delta-note" />
        ) : !bridge.available && changed.length ? (
          <p className="delta-empty">Deformasyon kullanılamıyor: {bridge.reason}</p>
        ) : (
          <AttenuationNote report={safetyReport} className="bridge-note delta-note" />
        )}
        {changed.length ? (
          <div className="delta-chips">
            {changed.map((k) => (
              <div className="delta-chip" key={k}>
                <span>{TOOL_BY_KEY[k].label}</span>
                <strong>
                  {formatValue(TOOL_BY_KEY[k], params[k])}
                  {attenuated && WIDTH.includes(k) && <em className="nominal-tag" title="İstenen değer; mesh güvenliği için daha az uygulandı"> istenen</em>}
                </strong>
              </div>
            ))}
          </div>
        ) : (
          <p className="delta-empty">
            Henüz değişiklik yok. <button className="link-btn" onClick={() => setStep('studio')}>Düzenlemeye dönün</button> ve
            burun araçlarıyla bir değer seçin.
          </p>
        )}
        <p className="delta-disclaimer">Bu karşılaştırma estetik bir önizlemedir; gerçek cerrahi sonucu garanti etmez.</p>
      </div>

      <ExportModal
        open={exportOpen}
        onClose={() => setExportOpen(false)}
        bridge={bridge}
        source={source}
        afterPositions={afterPositions}
        deformError={deformError}
        safetyReport={safetyReport}
      />
    </>
  );
}
