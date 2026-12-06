import { ArrowRight, Circle, Columns2, Crosshair, FileOutput, FlaskConical, Grid3x3, Minus, Move, Palette, Plus, RefreshCw, Ruler, Search, Square, Video, WandSparkles } from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import { fileUrl } from '../../api/client';
import { usePreviewMetadata } from '../../api/usePreviewMetadata';
import { CORE_KEYS, type CoreKey, type ToolKey } from '../../studio/tools';
import { Topbar } from '../../components/Topbar';
import { useSimulation } from '../../state/simulationStore';
import { CAMERA_PRESETS, PRESET_BY_KEY, type CameraKey } from '../../three/cameraPresets';
import { HeadViewer, type Request, type Shading } from '../../three/HeadViewer';
import type { EditedModel } from '../../three/useEditedModel';
import { ViewerErrorBoundary, ViewerOverlay } from '../../components/ViewerStatus';
import { ExportModal } from './ExportModal';
import { ToolPanel } from './ToolPanel';
import '../../styles/studio.css';

export function StudioPage({ edit }: { edit: EditedModel }) {
  const { setStep, result, textureView, setTextureView } = useSimulation();
  const previewMetadata = usePreviewMetadata(result);
  const [split, setSplit] = useState(false);
  const [shading, setShading] = useState<Shading>('texture');
  const [camera, setCamera] = useState<Request<CameraKey>>({ value: 'front', nonce: 1 });
  const [zoom, setZoom] = useState<Request<number>>({ value: 1, nonce: 0 });
  const [toast, setToast] = useState<string | null>(null);
  const [exportOpen, setExportOpen] = useState(false);
  const [activeTool, setActiveTool] = useState<ToolKey | null>(null);
  const toastTimer = useRef<ReturnType<typeof setTimeout>>();

  const { model, source, isDemo, localLabel, bridge, afterPositions, deformError, safetyReport } = edit;
  // Region of the focused core tool, tinted on the model (bonus tools have no mesh region).
  const highlight = useMemo(
    () => (activeTool && (CORE_KEYS as readonly ToolKey[]).includes(activeTool) ? bridge.regionWeights(activeTool as CoreKey) : null),
    [activeTool, bridge],
  );

  const goCamera = (key: CameraKey, announce: boolean) => {
    setCamera((c) => ({ value: key, nonce: c.nonce + 1 }));
    if (announce && key !== camera.value) {
      setToast(`Referans açı: ${PRESET_BY_KEY[key].label}`);
      clearTimeout(toastTimer.current);
      toastTimer.current = setTimeout(() => setToast(null), 1800);
    }
  };
  const doZoom = (value: number) => setZoom((z) => ({ value, nonce: z.nonce + 1 }));

  return (
    <>
      <Topbar
        title="2. 3D Model Stüdyosu ve Burun Düzenleme"
        actions={
          <>
            <div className="subject-chips" title="Denek seçimi (ek kişi bonusu)">
              <button className="subject-chip active">K1</button>
              <button className="subject-chip" disabled title="Ek kişi yükleme, 01c ekranı React'e taşınınca açılacak">
                K2
              </button>
              <button className="subject-chip" disabled title="Ek kişi yükleme, 01c ekranı React'e taşınınca açılacak">
                K3
              </button>
            </div>
            <button className="ghost-btn" onClick={() => setExportOpen(true)} title="GLB · OBJ + doku · JSON">
              <FileOutput style={{ color: 'var(--primary)' }} aria-hidden /> Dışa Aktar
            </button>
            <button className="primary-btn" onClick={() => setStep('compare')}>
              <span>Karşılaştırmaya Geç</span>
              <ArrowRight aria-hidden />
            </button>
          </>
        }
      />
      <section className="studio-workspace">
        <div className="viewer-card">
          <div className="viewer-header">
            <div className="viewer-title-group">
              <h2>Dokulu 3D Kafa Modeli</h2>
              <p>Bir burun aracına dokunduğunuzda kamera otomatik olarak ilgili referans açısına döner.</p>
            </div>
            <div className="viewer-header-right">
              <div className="view-mode-seg">
                <button className={'view-mode-btn' + (!split ? ' active' : '')} aria-pressed={!split} onClick={() => setSplit(false)}>
                  <Square aria-hidden /> Tek Görünüm
                </button>
                <button className={'view-mode-btn' + (split ? ' active' : '')} aria-pressed={split} onClick={() => setSplit(true)}>
                  <Columns2 aria-hidden /> Öncesi / Sonrası
                </button>
              </div>
              <span className="coord-tag">RH_Y_UP_Z_FORWARD</span>
            </div>
          </div>

            {result?.experimental && <div className="preview-framing">
              <button className="ghost-btn" onClick={() => doZoom(0.72)}>Yüze odaklan</button>
              <button className="ghost-btn" onClick={() => doZoom(0)}>Tam kafa</button>
              {result.artifacts?.texture_completed && (
                <div className="view-mode-seg" data-testid="texture-mode-toggle" title="Gözlenen fotoğraf dokusu vs sentetik tamamlanmış önizleme">
                  <button
                    className={'view-mode-btn' + (textureView === 'observed' ? ' active' : '')}
                    aria-pressed={textureView === 'observed'}
                    data-testid="texture-mode-observed"
                    onClick={() => setTextureView('observed')}
                  >
                    Gözlenen doku
                  </button>
                  <button
                    className={'view-mode-btn' + (textureView === 'completed' ? ' active' : '')}
                    aria-pressed={textureView === 'completed'}
                    data-testid="texture-mode-completed"
                    onClick={() => setTextureView('completed')}
                  >
                    Tamamlanmış önizleme
                  </button>
                </div>
              )}
              <span className="demo-pill" data-testid="studio-experimental-badge" title={result.experimental.readonly_reason}>
                <FlaskConical aria-hidden /> {result.experimental.banner} •{' '}
                {bridge.source === 'experimental_preview' ? 'Normalize Önizleme' : 'Salt-Okunur'}
              </span>
              <small>
                {textureView === 'completed' && result.artifacts?.texture_completed
                  ? 'Sentetik tamamlanan alanlar görsel yaklaşımdır; ölçülen doku değildir • saç: 2D doku yaklaşımı'
                  : 'Gri: gözlenmeyen yüzey • saç: 2D doku yaklaşımı'}
              </small>
              <div className="provenance-legend" data-testid="texture-provenance-legend">
                <span className="provenance-legend-item"><i className="prov-dot" style={{ background: '#22C55E' }} /> Gözlenen</span>
                <span className="provenance-legend-item"><i className="prov-dot" style={{ background: '#38BDF8' }} /> Alternatif açı</span>
                <span className="provenance-legend-item"><i className="prov-dot" style={{ background: '#F97316' }} /> Sentetik yaklaşım</span>
                <span className="provenance-legend-item"><i className="prov-dot" style={{ background: '#A855F7' }} /> Gözlenmeyen</span>
              </div>
            </div>}
          <div className="viewport-stage">
            <div className="studio-grid-bg" />

            {model.status === 'loading' && <ViewerOverlay />}
            {model.status === 'error' && <ViewerOverlay error={model.message} />}
            <ViewerErrorBoundary resetKey={source?.sha256 ?? 'none'}>
              {source && (
              <HeadViewer
                model={source}
                afterPositions={afterPositions}
                layout={split ? 'split' : 'single'}
                shading={shading}
                camera={camera}
                zoom={zoom}
                highlight={highlight}
                textureOverrideUrl={
                  textureView === 'completed' && result?.artifacts?.texture_completed
                    ? fileUrl(result.artifacts.texture_completed)
                    : null
                }
              />
              )}
            </ViewerErrorBoundary>

            <div className="hud-top-left">
              <div className="hud-pill">
                <Video aria-hidden />
                <span>{PRESET_BY_KEY[camera.value].label}{result?.experimental ? ' • 3D kamera / çıkarımsal görünüm' : ''}</span>
              </div>
              <div className={'auto-cam-toast' + (toast ? ' show' : '')}>
                <WandSparkles aria-hidden />
                <span>{toast ?? 'Referans açıya geçildi'}</span>
              </div>
              {localLabel && (
                <span className="demo-pill" title="Kullanıcının fotoğraflarından üretilmedi: gerçek rekonstrüksiyon değil">
                  <FlaskConical aria-hidden /> {localLabel}
                </span>
              )}
            </div>

            <div className="hud-top-right">
                <div className="view-mode-seg hud-seg" title="Doku: fotoğraf dokusu • Kil: düz yüzey (geometri kontrolü) • Tel kafes: ağ yapısı">
                  {(
                    [
                      ['texture', 'Doku', Palette],
                      ['clay', 'Kil', Circle],
                      ['wire', 'Tel Kafes', Grid3x3],
                    ] as const
                  ).map(([key, label, Icon]) => (
                    <button
                      key={key}
                      className={'view-mode-btn' + (shading === key ? ' active' : '')}
                      aria-pressed={shading === key}
                      aria-label={label}
                      title={label}
                      onClick={() => setShading(key)}
                    >
                      <Icon aria-hidden /> <span className="vm-label">{label}</span>
                    </button>
                  ))}
                </div>
              <button className="hud-icon-btn" title="Yakınlaştır" onClick={() => doZoom(0.85)}>
                <Plus aria-hidden />
              </button>
              <button className="hud-icon-btn" title="Uzaklaştır" onClick={() => doZoom(1.18)}>
                <Minus aria-hidden />
              </button>
              <button
                className="hud-icon-btn"
                title="Kamerayı Ortala"
                onClick={() => {
                  doZoom(0);
                  goCamera('front', false);
                }}
              >
                <Crosshair aria-hidden />
              </button>
            </div>

            {split && (
              <>
                <div className="split-divider" />
                <span className="split-tag before">ÖNCESİ • ORİJİNAL</span>
                <span className="split-tag after">
                  {bridge.available ? 'SONRASI • SİMÜLASYON' : 'SONRASI • deformasyon bekleniyor'}
                </span>
              </>
            )}

            <div className="hud-bottom-hint">
              <span>
                <RefreshCw style={{ color: 'var(--primary)' }} aria-hidden /> 360° Döndür: Sürükle
              </span>
              <span>•</span>
              <span>
                <Search style={{ color: 'var(--primary)' }} aria-hidden /> Yakınlaştır: Tekerlek / +/-
              </span>
              <span>•</span>
              <span>
                <Move style={{ color: 'var(--primary)' }} aria-hidden /> Kaydır: Sağ tık / iki parmak
              </span>
            </div>
          </div>

          <div className="camera-bar">
            <div className="camera-group">
              {CAMERA_PRESETS.map((p) => (
                <button
                  key={p.key}
                  className={'cam-btn' + (camera.value === p.key ? ' active' : '')}
                  aria-pressed={camera.value === p.key}
                  title={p.label}
                  onClick={() => goCamera(p.key, false)}
                >
                  {p.short}
                </button>
              ))}
            </div>
            <span className="scale-note">
              <Ruler aria-hidden />{' '}
              {result?.experimental
                ? bridge.source === 'experimental_preview'
                  ? 'Deneysel normalize görsel simülasyon • mm_to_world: null • üretim dışı'
                  : 'Deneysel salt-okunur önizleme • mm_to_world: null • üretim dışı'
                : bridge.source === 'api' && bridge.mmToWorld === null
                  ? 'Ölçek kalibre edilmedi: yalnızca rotasyon (°)'
                  : isDemo
                    ? `Birimler: mm (${source?.kind === 'template' ? 'şablon' : 'demo'} ölçeği)`
                    : 'Birimler: mm (tahmini)'}
            </span>
          </div>
        </div>

        <ToolPanel
          bridge={bridge}
          deformError={deformError}
          safetyReport={safetyReport}
          experimental={result?.experimental}
          previewMetadata={previewMetadata}
          onActivate={(cam) => goCamera(cam, true)}
          onSelect={setActiveTool}
          onCompare={() => setStep('compare')}
        />
      </section>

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
