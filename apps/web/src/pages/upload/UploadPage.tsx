import { ArrowLeftRight, ArrowRight, Box, Circle, CircleAlert, CircleCheck, CircleX, Expand, FlaskConical, FolderOpen, Image as ImageIcon, LoaderCircle, SkipForward, Star, TriangleAlert, UserCheck, Video, WandSparkles, X, type LucideIcon } from 'lucide-react';
import { useCallback, useEffect, useRef, useState, type DragEvent, type ReactNode } from 'react';
import { API_MODE, FLAME_PREVIEW_MODE, client } from '../../api/client';
import { useSimulation } from '../../state/simulationStore';
import type { Health, JobState, ReconstructionFiles, ReconstructionResult } from '../../types/contracts';
import { BiometricRing, type BiometricRingHandle } from './BiometricRing';
import {
  PROFILES,
  REQUIRED,
  SLOT_LABEL,
  demoPortrait,
  hasAngleHint,
  pickSlot,
  validateFile,
  type SlotItem,
  type SlotKey,
  type Slots,
} from './uploadModel';
import { useReconstructionJob } from './useReconstructionJob';
import '../../styles/upload.css';

type Banner = { type: 'info' | 'warn' | 'error'; text: string } | null;

const STAGES: Array<{ state: JobState; label: string; pct: number }> = [
  { state: 'validating', label: '1. Dosya ve görüntü doğrulama', pct: 10 },
  { state: 'queued', label: '2. İşlem sırasına alındı', pct: 25 },
  { state: 'reconstructing', label: '3. Kişiye özgü 3D kafa geometrisi', pct: 55 },
  { state: 'texturing', label: '4. Fotoğraflardan doku giydirme', pct: 85 },
];

const DEMO: Record<'front' | 'right_45' | 'left_45', [string, string]> = {
  front: ['ÖN 0°', 'demo_on_0.png'],
  right_45: ['SAĞ +45°', 'demo_sag_45.png'],
  left_45: ['SOL -45°', 'demo_sol_45.png'],
};

/** Per-angle controls for the three required rows (pick / drop into this angle, swap angles). */
interface SlotControls {
  slot: SlotKey;
  disabled: boolean;
  onPick(): void;
  onDropFile(file: File): void;
  onMove(to: SlotKey): void;
}

function AttachmentRow({
  item,
  title,
  emptyText,
  badge,
  okBadge,
  icon: Icon,
  onRemove,
  controls,
  extraTools,
}: {
  item?: SlotItem;
  title: string;
  emptyText: string;
  badge: string;
  okBadge: string;
  icon: LucideIcon;
  onRemove(): void;
  controls?: SlotControls;
  extraTools?: ReactNode;
}) {
  const [over, setOver] = useState(false);
  const status = item?.status;
  const dropProps = controls && !controls.disabled
    ? {
        onDragOver: (e: DragEvent) => {
          e.preventDefault();
          e.stopPropagation();
          setOver(true);
        },
        onDragLeave: () => setOver(false),
        onDrop: (e: DragEvent) => {
          e.preventDefault();
          e.stopPropagation();
          setOver(false);
          const file = e.dataTransfer.files[0];
          if (file) controls.onDropFile(file);
        },
      }
    : {};
  return (
    <div className={'att-row' + (status ? ' ' + status : '') + (controls ? ' slot' : '') + (over ? ' drop-over' : '')} {...dropProps}>
      <div className="att-thumb">
        {item?.previewUrl ? <img src={item.previewUrl} alt={`${title} önizleme`} title={item.name} style={{ display: 'block' }} /> : <Icon aria-hidden />}
      </div>
      <div className="att-meta">
        <div className="att-line">
          <div className="att-title">{title}</div>
          <span className="att-badge">{!item ? badge : status === 'ok' ? okBadge : 'Hatalı'}</span>
          {item && (
            <button type="button" className="att-del" title="Kaldır" aria-label={`${title} dosyasını kaldır`} onClick={onRemove}>
              <X aria-hidden />
            </button>
          )}
        </div>
        <div className="att-sub" title={item?.error ?? item?.name}>
          {!item ? emptyText : status === 'ok' ? `${item.name} • Dosya uygun` : item.error}
        </div>
        {controls && (
          <div className="att-tools">
            <button type="button" className="att-pick" disabled={controls.disabled} onClick={controls.onPick}>
              <FolderOpen aria-hidden /> {item ? 'Değiştir' : 'Seç'}
            </button>
            {item && (
              <label className="att-move" title="Fotoğraf yanlış açıdaysa doğru açıyı seçin; iki açının fotoğrafı yer değiştirir">
                <ArrowLeftRight aria-hidden />
                <select
                  value={controls.slot}
                  disabled={controls.disabled}
                  aria-label={`${title} fotoğrafının açısı`}
                  onChange={(e) => controls.onMove(e.target.value as SlotKey)}
                >
                  {REQUIRED.map((k) => (
                    <option key={k} value={k}>
                      {SLOT_LABEL[k]}
                    </option>
                  ))}
                </select>
              </label>
            )}
          </div>
        )}
        {extraTools && <div className="att-tools">{extraTools}</div>}
      </div>
    </div>
  );
}

export function UploadPage() {
  const { setStep, setResult, startTimer, stopTimer } = useSimulation();
  const [slots, setSlots] = useState<Slots>({});
  const [lastUpdated, setLastUpdated] = useState<SlotKey | null>(null);
  const [consent, setConsent] = useState(false);
  const [banner, setBanner] = useState<Banner>(null);
  const [dragOver, setDragOver] = useState(false);
  const [previewHealth, setPreviewHealth] = useState<Health | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const ring = useRef<BiometricRingHandle>(null);

  useEffect(() => {
    if (API_MODE !== 'api') return;
    let alive = true;
    client
      .health()
      .then((h) => {
        if (alive) setPreviewHealth(h);
      })
      .catch(() => {
        if (alive) setPreviewHealth(null);
      });
    return () => {
      alive = false;
    };
  }, []);

  const isPreviewMode = FLAME_PREVIEW_MODE || previewHealth?.experimental_preview === true;

  // Latest slots for async handlers (validation awaits between files).
  const slotsRef = useRef(slots);
  slotsRef.current = slots;

  // Revoke preview URLs on unmount.
  useEffect(
    () => () => Object.values(slotsRef.current).forEach((s) => s?.previewUrl && URL.revokeObjectURL(s.previewUrl)),
    [],
  );

  const onReady = useCallback(
    (r: ReconstructionResult) => {
      setResult(r);
    },
    [setResult],
  );
  const job = useReconstructionJob(onReady, stopTimer);
  const busy = job.phase.kind === 'running';
  const ready = job.phase.kind === 'ready';

  const setSlot = (key: SlotKey, item: SlotItem | undefined) => {
    const old = slotsRef.current[key];
    if (old?.previewUrl) URL.revokeObjectURL(old.previewUrl);
    const next = { ...slotsRef.current, [key]: item };
    if (!item) delete next[key];
    slotsRef.current = next;
    setSlots(next);
    setLastUpdated(item?.status === 'ok' ? key : null);
  };

  const inputsChanged = () => {
    // Inputs changed after a model was built: the old model no longer matches them.
    if (job.phase.kind !== 'idle' && !busy) {
      job.reset();
      setResult(null);
    }
  };

  /** target = the angle row the file was dropped on / picked for; otherwise chosen from the name. */
  const addFiles = async (list: FileList | File[], target?: SlotKey) => {
    if (busy) return;
    const files = Array.from(list);
    let guessed = 0;
    for (const file of target ? files.slice(0, 1) : files) {
      // Not a photo or video at all: reject without occupying a slot.
      if (!file.type.startsWith('image/') && !file.type.startsWith('video/')) {
        ring.current?.shake();
        setBanner({ type: 'error', text: isPreviewMode ? `"${file.name}" desteklenmiyor. JPEG/PNG fotoğraf yükleyin.` : `"${file.name}" desteklenmiyor. JPEG/PNG fotoğraf veya MP4 video yükleyin.` });
        continue;
      }
      if (isPreviewMode && (target === 'video' || file.type.startsWith('video/'))) {
        setBanner({ type: 'error', text: 'Video bu önizlemede desteklenmiyor / Video unsupported. Fotoğraf yükleyin.' });
        continue;
      }
      const slot = target ?? pickSlot(file, slotsRef.current);
      if (!slot) {
        ring.current?.shake();
        setBanner({ type: 'error', text: `"${file.name}" için boş yer yok. Önce sağdaki listeden bir girdiyi kaldırın.` });
        continue;
      }
      const error = await validateFile(file, slot);
      const isImage = slot !== 'video' && file.type.startsWith('image/');
      setSlot(slot, {
        file,
        name: file.name,
        previewUrl: isImage ? URL.createObjectURL(file) : null,
        status: error ? 'err' : 'ok',
        error: error ?? undefined,
      });
      inputsChanged();
      if (error) {
        ring.current?.shake();
        setBanner({ type: 'error', text: `${SLOT_LABEL[slot]}: ${error}` });
      } else if (!target && isImage && !hasAngleHint(file.name)) {
        guessed++;
        setBanner({
          type: 'warn',
          text:
            guessed > 1
              ? `${guessed} fotoğrafın adında açı bilgisi yok; sırayla yerleştirildi. Sağdaki önizlemelerden açıları kontrol edin, yanlışsa açı menüsünden değiştirin.`
              : `"${file.name}" adında açı bilgisi yok; ${SLOT_LABEL[slot]} olarak yerleştirildi. Önizlemeden kontrol edin.`,
        });
      } else if (!guessed) {
        setBanner({ type: 'info', text: `"${file.name}" → ${SLOT_LABEL[slot]} olarak eklendi.` });
      }
    }
  };

  /** Move a photo to another required angle; whatever was there takes its place (swap). */
  const moveSlot = (from: SlotKey, to: SlotKey) => {
    if (busy || from === to) return;
    const cur = slotsRef.current;
    const next: Slots = { ...cur, [to]: cur[from], [from]: cur[to] };
    if (!next[from]) delete next[from];
    if (!next[to]) delete next[to];
    // Preview URLs move with their items, so nothing is revoked here.
    slotsRef.current = next;
    setSlots(next);
    setLastUpdated(next[to]?.status === 'ok' ? to : null);
    inputsChanged();
    setBanner({
      type: 'info',
      text: cur[to] ? `${SLOT_LABEL[from]} ↔ ${SLOT_LABEL[to]} fotoğrafları yer değiştirdi.` : `Fotoğraf ${SLOT_LABEL[to]} açısına taşındı.`,
    });
  };

  // One hidden input serves the dropzone (any angle) and each row (that angle only).
  const pickTarget = useRef<SlotKey | undefined>(undefined);
  const openPicker = (target?: SlotKey) => {
    pickTarget.current = target;
    if (input.current) input.current.multiple = !target;
    input.current?.click();
  };

  const remove = (keys: SlotKey[]) => {
    if (busy) return;
    keys.forEach((k) => setSlot(k, undefined));
    inputsChanged();
  };

  const okCount = REQUIRED.filter((k) => slots[k]?.status === 'ok').length;
  const allOk = okCount === 3;
  const optionalBad = [...PROFILES, 'video' as const].some((k) => slots[k]?.status === 'err');
  const canGenerate = allOk && !optionalBad && consent && !busy && !ready;
  const profiles = PROFILES.map((k) => slots[k]).filter(Boolean) as SlotItem[];

  const generate = () => {
    const files = Object.fromEntries(
      Object.entries(slots)
        .filter(([, v]) => v?.status === 'ok')
        .map(([k, v]) => [k, v!.file]),
    ) as unknown as ReconstructionFiles;
    setBanner(null);
    startTimer();
    void job.start(files, consent);
  };

  // ---- Mock-only demo helpers (from the design's demo buttons) ----
  const addDemo = async (key: keyof typeof DEMO) => {
    const [label, name] = DEMO[key];
    const file = await demoPortrait(label, name);
    setSlot(key, { file, name, previewUrl: URL.createObjectURL(file), status: 'ok' });
    inputsChanged();
  };
  const stepDemo = async () => {
    const next = REQUIRED.find((k) => slotsRef.current[k]?.status !== 'ok') as keyof typeof DEMO | undefined;
    if (!next) {
      remove(REQUIRED);
      setBanner({ type: 'info', text: 'Tarama sıfırlandı. Tekrar "Tek Tek Simüle Et" ile başlayabilirsiniz.' });
      return;
    }
    await addDemo(next);
    if (next === 'left_45') setConsent(true);
    setBanner({ type: 'info', text: `${REQUIRED.indexOf(next) + 1}/3 • ${SLOT_LABEL[next]} demo görseliyle eklendi.` });
  };
  const fillDemo = async () => {
    for (const k of REQUIRED) await addDemo(k as keyof typeof DEMO);
    setConsent(true);
    setBanner({ type: 'info', text: '3 zorunlu açı demo görselleriyle eşleştirildi (mock).' });
  };
  const errorDemo = async () => {
    const file = await demoPortrait('HATALI', 'demo_hatali.png');
    setSlot('right_45', {
      file,
      name: file.name,
      previewUrl: URL.createObjectURL(file),
      status: 'err',
      error: 'Örnek hata: dosya doğrulanamadı',
    });
    inputsChanged();
    ring.current?.shake();
    setBanner({ type: 'error', text: 'Sağ Çapraz (+45°) doğrulanamadı. Sağ yay kırmızıyla işaretlendi (hata testi).' });
  };

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    void addFiles(e.dataTransfer.files);
  };

  const pillText = allOk
    ? '%100 • 3D Yüz Taraması Tamamlandı ✓'
    : okCount > 0
      ? `%${Math.round((okCount / 3) * 100)} • ${3 - okCount} Açı Kaldı`
      : '%0 • 3 Açı Bekleniyor';

  // ---- Pipeline view ----
  const phase = job.phase;
  const currentIdx = phase.kind === 'running' ? STAGES.findIndex((s) => s.state === phase.status) : -1;
  const pct =
    phase.kind === 'ready' ? 100 : phase.kind === 'running' ? (STAGES[currentIdx]?.pct ?? 0) : 0;
  const stageState = (s: (typeof STAGES)[number], i: number): 'done' | 'active' | 'err' | '' => {
    if (phase.kind === 'ready') return 'done';
    if (phase.kind === 'running') return i < currentIdx ? 'done' : i === currentIdx ? 'active' : '';
    if (phase.kind === 'failed') {
      if (phase.error.stage === s.state) return 'err';
      return phase.history.includes(s.state) ? 'done' : '';
    }
    return '';
  };
  const isMockResult = phase.kind === 'ready' && phase.result.mock;
  const isExperimentalResult = phase.kind === 'ready' && Boolean(phase.result.experimental);

  return (
    <>
      <section className="page-heading">
        <div>
          <div className="eyebrow">
            {isPreviewMode
              ? 'ADIM 1 / 3 • FLAME DENEYSEL ÖNİZLEME (YEREL)'
              : 'ADIM 1 / 3 • 3D YÜZ TARAMA HAVUZU'}
          </div>
          <h1>Hasta Görsellerini Yükleyin</h1>
          <p className="subtitle">
            Ön (0°), Sağ Çapraz (+45°) ve Sol Çapraz (-45°) fotoğraflarını yükledikçe 3D yüz tarama halkası tamamlanır.
          </p>
        </div>

        {API_MODE === 'mock' && (
          <div className="heading-actions">
            <button className="ghost-btn" onClick={stepDemo} disabled={busy} title="Açıları tek tek yükleyerek halka dolumunu izle">
              <SkipForward style={{ color: 'var(--primary)' }} aria-hidden /> Tek Tek Simüle Et
            </button>
            <button className="ghost-btn" onClick={errorDemo} disabled={busy} title="Geçersiz fotoğraf uyarı sistemini test et">
              <CircleAlert style={{ color: 'var(--warning)' }} aria-hidden /> Hata Testi
            </button>
            <button className="ghost-btn" onClick={fillDemo} disabled={busy}>
              <WandSparkles style={{ color: 'var(--primary)' }} aria-hidden /> Tümünü Doldur
            </button>
          </div>
        )}
      </section>

      {isPreviewMode && (
        <div className="preview-warning-banner" role="note" data-testid="experimental-preview-banner">
          <FlaskConical aria-hidden />
          <div>
            <strong>
              {previewHealth?.banner ?? 'EXPERIMENTAL — UNVERIFIED ANATOMICAL MAPPING'} • FLAME Deneysel Önizleme
            </strong>
            <span>
              Kişisel fotoğraflarınız yalnızca bu Mac üzerinde yerel olarak işlenir; GitHub veya dış sunucuya gönderilmez.
              Anatomik eşleme, burun maskeleri ve milimetre ölçeği henüz onaylanmadığı için model salt-okunur üretilir (
              <code>production_allowed=false</code>, <code>mm_to_world=null</code>).
            </span>
          </div>
        </div>
      )}

      <div className="upload-layout">
        <div className="drop-card">
          <input
            ref={input}
            type="file"
            accept={isPreviewMode ? "image/jpeg,image/png" : "image/jpeg,image/png,video/mp4"}
            multiple
            hidden
            onChange={(e) => {
              if (e.target.files) void addFiles(e.target.files, pickTarget.current);
              e.target.value = '';
              pickTarget.current = undefined;
            }}
          />

          <div
            className={'unified-dropzone' + (dragOver ? ' dragover' : '') + (allOk ? ' all-complete' : '')}
            onClick={() => openPicker()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={onDrop}
          >
            <BiometricRing ref={ring} slots={slots} lastUpdated={lastUpdated} />

            <div className={'scan-percent-pill' + (allOk ? ' complete' : okCount > 0 ? ' active' : '')}>
              <Expand aria-hidden />
              <span>{pillText}</span>
            </div>

            <h2>{isPreviewMode ? "Fotoğrafları Buraya Sürükleyin" : "Fotoğrafları veya Videoyu Buraya Sürükleyin"}</h2>
            <p>
              Yüklediğiniz her açı (<strong>Ön 0°</strong>, <strong>Sağ +45°</strong>, <strong>Sol -45°</strong>) yukarıdaki 3D
              tarama halkasının ilgili bölgesini ve sağdaki listeyi otomatik doldurur. Dosya adında <em>on / sag / sol / profil</em>{' '}
              geçerse doğru açıya yerleşir; geçmiyorsa fotoğrafı sağdaki listede ilgili açının satırına bırakın.
            </p>

            <div className="drop-cta-row">
              <button
                type="button"
                className="select-files-btn"
                onClick={(e) => {
                  e.stopPropagation();
                  openPicker();
                }}
              >
                <FolderOpen aria-hidden /> Dosya Seç (Çoklu Seçim)
              </button>
            </div>

            {banner && (
              <div className={`validation-banner ${banner.type}`}>
                {banner.type === 'info' ? <CircleCheck aria-hidden /> : <TriangleAlert aria-hidden />}
                <span>{banner.text}</span>
              </div>
            )}
          </div>

          <div className="guide-optional-bar">
            <span>
              <Star aria-hidden /> <strong>İsteğe Bağlı Ekler:</strong> Sağ/Sol Profil ({isPreviewMode ? '70–80°' : '±90°'}) fotoğrafları gönderilir;
              rekonstrüksiyonda kullanılıp kullanılmadığı sunucu sonucuna bağlıdır.
            </span>
            <span>
              <strong>{isPreviewMode ? 'Video desteklenmiyor / Video unsupported — fotoğraf yükleyin.' : '5–10 sn Dönüş Videosu (MP4, +5 Bonus Puan)'}</strong>
            </span>
          </div>
        </div>

        <aside className="summary-card">
          <div className="summary-header">
            <h3>Yüklenen Girdiler</h3>
            <span className={'counter-badge' + (allOk ? ' ready' : '')}>{okCount} / 3 Zorunlu</span>
          </div>

          <div className="attachment-group-label">Zorunlu Açılar</div>
          <p className="attachment-hint">
            Önizlemelerin doğru açıda olduğunu kontrol edin. Uygulama yalnızca dosyayı denetler; açıyı model oluşturulurken
            yapay zekâ doğrular.
          </p>
          <div className="attachment-list">
            {REQUIRED.map((k) => (
              <AttachmentRow
                key={k}
                item={slots[k]}
                title={SLOT_LABEL[k]}
                emptyText="Henüz fotoğraf yüklenmedi"
                badge="Bekliyor"
                okBadge="Hazır ✓"
                icon={ImageIcon}
                onRemove={() => remove([k])}
                controls={{
                  slot: k,
                  disabled: busy,
                  onPick: () => openPicker(k),
                  onDropFile: (f) => void addFiles([f], k),
                  onMove: (to) => moveSlot(k, to),
                }}
              />
            ))}
          </div>

          {isPreviewMode && <details className="attachment-hint" open>
            <summary>Çekim rehberi / Capture guide</summary>
            <p>3 fotoğraf: hızlı önizleme. Burun profili için en az bir kabul edilmiş 70–80° fotoğraf gerekir.
              Ön 0°, sağ +45°, sol −45°, sağ +70–80°, sol −70–80° çekin.</p>
            <p>Arka kamera, tek sabit 2x veya 3x lens; göz hizası, 1.5–2 m, yumuşak ışık,
              nötr ifade. Kamera sabit, başı çevirin. Portre modu/filtre kullanmayın.
              Orijinal JPEG dosyalarını AirDrop ile aktarın; WhatsApp kullanmayın.</p>
            <p lang="en">Use one fixed rear-camera lens (2x or 3x), eye level, 1.5–2 m away,
              diffuse light and a neutral expression. Rotate your head, keep the camera fixed.
              Transfer original JPEGs with EXIF; avoid portrait mode, filters and messaging compression.
              Three photos give a quick preview; nasal profile support needs an accepted 70–80° source.
              Video is unsupported. HEIC must first be exported locally to JPEG.</p>
          </details>}
          <div className="attachment-group-label">İsteğe Bağlı Eklentiler</div>
          <div className="attachment-list">
            <AttachmentRow
              item={
                profiles.length
                  ? {
                      ...profiles[profiles.length - 1],
                      status: profiles.some((p) => p.status === 'err') ? 'err' : 'ok',
                      name: `${profiles.length} profil fotoğrafı eklendi`,
                      error: profiles.find((p) => p.status === 'err')?.error,
                    }
                  : undefined
              }
              title="Sağ / Sol Profil Desteği (70–80°)"
              emptyText="İsteğe bağlı profil netleştirme"
              badge="0 / 2"
              okBadge={`${profiles.length} / 2 eklendi`}
              icon={UserCheck}
              onRemove={() => remove(PROFILES)}
              extraTools={
                <>
                  <button
                    type="button"
                    className="att-pick"
                    disabled={busy}
                    onClick={() => openPicker('right_profile')}
                  >
                    <FolderOpen aria-hidden /> Sağ +70–80° {slots.right_profile ? '✓' : 'Seç'}
                  </button>
                  <button
                    type="button"
                    className="att-pick"
                    disabled={busy}
                    onClick={() => openPicker('left_profile')}
                  >
                    <FolderOpen aria-hidden /> Sol -70–80° {slots.left_profile ? '✓' : 'Seç'}
                  </button>
                </>
              }
            />
            {!isPreviewMode && <AttachmentRow
              item={slots.video}
              title={SLOT_LABEL.video}
              emptyText="Eklenirse +5 bonus puan"
              badge="+5 Bonus"
              okBadge="Eklendi ✓"
              icon={Video}
              onRemove={() => remove(['video'])}
            />}
          </div>

          <label className="consent-label">
            <input type="checkbox" checked={consent} disabled={busy} onChange={(e) => setConsent(e.target.checked)} />
            <span>
              Yüklenen yüz görüntülerinin yalnızca bu simülasyon kapsamında işleneceğini ve etkinlik sonunda silineceğini
              onaylıyorum.
            </span>
          </label>

          <button className="primary-cta" disabled={!canGenerate} onClick={generate}>
            {busy ? <LoaderCircle className="spin" aria-hidden /> : <Box aria-hidden />}
            <span>{phase.kind === 'failed' ? 'Tekrar Dene' : busy ? 'Model Oluşturuluyor…' : '3D Kafa Modelini Oluştur'}</span>
          </button>

          {isPreviewMode && phase.kind === 'failed' && phase.error.preview_view_states && (
            <div className="attachment-hint" data-testid="rejected-view-evidence">
              <strong>Fotoğraf değerlendirmesi / Capture validation</strong>
              {Object.entries(phase.error.preview_view_states).map(([role, view]) => (
                <p key={role}>{role}: {view.state === 'not_provided' ? 'Yüklenmedi' :
                  view.state === 'provided_and_accepted' ? 'Doğrulandı' :
                  view.issues?.includes('not_evaluated_due_to_required_view_failure') ? 'Henüz değerlendirilmedi' :
                  view.state === 'provided_but_rejected' ? 'Reddedildi' : 'Atlandı'}
                  {view.hint ? ` · ${view.hint}` : ''}</p>
              ))}
            </div>
          )}
          {phase.kind !== 'idle' && (
            <div className="pipeline-box visible">
              <div className="pipeline-head">
                <span style={phase.kind === 'failed' ? { color: 'var(--danger)' } : undefined}>
                  {phase.kind === 'ready'
                    ? isMockResult
                      ? '3D Model Hazır ✓ (Mock)'
                      : isExperimentalResult
                        ? '3D Model Hazır ✓ (Deneysel Önizleme)'
                        : '3D Model Hazır ✓'
                    : phase.kind === 'failed'
                      ? 'Model oluşturulamadı'
                      : 'Model üretiliyor...'}
                </span>
                <strong>{API_MODE === 'api' && phase.kind === 'running' ? `Aşama ${currentIdx + 1}/${STAGES.length}` : `${pct}%`}</strong>
              </div>
              {(API_MODE === 'mock' || phase.kind === 'ready') && (
                <div className="progress-bar">
                  <div className="progress-fill" style={{ width: pct + '%' }} />
                </div>
              )}
              <div className="stage-list">
                {STAGES.map((s, i) => {
                  const st = stageState(s, i);
                  const icon =
                    st === 'done' ? (
                      <CircleCheck aria-hidden />
                    ) : st === 'active' ? (
                      <LoaderCircle className="spin" aria-hidden />
                    ) : st === 'err' ? (
                      <CircleX aria-hidden />
                    ) : (
                      <Circle aria-hidden />
                    );
                  return (
                    <div key={s.state} className={'stage-row ' + st}>
                      {icon} {s.label}
                    </div>
                  );
                })}
              </div>

              {phase.kind === 'failed' && (
                <div className="validation-banner error" style={{ marginTop: 12 }}>
                  <TriangleAlert aria-hidden />
                  <span>
                    {phase.error.message} <small>({phase.error.code})</small>
                  </span>
                </div>
              )}

              {isMockResult && (
                <div className="validation-banner info" style={{ marginTop: 12 }}>
                  <FlaskConical aria-hidden />
                  <span>Mock sonuç: gerçek bir 3D rekonstrüksiyon değildir.</span>
                </div>
              )}

              {isExperimentalResult && (
                <div className="validation-banner warn" style={{ marginTop: 12 }} data-testid="experimental-result-note">
                  <FlaskConical aria-hidden />
                  <span>
                    {phase.result.experimental?.banner}: Onaysız eşleme ile üretildi; stüdyo salt-okunur önizleme modundadır.
                  </span>
                </div>
              )}

              {ready && (
                <button className="next-screen-btn visible" onClick={() => setStep('studio')}>
                  <span>3D Burun Stüdyosuna Geç</span>
                  <ArrowRight aria-hidden />
                </button>
              )}
            </div>
          )}
        </aside>
      </div>
    </>
  );
}
