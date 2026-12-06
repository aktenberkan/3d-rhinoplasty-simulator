import { CircleCheck, Code, Download, FileArchive, FileOutput, Image as ImageIcon, LoaderCircle, X, type LucideIcon } from 'lucide-react';
import { useEffect, useState, type ReactNode } from 'react';
import { API_MODE, fileUrl } from '../../api/client';
import { useSimulation } from '../../state/simulationStore';
import { BONUS_KEYS, CORE_KEYS } from '../../studio/tools';
import type { ModelArtifact } from '../../types/contracts';
import { attenuationSummary, describeDeformError } from '../../components/DeformNotes';
import type { DeformReport } from '../../three/deform';
import type { DeformationBridge } from '../../three/DeformationBridge';
import { downloadBytes, exportModifiedGlb } from '../../three/exportGlb';
import { sha256Hex, type ModelSource } from '../../three/modelSource';
import { name as APP_NAME, version as APP_VERSION } from '../../../package.json';

/** Strictly shared/contracts/changes.schema.json: six core tools, model scale and axes. */
function buildModifications(
  model: ModelArtifact | undefined,
  params: Record<string, number>,
  createdAt: string,
  templateMmToWorld: number | null = null,
) {
  // Template mode only: the scale comes from the template sidecar and is valid for that mesh alone.
  const templateScale =
    templateMmToWorld !== null
      ? {
          unit: 'mm_estimated' as const,
          mm_to_world: templateMmToWorld,
          source: 'other' as const,
          notes: 'Generic head template (not a reconstruction); scale from head_template.meta.json, valid for this template only.',
        }
      : null;
  const scale = templateScale ?? model?.scale ?? { unit: 'mm_estimated' as const, mm_to_world: null, source: 'pending_calibration' as const };
  return {
    schema_version: '1.0',
    subject_id: model?.subject_id ?? 'K1-mock',
    model_id: model?.model_id ?? 'K1-mock-demo',
    coordinate_system: 'RH_Y_UP_Z_FORWARD',
    scale: {
      unit: scale.unit,
      mm_to_world: scale.mm_to_world,
      source: scale.source,
      ...(scale.notes ? { notes: scale.notes } : {}),
    },
    modifications: Object.fromEntries(CORE_KEYS.map((k) => [k, params[k]])),
    // Optional in the schema: when and with which frontend build the file was written.
    created_at: createdAt,
    app_version: `${APP_NAME}@${APP_VERSION}`,
  };
}

function downloadJson(obj: unknown, name: string) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

function Row({ title, chip, desc, children }: { title: string; chip: string; desc: ReactNode; children: ReactNode }) {
  return (
    <div className="export-row">
      <div>
        <strong>
          {title} <span className="fmt-chip">{chip}</span>
        </strong>
        <span>{desc}</span>
      </div>
      <div className="export-btns">{children}</div>
    </div>
  );
}

function Status({ state, idle }: { state: GlbState; idle: string }) {
  if (state.error) return <span className="why">{state.error}</span>;
  if (state.note) return <span className="ok-note">{state.note}</span>;
  return <>{idle}</>;
}

function FileLink({ href, label, icon: Icon = Download, why }: { href?: string; label: string; icon?: LucideIcon; why: string }) {
  if (!href) {
    return (
      <button className="dl-btn" disabled title={why}>
        <Icon aria-hidden /> {label}
      </button>
    );
  }
  return (
    <a className="dl-btn" href={fileUrl(href)} download>
      <Icon aria-hidden /> {label}
    </a>
  );
}

type GlbState = { busy: boolean; note?: string; error?: string };

export function ExportModal({
  open,
  onClose,
  bridge,
  source,
  afterPositions,
  deformError,
  safetyReport,
}: {
  open: boolean;
  onClose(): void;
  bridge: DeformationBridge;
  source: ModelSource | null;
  afterPositions: Float32Array | null;
  deformError: string | null;
  safetyReport: DeformReport | null;
}) {
  const { result, params, textureView } = useSimulation();
  const [orig, setOrig] = useState<GlbState>({ busy: false });
  const [mod, setMod] = useState<GlbState>({ busy: false });
  const [completed, setCompleted] = useState<GlbState>({ busy: false });
  const demo = source?.kind === 'demo' || source?.kind === 'template';
  const localName = source?.kind === 'template' ? 'Şablon model' : 'Demo model';
  const prefix = source?.kind === 'template' ? 'head_template_' : demo ? 'demo_model_' : '';
  const templateMm = source?.template?.mm_to_world ?? null;

  // The bytes are the ones the viewer loaded; re-hash before download to prove they are unchanged.
  const downloadOriginal = async () => {
    if (!source) return;
    setOrig({ busy: true });
    const sha = await sha256Hex(source.bytes);
    if (sha !== source.sha256) {
      setOrig({ busy: false, error: 'Orijinal GLB baytları değişmiş görünüyor; indirme durduruldu.' });
      return;
    }
    downloadBytes(source.bytes, source.fileName);
    setOrig({ busy: false, note: 'SHA-256 ' + sha.slice(0, 16) + '… (yüklenen dosyayla aynı)' });
  };

  const downloadModified = async () => {
    if (!source) return;
    setMod({ busy: true });
    try {
      const positions = afterPositions ?? (source.geometry.attributes.position.array as Float32Array);
      const textureUrl = textureView === 'completed' && result?.artifacts?.texture_completed
        ? fileUrl(result.artifacts.texture_completed) : undefined;
      const out = await exportModifiedGlb(source, positions, textureUrl);
      const outName = isExperimental ? 'flame_experimental_edited_UNVERIFIED.glb' : prefix + 'modified.glb';
      downloadBytes(out.bytes, outName);
      setMod({ busy: false, note: 'Yeniden açılıp doğrulandı • SHA-256 ' + out.sha256.slice(0, 16) + '…' });
    } catch (e) {
      setMod({ busy: false, error: (e as Error).message });
    }
  };

  const downloadCompleted = async () => {
    if (!source || !result?.artifacts?.texture_completed) return;
    setCompleted({ busy: true });
    try {
      const out = await exportModifiedGlb(source,
        source.geometry.attributes.position.array as Float32Array,
        fileUrl(result.artifacts.texture_completed));
      downloadBytes(out.bytes, 'flame_experimental_completed_UNVERIFIED.glb');
      setCompleted({ busy: false, note: 'Tamamlanmış doku gömülü; yeniden açılıp doğrulandı.' });
    } catch (e) {
      setCompleted({ busy: false, error: (e as Error).message });
    }
  };

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;
  const isExperimental = Boolean(result?.experimental);
  const expNormalized = bridge.source === 'experimental_preview';
  const model = result?.model;
  const artifacts = result?.artifacts ?? {};
  const modifications = {
    ...buildModifications(model, params, new Date().toISOString(), templateMm),
    ...(expNormalized ? { unit_mode: 'normalized_preview_units' } : {}),
  };
  const code = modifications.subject_id;
  const noRealModel = API_MODE === 'mock' ? 'Demo modelde doku GLB içine gömülü; ayrı PNG yok.' : 'Sonuçta bu dosya yok.';
  const modBlock = !source
    ? 'Model yüklenmedi.'
    : isExperimental && !expNormalized
      ? result!.experimental!.readonly_reason
      : !bridge.available
        ? 'Burun maskeleri bağlanmadı: ' + bridge.reason
        : deformError
          ? describeDeformError(deformError).text
          : null;
  const attenuated = attenuationSummary(safetyReport);

  return (
    <div className="modal-backdrop open" onClick={(e) => e.target === e.currentTarget && onClose()}>
      <div className="export-modal" role="dialog" aria-modal="true" aria-labelledby="export-title">
        <div className="modal-head">
          <h3 id="export-title">
            <FileOutput style={{ color: 'var(--primary)', marginRight: 7 }} aria-hidden />
            Model ve Değişiklikleri Dışa Aktar
          </h3>
          <button className="modal-close" onClick={onClose} aria-label="Kapat">
            <X aria-hidden />
          </button>
        </div>

        <div className="export-required">
          <CircleCheck aria-hidden />
          <span>
            {isExperimental
              ? `${result!.experimental!.banner} • Yalnızca yerel deneysel önizleme çıktısıdır (production_allowed=false, mm_to_world=null).`
              : <>Zorunlu teslim: <strong>GLB veya OBJ + doku</strong>. Tüm dosyalar aynı mesh topolojisini ve RH_Y_UP_Z_FORWARD eksenini kullanır.</>}
          </span>
        </div>

        <div className="export-options">
          <div className="export-group-label">3D Modeller</div>
          <Row
            title={demo ? `Orijinal Model (${localName})` : isExperimental ? 'Deneysel FLAME Modeli (Onaysız)' : 'Orijinal 3D Kafa Modeli'}
            chip={isExperimental ? 'flame_experimental_UNVERIFIED.glb' : (source?.fileName ?? 'original.glb')}
            desc={<Status state={orig} idle={demo ? `${localName}: kişiye özgü değil, gerçek rekonstrüksiyon değil. Doku gömülü.` : isExperimental ? 'Kişisel fotoğraflardan üretilmiş salt-okunur deneysel GLB (onaysız eşleme)' : 'Düzenlenmemiş, doku gömülü GLB; baytlar değiştirilmeden indirilir'} />}
          >
            <button className="dl-btn" onClick={downloadOriginal} disabled={!source || orig.busy}>
              <Download aria-hidden /> GLB
            </button>
            <FileLink label="OBJ" why="OBJ dönüşümü sonraki adımda eklenecek." />
            {result?.artifacts?.texture_completed && <>
              <button className="dl-btn" onClick={downloadCompleted} disabled={!source || completed.busy}>
                <Download aria-hidden /> Tamamlanmış GLB
              </button>
              {(completed.note || completed.error) && <Status state={completed} idle="" />}
            </>}
          </Row>
          <Row
            title={demo ? `Düzenlenmiş Model (${localName})` : expNormalized ? 'Düzenlenmiş Deneysel Model (Normalize)' : 'Düzenlenmiş 3D Kafa Modeli'}
            chip={expNormalized ? 'flame_experimental_edited_UNVERIFIED.glb' : prefix + 'modified.glb'}
            desc={
              modBlock ? (
                <span className="why">{modBlock}</span>
              ) : (
                <>
                  <Status
                    state={mod}
                    idle={
                      expNormalized
                        ? `Normalize deneysel burun önizleme geometrisi (mm_to_world=null) · ${textureView === 'completed' ? 'tamamlanmış' : 'gözlenen'} doku gömülü`
                        : 'Güvenlik motorunun kabul ettiği geometri; nominal talep gerçekleşmiş ölçüm değildir'
                    }
                  />
                  {attenuated && (
                    <span className="why">
                      Mesh güvenliği için istenen değişiklik azaltıldı ({attenuated}); GLB, modelde gösterilen azaltılmış hâli içerir.
                    </span>
                  )}
                </>
              )
            }
          >
            <button className="dl-btn" onClick={downloadModified} disabled={!!modBlock || mod.busy} title={modBlock ?? undefined}>
              {mod.busy ? <LoaderCircle className="spin" aria-hidden /> : <Download aria-hidden />} GLB
            </button>
            <FileLink label="OBJ" why="OBJ dönüşümü sonraki adımda eklenecek." />
          </Row>
          <Row title="Fotoğraf Dokusu (Gözlenen)" chip={isExperimental ? 'albedo_UNVERIFIED.png' : 'albedo.png'} desc="Gözlenen fotoğraf UV ten dokusu">
            <FileLink href={artifacts.texture} label="PNG İndir" icon={ImageIcon} why={noRealModel} />
          </Row>
          {artifacts.texture_completed && (
            <Row title="Tamamlanmış Önizleme Dokusu" chip="albedo_completed_UNVERIFIED.png" desc="Gözlenen pikseller + sentetik baş/boyun tamamlama (görsel yaklaşım)">
              <FileLink href={artifacts.texture_completed} label="PNG İndir" icon={ImageIcon} why={noRealModel} />
            </Row>
          )}
          {artifacts.texture_provenance && (
            <Row title="Doku Kaynak / Köken Haritası" chip="texture_provenance_UNVERIFIED.png" desc="Gözlenen, alternatif açı, sentetik ve gözlenmeyen pikseller">
              <FileLink href={artifacts.texture_provenance} label="PNG İndir" icon={ImageIcon} why={noRealModel} />
            </Row>
          )}
          {artifacts.texture_coverage && (
            <Row title="Doku Kapsam ve Hata Haritası" chip="texture_coverage_UNVERIFIED.png" desc="UV üçgen kapsam ve 7 sınıflı tanılama haritası">
              <FileLink href={artifacts.texture_coverage} label="PNG İndir" icon={ImageIcon} why={noRealModel} />
            </Row>
          )}
          {isExperimental && (
            <Row
              title="Deneysel Önizleme Metaverisi (Yerel)"
              chip="reconstruction_metadata.json"
              desc="Sadece yerel inceleme içindir; katılımcı görselleri veya model ikilisi GitHub'a yüklenmemelidir"
            >
              <FileLink href={artifacts.metadata} label="JSON İndir" icon={Code} why={noRealModel} />
            </Row>
          )}

          <div className="export-group-label">Değişiklik Kaydı</div>
          <Row
            title="Değişiklik Parametreleri"
            chip="modifications.json"
            desc={
              <>
                Talep kaydı (changes.schema.json): 6 nominal değer, ölçek ve eksen; gerçekleşmiş mm ölçümü değildir
                {attenuated && <span className="why">Dosyadaki değerler istenen (nominal) değerlerdir; uygulanan genişlik değişimi daha küçüktür.</span>}
              </>
            }
          >
            <button className="dl-btn" disabled={!!modBlock} title={modBlock ?? undefined} onClick={() => downloadJson(modifications, 'modifications.json')}>
              <Code aria-hidden /> JSON İndir
            </button>
          </Row>
          {safetyReport && (
            <Row title="Deformasyon Güvenlik Raporu" chip="deformation_safety.json" desc={safetyReport.attenuated ? 'Talep azaltıldı. Katsayılar gerçekleşmiş mm ölçüsü değildir.' : 'Motor tanılaması; gerçek ölçüm kaydı değildir.'}>
              <button className="dl-btn" disabled={!!modBlock} onClick={() => downloadJson(safetyReport, 'deformation_safety.json')}>
                <Code aria-hidden /> Tanılama JSON
              </button>
            </Row>
          )}
          <Row title="Ek Araç Değerleri" chip="bonus_tools.json" desc="6 ek araç; ortak sözleşmeye eklenene kadar ayrı dosyada">
            <button
              className="dl-btn"
              onClick={() =>
                downloadJson(
                  {
                    subject_id: code,
                    model_id: modifications.model_id,
                    bonus_tools: Object.fromEntries(BONUS_KEYS.map((k) => [k, params[k]])),
                  },
                  'bonus_tools.json',
                )
              }
            >
              <Code aria-hidden /> JSON İndir
            </button>
          </Row>
        </div>

        <pre className="json-preview">{JSON.stringify(modifications, null, 2)}</pre>
        <button className="dl-all-btn" disabled title="Paket indirme, düzenlenmiş model hazır olunca eklenecek.">
          <FileArchive aria-hidden /> Tüm Paketi İndir (.zip)
        </button>
      </div>
    </div>
  );
}
