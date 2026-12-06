import { Box, Camera, Check, Lock, TriangleAlert } from 'lucide-react';
import { useSimulation, type Step } from '../state/simulationStore';
import { CORE_KEYS, TOOL_BY_KEY, formatValue } from '../studio/tools';

const STEPS: Array<{ step: Step; n: number; label: string }> = [
  { step: 'upload', n: 1, label: 'Fotoğraf Yükleme' },
  { step: 'studio', n: 2, label: '3D Burun Düzenleme' },
  { step: 'compare', n: 3, label: 'Öncesi / Sonrası' },
];

function ModelMetaCard() {
  const { result } = useSimulation();
  const model = result?.model;
  const isExperimental = Boolean(result?.experimental);
  const rows: Array<[string, string]> = [
    ['Denek Kodu', model?.subject_id ?? 'K1 (mock)'],
    ['Topoloji', model ? `${model.mesh.vertex_count.toLocaleString('tr-TR')} vertex` : 'Yerel model (mock)'],
    [
      'Doku Kaynağı',
      model?.texture.source === 'projected_user_photos'
        ? isExperimental
          ? 'Foto UV (gözlenmeyen gri)'
          : 'Foto UV'
        : model
          ? 'Yok'
          : 'Yerel doku (mock)',
    ],
    [
      'Ölçek',
      !model
        ? 'mm (yerel model ölçeği)'
        : isExperimental
          ? 'Deneysel • onaysız (salt-okunur)'
          : model.scale.mm_to_world
            ? 'mm (tahmini)'
            : 'Kalibre edilmedi • yalnızca rotasyon',
    ],
  ];
  return (
    <div className="meta-card">
      <h4>
        <span>Model Sözleşmesi</span> <span style={{ color: 'var(--primary)' }}>GLB</span>
      </h4>
      {rows.map(([k, v]) => (
        <div className="meta-row" key={k}>
          <span>{k}</span>
          <strong>{v}</strong>
        </div>
      ))}
    </div>
  );
}

/** Step 3: the contract tool values currently applied to the "after" mesh. */
function ChangesSummary() {
  const { params, result } = useSimulation();
  const normalized = Boolean(result?.experimental);
  const changed = CORE_KEYS.filter((k) => params[k] !== 0);
  return (
    <div className="summary-mini">
      <h4>Uygulanan Değişiklikler</h4>
      {changed.length ? (
        <div className="mini-pill-list">
          {changed.map((k) => (
            <span className="mini-pill" key={k}>
              {TOOL_BY_KEY[k].short} {formatValue(TOOL_BY_KEY[k], params[k], normalized)}
            </span>
          ))}
        </div>
      ) : (
        <span className="mini-empty">Henüz değişiklik yok.</span>
      )}
    </div>
  );
}

export function Sidebar() {
  const { step, setStep, result } = useSimulation();

  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-icon">
          <Box aria-hidden />
        </div>
        <div>
          <div className="brand-name">PRO SICHT</div>
          <div className="brand-sub">3D RHINOPLASTY STUDIO</div>
        </div>
      </div>

      <div className="nav-label">SİMÜLASYON AKIŞI</div>
      <nav className="nav">
        {STEPS.map((s) => {
          const locked = s.step !== 'upload' && !result;
          const cls = ['nav-item', step === s.step && 'active', locked && 'disabled'].filter(Boolean).join(' ');
          return (
            <button
              key={s.step}
              className={cls}
              disabled={locked}
              title={locked ? 'Önce 3D modeli oluşturun' : undefined}
              onClick={() => setStep(s.step)}
            >
              <span className="step-badge">{s.n}</span>
              <span>{s.label}</span>
              {locked && <Lock className="nav-lock" aria-hidden />}
            </button>
          );
        })}
      </nav>

      <div className="sidebar-bottom">
        {step === 'upload' ? (
          <div className="rules-card">
            <h4>
              <Camera aria-hidden /> Çekim Standartları
            </h4>
            <ul className="rules-list">
              <li><Check aria-hidden /> Eşit ve aydınlık ortam ışığı</li>
              <li><Check aria-hidden /> Nötr yüz ifadesi, alın açık</li>
              <li><Check aria-hidden /> Gözlüksüz ve net odak</li>
              <li><Check aria-hidden /> Yüz kadrajın büyük kısmını kaplar</li>
            </ul>
          </div>
        ) : step === 'compare' ? (
          <ChangesSummary />
        ) : (
          <ModelMetaCard />
        )}

        <div className="disclaimer-box">
          <strong>
            <TriangleAlert aria-hidden /> Bilgilendirme
          </strong>
          Bu çıktı estetik önizlemedir; gerçek cerrahi sonucu garanti etmez.
        </div>
      </div>
    </aside>
  );
}
