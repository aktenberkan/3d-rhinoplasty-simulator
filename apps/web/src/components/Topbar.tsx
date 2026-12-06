import { ChevronRight, Clock } from 'lucide-react';
import { useEffect, useState, type ReactNode } from 'react';
import { API_MODE, FLAME_PREVIEW_MODE, client } from '../api/client';
import { useSimulation } from '../state/simulationStore';

function formatElapsed(ms: number): string {
  const s = ms / 1000;
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${(s % 60).toFixed(1).padStart(4, '0')}`;
}

// Deck scoring: upload → editable model under 1 min +20, 3 min +10, 5 min +5.
const SPEED_TIERS = [
  { limit: 60, bonus: 20 },
  { limit: 180, bonus: 10 },
  { limit: 300, bonus: 5 },
];

function SpeedGauge() {
  const { timer, result } = useSimulation();
  const running = timer.startedAt !== null && timer.stoppedAt === null;
  const [now, setNow] = useState(performance.now());

  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => setNow(performance.now()), 100);
    return () => clearInterval(id);
  }, [running]);

  const idle = timer.startedAt === null;
  const isExperimental = Boolean(result?.experimental || FLAME_PREVIEW_MODE);
  const elapsed = idle ? 0 : Math.max(0, (timer.stoppedAt ?? now) - timer.startedAt!);
  const sec = elapsed / 1000;
  // A failed or experimental unverified run never claims a hackathon speed bonus.
  const tier = timer.failed || isExperimental ? undefined : SPEED_TIERS.find((t) => sec < t.limit);
  const tierAttr = idle || isExperimental ? 'idle' : String(tier?.bonus ?? 0);

  return (
    <div
      className={'speed-gauge' + (running ? ' running' : '')}
      data-tier={tierAttr}
      title="Yüklemeden düzenlenebilir modele süre. Hız bonusu: 1 dk altı +20 · 3 dk altı +10 · 5 dk altı +5"
    >
      <Clock aria-hidden />
      <span className="sg-label">K1</span>
      <span>{formatElapsed(elapsed)}</span>
      <span className="sg-track">
        {SPEED_TIERS.map((t) => (
          <span
            key={t.limit}
            className={'sg-seg' + (!idle && sec >= t.limit ? ' passed' : '') + (!idle && !timer.failed && tier?.limit === t.limit ? ' current' : '')}
          >
            {t.limit / 60} dk
          </span>
        ))}
      </span>
      <span className="sg-bonus">
        {idle
          ? isExperimental
            ? 'Deneysel önizleme'
            : 'Hedef < 1 dk'
          : timer.failed
            ? 'Model oluşmadı • bonus yok'
            : isExperimental
              ? 'Deneysel yerel süre • bonus yok'
              : tier
                ? `+${tier.bonus} Hız Bonusu`
                : 'Bonus süresi aşıldı'}
      </span>
    </div>
  );
}

type BackendState = { tone: '' | 'warn' | 'off'; text: string };

/** Real backend status instead of the static "GPU Hazır" text in the design. */
function BackendPill() {
  const [state, setState] = useState<BackendState>({ tone: 'warn', text: 'Bağlantı kontrol ediliyor…' });

  useEffect(() => {
    if (API_MODE === 'mock') {
      setState({ tone: 'warn', text: 'Mock Mod • Backend kullanılmıyor' });
      return;
    }
    let alive = true;
    const check = () =>
      client
        .health()
        .then((h) => {
          if (!alive) return;
          setState(
            h.experimental_preview
              ? { tone: 'warn', text: 'FLAME Deneysel Önizleme • Onaysız Eşleme (Yerel)' }
              : h.adapter_available
                ? { tone: '', text: 'API + AI adaptörü hazır' }
                : { tone: 'warn', text: 'API bağlı • AI adaptörü hazır değil' },
          );
        })
        .catch(() => alive && setState({ tone: 'off', text: "API'ye ulaşılamıyor" }));
    check();
    const id = setInterval(check, 10000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, []);

  return (
    <div className={'status-pill' + (state.tone ? ' ' + state.tone : '')}>
      <span className="dot" />
      <span>{state.text}</span>
    </div>
  );
}

export function Topbar({ title, actions }: { title: string; actions?: ReactNode }) {
  return (
    <header className="topbar">
      <div className="breadcrumb">
        <span>PRO SICHT</span>
        <ChevronRight style={{ width: 10, height: 10 }} aria-hidden />
        <strong>{title}</strong>
      </div>
      <div className="top-actions">
        <SpeedGauge />
        {actions ?? <BackendPill />}
      </div>
    </header>
  );
}
