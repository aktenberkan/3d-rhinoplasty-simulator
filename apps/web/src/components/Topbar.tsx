import { ChevronRight, Moon, Sun } from 'lucide-react';
import { useEffect, useState, type ReactNode } from 'react';
import { API_MODE, client } from '../api/client';
import { useTheme } from '../app/theme';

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
            h.adapter_available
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

function ThemeToggle() {
  const [theme, setTheme] = useTheme();
  const dark = theme === 'dark';
  const label = dark ? 'Açık temaya geç' : 'Koyu temaya geç';
  return (
    <button className="ghost-btn theme-toggle" onClick={() => setTheme(dark ? 'light' : 'dark')} title={label} aria-label={label}>
      {dark ? <Sun aria-hidden /> : <Moon aria-hidden />}
    </button>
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
        {actions ?? <BackendPill />}
        <ThemeToggle />
      </div>
    </header>
  );
}
