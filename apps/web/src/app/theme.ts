// Light / dark theme. The choice is stored in localStorage and applied as <html data-theme="…">.
// Light is the default (the original PRO SICHT colours); index.html applies a saved choice
// before the first paint, so the page does not flash.
import { useEffect, useState } from 'react';

export type Theme = 'light' | 'dark';

const KEY = 'prosicht-theme';

function readTheme(): Theme {
  try {
    return localStorage.getItem(KEY) === 'dark' ? 'dark' : 'light';
  } catch {
    return 'light';
  }
}

export function useTheme(): [Theme, (t: Theme) => void] {
  const [theme, setTheme] = useState<Theme>(readTheme);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem(KEY, theme);
    } catch {
      // private mode: the choice just is not remembered
    }
  }, [theme]);
  return [theme, setTheme];
}
