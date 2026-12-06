import { createContext, useContext, useMemo, useState, type ReactNode } from 'react';
import type { ReconstructionResult } from '../types/contracts';
import { CORE_KEYS, DEFAULT_PARAMS, type ToolKey, type ToolParams } from '../studio/tools';

export type Step = 'upload' | 'studio' | 'compare';

interface Timer {
  startedAt: number | null;
  stoppedAt: number | null;
  /** True when the run ended without an editable model: no speed bonus is shown then. */
  failed: boolean;
}

const UNDO_LIMIT = 30;

export function hasMetricScale(result: ReconstructionResult | null): boolean {
  // Mock is a visibly synthetic, analytically dimensioned demo; never an API fallback.
  if (result?.mock === true) return true;
  const coefficient = result?.model?.scale.mm_to_world;
  return typeof coefficient === 'number' && Number.isFinite(coefficient) && coefficient > 0;
}

export function parametersAllowedByModel(params: ToolParams, result: ReconstructionResult | null): ToolParams {
  const out = { ...params };
  // Local experimental preview runs normalized landmark-gated visual adjustments without physical mm calibration.
  if (result?.experimental && result.artifacts?.landmarks) return out;
  if (!hasMetricScale(result)) for (const key of CORE_KEYS) if (key.endsWith('_mm')) out[key] = 0;
  return out;
}

export type TextureViewMode = 'observed' | 'completed';

interface SimulationState {
  step: Step;
  setStep(step: Step): void;
  result: ReconstructionResult | null;
  setResult(result: ReconstructionResult | null): void;
  textureView: TextureViewMode;
  setTextureView(mode: TextureViewMode): void;
  /** Upload → editable model stopwatch shown in the top bar. */
  timer: Timer;
  startTimer(): void;
  /** ok = false when the job failed (the time is kept, but it earns no bonus). */
  stopTimer(ok: boolean): void;

  /** Nose tool values. Always absolute values relative to the baseline, never cumulative. */
  params: ToolParams;
  setParam(key: ToolKey, value: number): void;
  /** Save an undo snapshot once per gesture (slider pointer-down / key-down), not per pixel. */
  commitSnapshot(): void;
  undo(): void;
  reset(): void;
  canUndo: boolean;
  lastChanged: ToolKey | null;
}

const Ctx = createContext<SimulationState | null>(null);

export function SimulationProvider({ children }: { children: ReactNode }) {
  const [step, setStep] = useState<Step>('upload');
  const [result, setResultState] = useState<ReconstructionResult | null>(null);
  const [textureView, setTextureView] = useState<TextureViewMode>('observed');
  const [timer, setTimer] = useState<Timer>({ startedAt: null, stoppedAt: null, failed: false });
  const [params, setParams] = useState<ToolParams>(DEFAULT_PARAMS);
  const [history, setHistory] = useState<ToolParams[]>([]);
  const [lastChanged, setLastChanged] = useState<ToolKey | null>(null);

  const value = useMemo<SimulationState>(
    () => ({
      step,
      setStep,
      result,
      // A new model starts from its own baseline: clear edits from the previous one.
      setResult: (r) => {
        setResultState(r);
        setTextureView('observed');
        setParams(DEFAULT_PARAMS);
        setHistory([]);
        setLastChanged(null);
      },
      textureView,
      setTextureView,
      timer,
      startTimer: () => setTimer({ startedAt: performance.now(), stoppedAt: null, failed: false }),
      stopTimer: (ok) => setTimer((t) => ({ ...t, stoppedAt: performance.now(), failed: !ok })),

      params,
      setParam: (key, v) => {
        setParams((p) => parametersAllowedByModel({ ...p, [key]: v }, result));
        setLastChanged(key);
      },
      commitSnapshot: () => setHistory((h) => [...h.slice(-(UNDO_LIMIT - 1)), params]),
      undo: () => {
        if (!history.length) return;
        setParams(parametersAllowedByModel(history[history.length - 1], result));
        setHistory((h) => h.slice(0, -1));
        setLastChanged(null);
      },
      reset: () => {
        setHistory((h) => [...h.slice(-(UNDO_LIMIT - 1)), params]);
        setParams(DEFAULT_PARAMS);
        setLastChanged(null);
      },
      canUndo: history.length > 0,
      lastChanged,
    }),
    [step, result, textureView, timer, params, history, lastChanged],
  );

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useSimulation(): SimulationState {
  const ctx = useContext(Ctx);
  if (!ctx) throw new Error('useSimulation must be used inside SimulationProvider');
  return ctx;
}
