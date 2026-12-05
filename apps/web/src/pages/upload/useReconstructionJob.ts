import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiRequestError, client } from '../../api/client';
import type { ApiError, JobState, ReconstructionFiles, ReconstructionResult } from '../../types/contracts';

const POLL_MS = 800;

export type JobPhase =
  | { kind: 'idle' }
  | { kind: 'running'; status: JobState; history: JobState[] }
  | { kind: 'ready'; result: ReconstructionResult; history: JobState[] }
  | { kind: 'failed'; error: ApiError; history: JobState[] };

function toApiError(e: unknown): ApiError {
  if (e instanceof ApiRequestError) return e.error;
  return { code: 'unexpected', stage: 'request', message: e instanceof Error ? e.message : 'Beklenmeyen hata.' };
}

/** POST /reconstruct, poll /jobs/{id} until ready|failed, then fetch /result. */
export function useReconstructionJob(onReady: (r: ReconstructionResult) => void, onSettled: (ok: boolean) => void) {
  const [phase, setPhase] = useState<JobPhase>({ kind: 'idle' });
  const cancelled = useRef(false);

  useEffect(() => {
    cancelled.current = false;
    return () => {
      cancelled.current = true;
    };
  }, []);

  const start = useCallback(
    async (files: ReconstructionFiles, consent: boolean) => {
      setPhase({ kind: 'running', status: 'validating', history: ['validating'] });
      let history: JobState[] = ['validating'];
      try {
        const { job_id } = await client.uploadReconstruction(files, consent);
        for (;;) {
          await new Promise((r) => setTimeout(r, POLL_MS));
          if (cancelled.current) return;
          const job = await client.getJob(job_id);
          history = job.history;
          if (job.status === 'failed') {
            setPhase({ kind: 'failed', error: job.error ?? toApiError(null), history });
            onSettled(false);
            return;
          }
          if (job.status === 'ready') break;
          setPhase({ kind: 'running', status: job.status, history });
        }
        const result = await client.getJobResult(job_id);
        if (cancelled.current) return;
        setPhase({ kind: 'ready', result, history });
        onSettled(true);
        onReady(result);
      } catch (e) {
        if (cancelled.current) return;
        setPhase({ kind: 'failed', error: toApiError(e), history });
        onSettled(false);
      }
    },
    [onReady, onSettled],
  );

  const reset = useCallback(() => setPhase({ kind: 'idle' }), []);
  return { phase, start, reset };
}
