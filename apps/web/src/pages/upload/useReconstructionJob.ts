import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiRequestError, client } from '../../api/client';
import type { ApiError, JobState, ReconstructionFiles, ReconstructionResult } from '../../types/contracts';

const POLL_MS = 800;
/** Consecutive transient failures tolerated while polling before the job is reported as failed. */
const MAX_TRANSIENT = 4;

export type JobPhase =
  | { kind: 'idle' }
  | { kind: 'running'; status: JobState; history: JobState[] }
  | { kind: 'ready'; result: ReconstructionResult; history: JobState[] }
  | { kind: 'failed'; error: ApiError; history: JobState[] };

function toApiError(e: unknown): ApiError {
  if (e instanceof ApiRequestError) return e.error;
  return { code: 'unexpected', stage: 'request', message: e instanceof Error ? e.message : 'Beklenmeyen hata.' };
}

/** Network drop, 5xx or 409 (result not ready yet): worth another try. 4xx contract errors are not. */
function isTransient(e: unknown): boolean {
  return e instanceof ApiRequestError && (e.httpStatus === 0 || e.httpStatus === 409 || e.httpStatus >= 502);
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/**
 * Calls `fn` again after a pause when it fails transiently; one request at a time, never overlapping.
 * Gives up (rethrows) after MAX_TRANSIENT consecutive transient failures or on any other error.
 */
async function retrying<T>(fn: () => Promise<T>, cancelled: () => boolean): Promise<T | null> {
  for (let attempt = 0; ; attempt++) {
    try {
      return await fn();
    } catch (e) {
      if (!isTransient(e) || attempt >= MAX_TRANSIENT) throw e;
      await sleep(POLL_MS * (attempt + 2));
      if (cancelled()) return null;
    }
  }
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
        // The upload itself is never retried: a second POST would create a second job.
        const { job_id } = await client.uploadReconstruction(files, consent);
        const isCancelled = () => cancelled.current;
        for (;;) {
          await sleep(POLL_MS);
          if (cancelled.current) return;
          const job = await retrying(() => client.getJob(job_id), isCancelled);
          if (!job) return;
          history = job.history;
          if (job.status === 'failed') {
            setPhase({ kind: 'failed', error: job.error ?? toApiError(null), history });
            onSettled(false);
            return;
          }
          if (job.status === 'ready') break;
          setPhase({ kind: 'running', status: job.status, history });
        }
        const result = await retrying(() => client.getJobResult(job_id), isCancelled);
        if (!result || cancelled.current) return;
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
