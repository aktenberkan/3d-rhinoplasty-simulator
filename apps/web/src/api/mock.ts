// Mock backend for developing the UI without services/api or the AI adapter.
// Results carry `mock: true`; the UI labels them and never presents them as real reconstruction.
import type { Client } from './client';
import type { JobState, JobStatus, ReconstructionResult } from '../types/contracts';

const TIMELINE: Array<[JobState, number]> = [
  ['validating', 0],
  ['queued', 500],
  ['reconstructing', 1100],
  ['texturing', 2100],
  ['ready', 2800],
];

const jobs = new Map<string, number>();

function stateAt(elapsed: number): { state: JobState; history: JobState[] } {
  const passed = TIMELINE.filter(([, at]) => elapsed >= at).map(([s]) => s);
  return { state: passed[passed.length - 1], history: passed };
}

export const mockClient: Client = {
  async health() {
    return { status: 'ok', model_status: 'not_ready', adapter_available: false, code: 'mock_mode' };
  },
  async uploadReconstruction(_files, consent) {
    if (!consent) throw new Error('consent required');
    const id = 'mock-' + Math.random().toString(16).slice(2, 10);
    jobs.set(id, performance.now());
    return { job_id: id, status: 'validating' };
  },
  async getJob(jobId): Promise<JobStatus> {
    const start = jobs.get(jobId);
    if (start === undefined) throw new Error('job_not_found');
    const elapsed = performance.now() - start;
    const { state, history } = stateAt(elapsed);
    const now = new Date().toISOString();
    return {
      job_id: jobId,
      status: state,
      stage: state,
      created_at: now,
      updated_at: now,
      elapsed_ms: Math.round(elapsed),
      error: null,
      history,
    };
  },
  async getJobResult(jobId): Promise<ReconstructionResult> {
    const job = await this.getJob(jobId);
    if (job.status !== 'ready') throw new Error('not_ready');
    return { job_id: jobId, status: 'ready', elapsed_ms: job.elapsed_ms, mock: true };
  },
};
