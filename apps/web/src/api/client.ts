import type {
  ApiError,
  Health,
  JobStatus,
  ReconstructionFiles,
  ReconstructionResult,
} from '../types/contracts';
import { mockClient } from './mock';

export const API_MODE: 'mock' | 'api' = import.meta.env.VITE_API_MODE === 'api' ? 'api' : 'mock';
export const API_BASE: string = (import.meta.env.VITE_API_BASE ?? 'http://localhost:8000').replace(/\/$/, '');

export class ApiRequestError extends Error {
  constructor(
    public readonly error: ApiError,
    public readonly httpStatus: number,
  ) {
    super(error.message);
  }
}

export interface Client {
  health(): Promise<Health>;
  /** ``hairMesh``: also build the separate hair model (hair_glb); off = bald head, skin-coloured scalp. */
  uploadReconstruction(files: ReconstructionFiles, consent: boolean, hairMesh?: boolean): Promise<{ job_id: string; status: string }>;
  getJob(jobId: string): Promise<JobStatus>;
  getJobResult(jobId: string): Promise<ReconstructionResult>;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(API_BASE + path, init);
  } catch {
    throw new ApiRequestError(
      { code: 'network_error', stage: 'request', message: 'Sunucuya ulaşılamadı. API çalışıyor mu?' },
      0,
    );
  }
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const error: ApiError = body?.error ?? {
      code: 'http_' + res.status,
      stage: 'request',
      message: 'Beklenmeyen sunucu yanıtı (' + res.status + ').',
    };
    throw new ApiRequestError(error, res.status);
  }
  return body as T;
}

const httpClient: Client = {
  health: () => request<Health>('/health'),
  uploadReconstruction(files, consent, hairMesh = false) {
    const form = new FormData();
    for (const [field, file] of Object.entries(files)) {
      if (file) form.append(field, file);
    }
    form.append('consent', String(consent));
    if (hairMesh) form.append('hair_mesh', 'true');
    return request('/api/v1/reconstruct', { method: 'POST', body: form });
  },
  getJob: (jobId) => request<JobStatus>('/api/v1/jobs/' + encodeURIComponent(jobId)),
  getJobResult: (jobId) => request<ReconstructionResult>('/api/v1/jobs/' + encodeURIComponent(jobId) + '/result'),
};

export const client: Client = API_MODE === 'api' ? httpClient : mockClient;

/** Resolve an API-relative artifact URL such as /files/<job>/<file>. */
export function fileUrl(path: string): string {
  return /^https?:/.test(path) ? path : API_BASE + path;
}
