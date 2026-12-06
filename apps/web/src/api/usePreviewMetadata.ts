import { useEffect, useState } from 'react';
import { fileUrl } from '../api/client';
import type { PreviewMetadata, ReconstructionResult } from '../types/contracts';

export function usePreviewMetadata(result: ReconstructionResult | null): PreviewMetadata | null {
  const [state, setState] = useState<{ result: ReconstructionResult | null; metadata: PreviewMetadata | null }>({
    result: null,
    metadata: null,
  });

  useEffect(() => {
    const path = result?.experimental ? result.artifacts?.metadata : undefined;
    if (!result || !path) return;
    let alive = true;
    fetch(fileUrl(path))
      .then((res) => (res.ok ? (res.json() as Promise<PreviewMetadata>) : null))
      .then((metadata) => {
        if (alive) setState({ result, metadata });
      })
      .catch(() => {
        if (alive) setState({ result, metadata: null });
      });
    return () => {
      alive = false;
    };
  }, [result]);

  return result?.experimental && state.result === result ? state.metadata : null;
}
