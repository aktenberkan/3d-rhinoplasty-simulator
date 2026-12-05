// Loading / error states shown over a 3D viewport (studio and compare share them).
import { LoaderCircle, TriangleAlert } from 'lucide-react';
import { Component, type ReactNode } from 'react';

export class ViewerErrorBoundary extends Component<{ children: ReactNode; resetKey: string }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  componentDidUpdate(prev: { resetKey: string }) {
    if (prev.resetKey !== this.props.resetKey && this.state.error) this.setState({ error: null });
  }
  render() {
    if (this.state.error) {
      return (
        <div className="viewport-overlay error">
          <div>
            <TriangleAlert aria-hidden />
            3D model yüklenemedi.
            <br />
            <small>{this.state.error.message}</small>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

export function ViewerOverlay({ error }: { error?: string }) {
  return (
    <div className={'viewport-overlay' + (error ? ' error' : '')}>
      <div>
        {error ? <TriangleAlert aria-hidden /> : <LoaderCircle className="spin" aria-hidden />}
        {error ? '3D model açılamadı.' : '3D model yükleniyor…'}
        {error && (
          <>
            <br />
            <small>{error}</small>
          </>
        )}
      </div>
    </div>
  );
}
