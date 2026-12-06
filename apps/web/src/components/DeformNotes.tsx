// Shared Turkish wording for deformation outcomes: the width-safety attenuation report and the
// Python-compatible error codes. Used by the studio panel, the compare summary and the export modal
// so every screen says the same thing.
import { ShieldAlert, TriangleAlert } from 'lucide-react';
import type { DeformReport } from '../three/deform';

const ERROR_TEXT: Record<string, string> = {
  scale_unavailable: 'Ölçek kalibre edilmedi (mm_to_world yok); mm değerleri modele uygulanamaz.',
  symmetry_unavailable: 'Sağ/sol eş vertex çiftleri (width_pairs) yok; genişlik değişiklikleri uygulanamaz.',
  unsafe_deformation:
    'Bu değer bileşimi mesh üçgenlerini bozacağı için uygulanmadı. Rotasyon, projeksiyon veya kemer değerini azaltın.',
  invalid: 'Deformasyon girdisi geçersiz.',
};

/** "code: message" (from useEditedModel) → { code, text } with a Turkish explanation. */
export function describeDeformError(error: string): { code: string; text: string } {
  const code = error.split(':')[0].trim();
  return { code, text: ERROR_TEXT[code] ?? 'Deformasyon uygulanamadı.' };
}

const pct = (x: number) => '%' + String(Math.floor(x * 1000) / 10).replace('.', ',');

/** Ratios shown to the user; null when nothing was reduced. */
export function attenuationSummary(report: (DeformReport & { whole_edit_fraction?: number }) | null): string | null {
  if (!report?.attenuated) return null;
  const parts: string[] = [];
  if (report.whole_edit_fraction !== undefined) parts.push(`tüm değişiklik: ${pct(report.whole_edit_fraction)} uygulandı`);
  if (report.pair_min_fraction < 1 - 1e-10) parts.push(`merkez hattı payı: en az ${pct(report.pair_min_fraction)}`);
  if (report.triangle_fraction < 1) parts.push(`üçgen güvenliği: ${pct(report.triangle_fraction)}`);
  return parts.join(' • ');
}

/** Amber note under the controls when the width request was reduced for mesh safety. */
export function AttenuationNote({ report, className = 'bridge-note' }: { report: (DeformReport & { whole_edit_fraction?: number }) | null; className?: string }) {
  const summary = attenuationSummary(report);
  if (!summary) return null;
  return (
    <div className={className} role="status" data-testid="attenuation-report">
      <ShieldAlert aria-hidden />
      <span>
        <strong>Mesh güvenliği için istenen değişiklik azaltıldı.</strong> {report?.whole_edit_fraction !== undefined ? 'Değer bileşimi mesh sınırını aştığı için tüm değişiklik orantılı olarak küçültüldü' : 'Genişlik değişikliği istenenin altında uygulandı'} ({summary}).
        Gösterilen değerler nominal taleptir; bu katsayılar gerçekleşmiş mm ölçüsü değildir.
      </span>
    </div>
  );
}

/** Red note when the deformation was rejected; the "after" mesh then equals the original. */
export function DeformErrorNote({ error, className = 'bridge-note error' }: { error: string | null; className?: string }) {
  if (!error) return null;
  const { code, text } = describeDeformError(error);
  return (
    <div className={className} role="alert">
      <TriangleAlert aria-hidden />
      <span>
        {text} Sonrası, orijinal ile aynı gösteriliyor. <code className="deform-code">{code}</code>
      </span>
    </div>
  );
}
