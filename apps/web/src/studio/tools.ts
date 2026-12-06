// Nose tool definitions for the studio UI (ported from pro-sicht-design/02-studyo.html).
// The six core keys and ranges mirror shared/contracts/changes.schema.json and geometry/deform.py.
// The six bonus tools are UI-only for now: they are NOT in the shared contract yet.

import type { CameraKey } from '../three/cameraPresets';

export const CORE_KEYS = [
  'dorsal_hump_mm',
  'tip_projection_mm',
  'tip_rotation_deg',
  'tip_width_mm',
  'alar_width_mm',
  'bridge_width_mm',
] as const;

export const BONUS_KEYS = [
  'radix_height_mm',
  'nose_length_mm',
  'columella_show_mm',
  'nostril_flare_mm',
  'deviation_fix_pct',
  'supratip_break_mm',
] as const;

export type CoreKey = (typeof CORE_KEYS)[number];
export type BonusKey = (typeof BONUS_KEYS)[number];
export type ToolKey = CoreKey | BonusKey;
export type ToolParams = Record<ToolKey, number>;

export interface ToolDef {
  key: ToolKey;
  label: string;
  /** Short name for the live caption, e.g. "Kemer −2,5 mm: …" */
  short: string;
  min: number;
  max: number;
  step: number;
  unit: ' mm' | '°' | '%';
  refCam: CameraKey;
  refLabel: string;
  /** Plain-language effect for negative / positive values. */
  down: string;
  up: string;
  /**
   * Visual range hint only, not a subject-specific anatomical or calibrated safety limit.
   * Actual acceptance/attenuation is determined by the geometry guard.
   */
  safeMin?: number;
  safeMax?: number;
  safeNote?: string;
  /** No soft limit (e.g. 100% deviation correction is a valid end state). */
  noGuard?: boolean;
}

export const TOOLS: ToolDef[] = [
  { key: 'dorsal_hump_mm', label: 'Burun sırtı kemeri', short: 'Kemer', min: -4, max: 2, step: 0.1, unit: ' mm', refCam: 'rightProfile', refLabel: 'Profil (±90°)', down: 'kemer alındı, burun sırtı düzleşti', up: 'sırt yükseltildi, kemer belirginleşti' },
  { key: 'tip_projection_mm', label: 'Burun ucu çıkıklığı', short: 'Uç çıkıklığı', min: -4, max: 4, step: 0.1, unit: ' mm', refCam: 'rightProfile', refLabel: 'Profil / Alt', down: 'burun ucu yüze yaklaştı', up: 'burun ucu öne çıktı' },
  { key: 'tip_rotation_deg', label: 'Burun ucu kalkıklığı', short: 'Uç kalkıklığı', min: -15, max: 15, step: 1, unit: '°', refCam: 'rightProfile', refLabel: 'Profil (±90°)', down: 'burun ucu aşağı döndü', up: 'burun ucu yukarı kalktı' },
  { key: 'tip_width_mm', label: 'Burun ucu genişliği', short: 'Uç genişliği', min: -3, max: 1, step: 0.1, unit: ' mm', refCam: 'front', refLabel: 'Ön / Alt', down: 'burun ucu inceldi', up: 'burun ucu genişledi', safeNote: 'Talep geometri korumasıyla azaltılabilir veya reddedilebilir; nominal değer gerçekleşmiş mm ölçüsü değildir.' },
  { key: 'alar_width_mm', label: 'Kanat tabanı genişliği', short: 'Kanat tabanı', min: -4, max: 2, step: 0.1, unit: ' mm', refCam: 'bottom', refLabel: 'Ön / Alt', down: 'burun kanatları daraldı', up: 'burun kanatları genişledi' },
  { key: 'bridge_width_mm', label: 'Burun sırtı genişliği', short: 'Sırt genişliği', min: -2, max: 2, step: 0.1, unit: ' mm', refCam: 'front', refLabel: 'Ön (0°)', down: 'burun sırtı inceldi', up: 'burun sırtı genişledi', safeNote: 'Talep geometri korumasıyla azaltılabilir veya reddedilebilir; nominal değer gerçekleşmiş mm ölçüsü değildir.' },

  { key: 'radix_height_mm', label: 'Burun kökü yüksekliği', short: 'Kök', min: -3, max: 3, step: 0.1, unit: ' mm', refCam: 'rightProfile', refLabel: 'Profil', down: 'burun kökü alçaldı', up: 'burun kökü yükseldi' },
  { key: 'nose_length_mm', label: 'Burun uzunluğu', short: 'Uzunluk', min: -5, max: 5, step: 0.1, unit: ' mm', refCam: 'rightProfile', refLabel: 'Profil', down: 'burun kısaldı', up: 'burun uzadı' },
  { key: 'columella_show_mm', label: 'Delikler arası köprü', short: 'Delikler arası köprü', min: -3, max: 3, step: 0.1, unit: ' mm', refCam: 'bottom', refLabel: 'Profil / Alt', down: 'köprü yukarı alındı, daha az görünür', up: 'köprü aşağı indi, daha görünür' },
  { key: 'nostril_flare_mm', label: 'Kanat açıklığı', short: 'Kanat açıklığı', min: -2, max: 2, step: 0.1, unit: ' mm', refCam: 'bottom', refLabel: 'Alt / Ön', down: 'burun delikleri daraldı', up: 'burun delikleri genişledi' },
  { key: 'deviation_fix_pct', label: 'Eğrilik düzeltme', short: 'Eğrilik', min: 0, max: 100, step: 1, unit: '%', refCam: 'front', refLabel: 'Ön (0°)', down: 'eğrilik düzeltmesi kaldırıldı', up: 'burun orta hatta yaklaştırıldı', noGuard: true },
  { key: 'supratip_break_mm', label: 'Uç üstü çukurluğu', short: 'Uç üstü çukurluğu', min: -2, max: 2, step: 0.1, unit: ' mm', refCam: 'right45', refLabel: 'Profil / Çapraz', down: 'uç üstü düzleşti', up: 'uç üstü kırılımı belirginleşti' },
];

export const TOOL_BY_KEY = Object.fromEntries(TOOLS.map((t) => [t.key, t])) as Record<ToolKey, ToolDef>;

export const DEFAULT_PARAMS = Object.fromEntries(TOOLS.map((t) => [t.key, 0])) as ToolParams;

const NEAR_LIMIT_RATIO = 0.85;

export function safeRange(t: ToolDef): { min: number; max: number } {
  return {
    min: t.safeMin ?? (t.min < 0 ? t.min * NEAR_LIMIT_RATIO : t.min),
    max: t.safeMax ?? (t.max > 0 ? t.max * NEAR_LIMIT_RATIO : t.max),
  };
}

export function isNearLimit(t: ToolDef, v: number): boolean {
  if (t.noGuard || v === 0) return false;
  const r = safeRange(t);
  return v < r.min - 1e-9 || v > r.max + 1e-9;
}

/**
 * A typed value ("1,5", "-2", "−0.4") clamped to the tool's range and snapped to its step.
 * Null when the text is not a number.
 */
export function parseToolValue(t: ToolDef, text: string): number | null {
  const x = Number(text.trim().replace(',', '.').replace('−', '-').replace(/\s*(mm|birim|°|%)$/i, ''));
  if (!text.trim() || !Number.isFinite(x)) return null;
  const clamped = Math.min(t.max, Math.max(t.min, x));
  const decimals = (String(t.step).split('.')[1] ?? '').length;
  return Number((Math.round((clamped - t.min) / t.step) * t.step + t.min).toFixed(decimals)) + 0;
}

/** Turkish number format with a real minus sign: +1,5 mm · −2 mm · 0 mm · 40% (or normalized preview units). */
export function formatValue(t: ToolDef, v: number, normalized = false): string {
  const unit = normalized && t.unit === ' mm' ? ' birim' : t.unit;
  if (v === 0) return '0' + unit;
  if (t.unit === '%') return Math.round(v) + '%';
  const sign = v > 0 ? '+' : '−';
  return sign + Math.abs(v).toFixed(1).replace(/\.0$/, '').replace('.', ',') + unit;
}
