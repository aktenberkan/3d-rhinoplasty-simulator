// Upload slots, client-side validation and filename → slot matching.
// Limits mirror services/api/uploads.py so users see problems before the round trip.

export type SlotKey = 'front' | 'right_45' | 'left_45' | 'right_profile' | 'left_profile' | 'video';
export const REQUIRED: SlotKey[] = ['front', 'right_45', 'left_45'];
export const PROFILES: SlotKey[] = ['right_profile', 'left_profile'];

export interface SlotItem {
  file: File;
  name: string;
  previewUrl: string | null;
  status: 'ok' | 'err';
  error?: string;
}

export type Slots = Partial<Record<SlotKey, SlotItem>>;

export const MAX_FILE_BYTES = 10 * 1024 * 1024;
const MIN_DIMENSION = 128;
const MAX_DIMENSION = 8192;
const IMAGE_TYPES = ['image/jpeg', 'image/png'];

/** Returns an error message, or null when the file is acceptable. */
export async function validateFile(file: File, slot: SlotKey): Promise<string | null> {
  if (file.size === 0) return 'Boş dosya yüklenemez.';
  if (file.size > MAX_FILE_BYTES) return 'Dosya 10 MB sınırını aşıyor.';
  if (slot === 'video') {
    return file.type === 'video/mp4' ? null : 'Video MP4 biçiminde olmalıdır.';
  }
  if (!IMAGE_TYPES.includes(file.type)) return 'Fotoğraflar JPEG veya PNG olmalıdır.';
  try {
    const bitmap = await createImageBitmap(file);
    const { width, height } = bitmap;
    bitmap.close();
    if (Math.min(width, height) < MIN_DIMENSION || Math.max(width, height) > MAX_DIMENSION) {
      return `Fotoğraf boyutu ${width}×${height}; 128–8192 piksel olmalıdır.`;
    }
  } catch {
    return 'Fotoğraf okunamadı; JPEG veya PNG yükleyin.';
  }
  return null;
}

function tokens(name: string): Set<string> {
  const base = name.toLocaleLowerCase('tr').replace(/\.[^.]+$/, '');
  return new Set(base.split(/[^a-z0-9çğıöşü]+/).filter(Boolean));
}

const has = (t: Set<string>, words: string[]) => words.some((w) => t.has(w));
const SIDE_RIGHT = ['sag', 'sağ', 'right', 'r', 'r45', 'sag45', 'right45'];
const SIDE_LEFT = ['sol', 'left', 'l', 'l45', 'sol45', 'left45'];
const FRONT = ['on', 'ön', 'onden', 'önden', 'front', 'frontal', '0'];
const PROFILE = ['profil', 'profile', '90', 'yan'];

/** True when the file name says which angle it is (on / sag / sol / profil …). */
export function hasAngleHint(name: string): boolean {
  const t = tokens(name);
  return has(t, PROFILE) || has(t, SIDE_RIGHT) || has(t, SIDE_LEFT) || has(t, FRONT);
}

/**
 * Choose a slot for a dropped file, using filename hints first. A slot holding a rejected file
 * counts as free, so dropping a corrected photo replaces it; without a hint, empty slots are
 * filled before rejected ones. Null = nothing free.
 */
export function pickSlot(file: File, slots: Slots): SlotKey | null {
  const empty = (k: SlotKey) => !slots[k];
  const free = (k: SlotKey) => !slots[k] || slots[k]!.status === 'err';
  if (file.type.startsWith('video/')) return 'video';

  const t = tokens(file.name);
  if (has(t, PROFILE)) {
    if (has(t, SIDE_RIGHT) && free('right_profile')) return 'right_profile';
    if (has(t, SIDE_LEFT) && free('left_profile')) return 'left_profile';
    const p = PROFILES.find(empty) ?? PROFILES.find(free);
    if (p) return p;
  }
  if (has(t, SIDE_RIGHT) && free('right_45')) return 'right_45';
  if (has(t, SIDE_LEFT) && free('left_45')) return 'left_45';
  if (has(t, FRONT) && free('front')) return 'front';
  return REQUIRED.find(empty) ?? PROFILES.find(empty) ?? REQUIRED.find(free) ?? PROFILES.find(free) ?? null;
}

export const SLOT_LABEL: Record<SlotKey, string> = {
  front: 'Ön Görünüm (0°)',
  right_45: 'Sağ Çapraz (+45°)',
  left_45: 'Sol Çapraz (-45°)',
  right_profile: 'Sağ Profil (+90°)',
  left_profile: 'Sol Profil (-90°)',
  video: 'Kısa Video (5–10 sn)',
};

/** Mock-mode helper: a labelled placeholder portrait as a real PNG File. */
export async function demoPortrait(label: string, fileName: string): Promise<File> {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#E6F6F5';
  ctx.fillRect(0, 0, size, size);
  ctx.fillStyle = '#BCE6E3';
  ctx.beginPath();
  ctx.arc(size / 2, 205, 102, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.moveTo(102, 470);
  ctx.bezierCurveTo(102, 362, 410, 362, 410, 470);
  ctx.fill();
  ctx.fillStyle = '#0F7274';
  ctx.font = 'bold 44px sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(label, size / 2, 452);
  const blob = await new Promise<Blob>((resolve) => canvas.toBlob((b) => resolve(b!), 'image/png'));
  return new File([blob], fileName, { type: 'image/png' });
}
