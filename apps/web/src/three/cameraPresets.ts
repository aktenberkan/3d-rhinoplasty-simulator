// Six standard views in RH_Y_UP_Z_FORWARD (Y up, +Z = face front, +X = subject's LEFT,
// confirmed in ai/HANDOFF.md §3). Positions are for a model normalised to radius 1 around the origin;
// the same preset is used for "before" and "after" so both stay pixel-aligned.

export type CameraKey = 'front' | 'right45' | 'rightProfile' | 'left45' | 'leftProfile' | 'bottom';

export interface CameraPreset {
  key: CameraKey;
  /** Button text */
  short: string;
  /** HUD label */
  label: string;
  position: [number, number, number];
}

const D = 3.0;
const D45 = D / Math.SQRT2;

export const CAMERA_PRESETS: CameraPreset[] = [
  { key: 'front', short: 'Ön (0°)', label: 'Ön Görünüm (0°)', position: [0, 0, D] },
  // Subject's right side faces −X.
  { key: 'right45', short: 'Sağ +45°', label: 'Sağ Çapraz (+45°)', position: [-D45, 0, D45] },
  { key: 'rightProfile', short: 'Sağ Profil +90°', label: 'Sağ Profil (+90°)', position: [-D, 0, 0] },
  { key: 'left45', short: 'Sol -45°', label: 'Sol Çapraz (-45°)', position: [D45, 0, D45] },
  { key: 'leftProfile', short: 'Sol Profil -90°', label: 'Sol Profil (-90°)', position: [D, 0, 0] },
  // Basal view from ~55° below the horizon: nostrils and columella face the camera, and the
  // chin hides most of the neck cut (straight from below the neck cap would fill the frame).
  { key: 'bottom', short: 'Alt', label: 'Alt Görünüm (Bazal)', position: [0, -2.45, 1.72] },
];

export const PRESET_BY_KEY = Object.fromEntries(CAMERA_PRESETS.map((p) => [p.key, p])) as Record<
  CameraKey,
  CameraPreset
>;
