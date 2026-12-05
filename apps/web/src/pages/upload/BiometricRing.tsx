import { forwardRef, useEffect, useImperativeHandle, useRef } from 'react';
import type { SlotKey, Slots } from './uploadModel';

type RingKey = 'front' | 'right_45' | 'left_45';

const TOTAL_TICKS = 36;
const CX = 124;
const CY = 124;
const R_INNER = 96;
const R_OUTER = 110;

const TICKS = Array.from({ length: TOTAL_TICKS }, (_, i) => {
  const rad = (i * (360 / TOTAL_TICKS) - 90) * (Math.PI / 180);
  return {
    x1: +(CX + R_INNER * Math.cos(rad)).toFixed(2),
    y1: +(CY + R_INNER * Math.sin(rad)).toFixed(2),
    x2: +(CX + R_OUTER * Math.cos(rad)).toFixed(2),
    y2: +(CY + R_OUTER * Math.sin(rad)).toFixed(2),
  };
});

// Top arc = front, right arc = right 45°, left arc = left 45° (12 ticks each).
const SEGMENTS: Record<RingKey, number[]> = {
  front: [30, 31, 32, 33, 34, 35, 0, 1, 2, 3, 4, 5],
  right_45: [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
  left_45: [18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29],
};

const TAGS: Array<{ key: RingKey; pos: string; label: string }> = [
  { key: 'front', pos: 'top', label: 'ÖN 0°' },
  { key: 'right_45', pos: 'right', label: 'SAĞ +45°' },
  { key: 'left_45', pos: 'left', label: 'SOL -45°' },
];

const ZONES: Record<RingKey, string> = {
  left_45:
    'M124 68 C94 68, 82 92, 84 124 C86 154, 102 174, 124 180 M96 108 Q105 103 113 108 M100 115 Q105 118 111 115',
  right_45:
    'M124 68 C154 68, 166 92, 164 124 C162 154, 146 174, 124 180 M152 108 Q143 103 135 108 M148 115 Q143 118 137 115',
  front: 'M124 98 L124 134 M115 136 Q124 143 133 136 M112 155 Q124 161 136 155 M116 156 Q124 152 132 156',
};

export interface BiometricRingHandle {
  scan(): void;
  pulse(): void;
  shake(): void;
}

interface Props {
  slots: Slots;
  /** Slot that just changed: its ticks fill in sequence. */
  lastUpdated: SlotKey | null;
}

export const BiometricRing = forwardRef<BiometricRingHandle, Props>(function BiometricRing({ slots, lastUpdated }, ref) {
  const stage = useRef<HTMLDivElement>(null);

  // Restart a one-shot CSS animation by toggling its class.
  const replay = (cls: string) => {
    const el = stage.current;
    if (!el) return;
    el.classList.remove(cls);
    void el.offsetWidth;
    el.classList.add(cls);
  };
  useImperativeHandle(ref, () => ({
    scan: () => replay('scanning'),
    pulse: () => replay('pulse'),
    shake: () => replay('shake'),
  }));

  const okCount = (Object.keys(SEGMENTS) as RingKey[]).filter((k) => slots[k]?.status === 'ok').length;
  const allComplete = okCount === 3;

  const tickClass = new Array<string>(TOTAL_TICKS).fill('ring-tick');
  const tickDelay = new Array<number>(TOTAL_TICKS).fill(0);
  (Object.keys(SEGMENTS) as RingKey[]).forEach((key) => {
    const status = slots[key]?.status;
    SEGMENTS[key].forEach((idx, order) => {
      if (status === 'ok') {
        tickClass[idx] += allComplete ? ' completed-all' : ' filled';
        if (lastUpdated === key) tickDelay[idx] = order * 28;
      } else if (status === 'err') {
        tickClass[idx] += ' error';
      }
    });
  });

  const zoneState = (key: RingKey) => {
    const status = slots[key]?.status;
    if (status === 'ok') return allComplete ? 'done' : 'active';
    if (status === 'err') return 'err';
    return '';
  };
  const tagState = (key: RingKey) => {
    const status = slots[key]?.status;
    if (status === 'ok') return allComplete ? 'all-ok' : 'ok';
    if (status === 'err') return 'err';
    return '';
  };

  // Scan sweep on every new valid angle; pulse when the ring completes.
  const prevOk = useRef(okCount);
  useEffect(() => {
    if (okCount > prevOk.current) {
      replay('scanning');
      if (okCount === 3) setTimeout(() => replay('pulse'), 400);
    }
    prevOk.current = okCount;
  }, [okCount]);

  return (
    <div className="biometric-stage" ref={stage}>
      {TAGS.map((t) => (
        <span key={t.key} className={`ring-tag ${t.pos} ${tagState(t.key)}`}>
          {t.label}
        </span>
      ))}

      <svg className="biometric-svg" viewBox="0 0 248 248" aria-hidden="true">
        <defs>
          <linearGradient id="laserGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#168F91" stopOpacity="0" />
            <stop offset="50%" stopColor="#168F91" stopOpacity="0.45" />
            <stop offset="100%" stopColor="#168F91" stopOpacity="0" />
          </linearGradient>
          <clipPath id="faceClip">
            <circle cx="124" cy="124" r="82" />
          </clipPath>
        </defs>

        <circle className="pulse-circle" cx="124" cy="124" r="96" />
        <circle cx="124" cy="124" r="82" fill="#FFFFFF" stroke="#E4EEF2" strokeWidth="1.5" />

        <g>
          {TICKS.map((t, i) => (
            <line
              key={i}
              {...t}
              className={tickClass[i]}
              style={tickDelay[i] ? { transitionDelay: `${tickDelay[i]}ms` } : undefined}
            />
          ))}
        </g>

        <g className="face-wire" clipPath="url(#faceClip)">
          <circle cx="124" cy="124" r="58" fill="none" stroke="#F0F6F8" strokeWidth="1" strokeDasharray="3 3" />
          <line x1="124" y1="42" x2="124" y2="206" stroke="#EAF2F5" strokeWidth="1.2" />
          <line x1="42" y1="118" x2="206" y2="118" stroke="#EAF2F5" strokeWidth="1.2" />
          {/* The face drawing is scaled up around the centre; strokes keep their width. */}
          <g transform="translate(124 124) scale(1.22) translate(-124 -124)">
            {(Object.keys(ZONES) as RingKey[]).map((k) => (
              <path key={k} className={`face-zone ${zoneState(k)}`} d={ZONES[k]} vectorEffect="non-scaling-stroke" />
            ))}
          </g>
          <g className="scan-beam">
            <rect x="42" y="110" width="164" height="24" fill="url(#laserGrad)" />
            <line x1="44" y1="122" x2="204" y2="122" stroke="#168F91" strokeWidth="2" />
          </g>
        </g>
      </svg>
    </div>
  );
});
