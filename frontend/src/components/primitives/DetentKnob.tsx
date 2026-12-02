import React, { useRef } from 'react';
import { TOKENS } from '../../styles/tokens';
import { soundEngine } from '../../audio/soundEngine';

interface DetentKnobProps {
  id: string;
  label: string;
  unit: string;
  value: number;
  observedValue: number;
  min: number;
  max: number;
  isClamped: boolean;
  soundEnabled?: boolean;
  onChange: (nextVal: number) => void;
}

const DETENT_COUNT = 21;
const MIN_DEG = -135;
const MAX_DEG = 135;

export const DetentKnob: React.FC<DetentKnobProps> = ({
  id,
  label,
  unit,
  value,
  observedValue,
  min,
  max,
  isClamped,
  soundEnabled = false,
  onChange,
}) => {
  const draggingRef = useRef<{ startY: number; startVal: number } | null>(null);
  const span = Math.max(1e-4, max - min);
  const step = Number((span / 40).toFixed(3)) || 0.1;
  const ratio = Math.max(0, Math.min(1, (value - min) / span));
  const angle = MIN_DEG + ratio * (MAX_DEG - MIN_DEG);

  const commitValue = (raw: number) => {
    const snapped = Math.max(min, Math.min(max, Number(raw.toFixed(2))));
    if (Math.abs(snapped - value) > 1e-5) {
      soundEngine.playClick(soundEnabled);
      onChange(snapped);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
      e.preventDefault();
      commitValue(value + step);
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
      e.preventDefault();
      commitValue(value - step);
    } else if (e.key === 'Home') {
      e.preventDefault();
      commitValue(min);
    } else if (e.key === 'End') {
      e.preventDefault();
      commitValue(max);
    }
  };

  const handlePointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    draggingRef.current = { startY: e.clientY, startVal: value };
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!draggingRef.current) return;
    const dy = draggingRef.current.startY - e.clientY;
    const delta = (dy / 110) * span;
    commitValue(draggingRef.current.startVal + delta);
  };

  const handlePointerUp = () => {
    draggingRef.current = null;
  };

  return (
    <div
      data-testid={`detent-knob-${id}`}
      className={`bg-card border-2 border-ink p-3 shadow-hardSm select-none ${
        isClamped ? 'ring-2 ring-orange' : ''
      }`}
    >
      <div className="flex items-center justify-between gap-1 mb-1.5">
        <span className="font-heading font-bold text-xs uppercase truncate" title={label}>
          {label}
        </span>
        <span
          className={`px-1.5 py-0.5 text-[9px] font-mono font-bold border-2 border-ink ${
            isClamped ? 'bg-orange text-ink' : 'bg-paper text-ink'
          }`}
        >
          {isClamped ? 'DO() SET' : 'LIVE'}
        </span>
      </div>

      <div
        role="slider"
        tabIndex={0}
        aria-label={`${label} actuator knob`}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuenow={Number(value.toFixed(2))}
        onKeyDown={handleKeyDown}
        className="flex flex-col items-center cursor-ns-resize rounded p-1"
      >
        <svg
          viewBox="0 0 120 104"
          className="w-28 h-24 touch-none"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
        >
          {/* Detent ticks */}
          {Array.from({ length: DETENT_COUNT }).map((_, idx) => {
            const deg = MIN_DEG + (idx / (DETENT_COUNT - 1)) * (MAX_DEG - MIN_DEG);
            const rad = ((deg - 90) * Math.PI) / 180;
            const x1 = 60 + 42 * Math.cos(rad);
            const y1 = 56 + 42 * Math.sin(rad);
            const x2 = 60 + 49 * Math.cos(rad);
            const y2 = 56 + 49 * Math.sin(rad);
            const activeTick = idx / (DETENT_COUNT - 1) <= ratio + 0.001;
            return (
              <line
                key={idx}
                x1={x1}
                y1={y1}
                x2={x2}
                y2={y2}
                stroke={activeTick ? TOKENS.colors.orange : TOKENS.colors.ink}
                strokeWidth={idx % 5 === 0 ? '2.4' : '1.4'}
              />
            );
          })}

          {/* Outer hard shadow disk */}
          <circle cx="63" cy="59" r="33" fill={TOKENS.colors.ink} />
          {/* Rotary body */}
          <circle
            cx="60"
            cy="56"
            r="33"
            fill={TOKENS.colors.paper}
            stroke={TOKENS.colors.ink}
            strokeWidth="2.5"
          />
          <circle
            cx="60"
            cy="56"
            r="25"
            fill={TOKENS.colors.card}
            stroke={TOKENS.colors.ink}
            strokeWidth="1.8"
          />

          {/* Pointer indicator */}
          <g transform={`rotate(${angle} 60 56)`}>
            <line
              x1="60"
              y1="56"
              x2="60"
              y2="26"
              stroke={isClamped ? TOKENS.colors.orange : TOKENS.colors.ink}
              strokeWidth="4"
              strokeLinecap="square"
            />
            <circle cx="60" cy="31" r="2.5" fill={TOKENS.colors.card} />
          </g>
        </svg>
      </div>

      {/* Stepper buttons + value readout for crisp mouse & touch precision */}
      <div className="flex items-center justify-between gap-1 mt-1 pt-1.5 border-t-2 border-ink font-mono text-xs">
        <button
          type="button"
          data-testid={`knob-dec-${id}`}
          aria-label={`Decrease ${label}`}
          onClick={() => commitValue(value - step * 2)}
          className="w-7 h-7 bg-paper hover:bg-mustard border-2 border-ink font-bold text-sm leading-none"
        >
          -
        </button>
        <div className="text-center">
          <div className="font-bold text-xs" data-testid={`knob-val-${id}`}>
            {value.toFixed(1)} {unit}
          </div>
          <div className="text-[9px] opacity-75">OBS {observedValue.toFixed(1)}</div>
        </div>
        <button
          type="button"
          data-testid={`knob-inc-${id}`}
          aria-label={`Increase ${label}`}
          onClick={() => commitValue(value + step * 2)}
          className="w-7 h-7 bg-paper hover:bg-mustard border-2 border-ink font-bold text-sm leading-none"
        >
          +
        </button>
      </div>
    </div>
  );
};
