import React from 'react';
import { deterministicTilt, TOKENS } from '../../styles/tokens';
import type { CausalNode } from '../../types/causaltwin';

interface SignalGaugeCardProps {
  node: CausalNode;
  liveValue: number;
  historyValues: number[];
  isSabotaged?: boolean;
}

const ROLE_TAG: Record<CausalNode['discovered_role'], { label: string; bg: string }> = {
  root_actuator: { label: 'ACTUATOR', bg: 'bg-orange text-ink' },
  exogenous_confounder: { label: 'CONFOUNDER', bg: 'bg-mustard text-ink' },
  causal_mediator: { label: 'MEDIATOR', bg: 'bg-cobalt text-card' },
  feedback_compensator: { label: 'FEEDBACK LOOP', bg: 'bg-mustard text-ink' },
  epiphenomenon_symptom: { label: 'DECOY SYMPTOM', bg: 'bg-brick text-card' },
  failure_indicator: { label: 'FAILURE', bg: 'bg-brick text-card' },
};

export const SignalGaugeCard: React.FC<SignalGaugeCardProps> = ({
  node,
  liveValue,
  historyValues,
  isSabotaged = false,
}) => {
  const tilt = deterministicTilt(node.id, 0.85);
  const span = Math.max(1e-4, node.max_val - node.min_val);
  const pct = Math.max(0, Math.min(100, ((liveValue - node.min_val) / span) * 100));
  const tag = ROLE_TAG[node.discovered_role];

  // Hand-rolled SVG sparkline points
  const sparkPoints = (() => {
    if (!historyValues.length) return '';
    const w = 160;
    const h = 32;
    return historyValues
      .map((v, idx) => {
        const x = (idx / Math.max(1, historyValues.length - 1)) * w;
        const norm = Math.max(0, Math.min(1, (v - node.min_val) / span));
        const y = h - norm * (h - 4) - 2;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  })();

  return (
    <div
      style={{ transform: `rotate(${tilt}deg)` }}
      className={`relative bg-card border-2 border-ink shadow-hardSm p-3 ${
        isSabotaged ? 'ring-2 ring-brick' : ''
      }`}
    >
      {/* Pushpin SVG */}
      <svg
        viewBox="0 0 16 16"
        className="w-3.5 h-3.5 absolute -top-2 left-1/2 -translate-x-1/2"
        aria-hidden="true"
      >
        <circle
          cx="8"
          cy="8"
          r="6"
          fill={
            node.discovered_role === 'epiphenomenon_symptom'
              ? TOKENS.colors.brick
              : TOKENS.colors.cobalt
          }
          stroke={TOKENS.colors.ink}
          strokeWidth="2"
        />
      </svg>

      <div className="flex items-center justify-between gap-1 mb-1">
        <span className="font-heading font-bold text-xs uppercase truncate" title={node.label}>
          {node.label}
        </span>
        <span className={`px-1.5 py-0.5 text-[9px] font-mono font-bold border border-ink ${tag.bg}`}>
          {isSabotaged ? 'SABOTAGED' : tag.label}
        </span>
      </div>

      <div className="flex items-baseline justify-between font-mono my-1">
        <strong className="text-base font-bold">
          {node.unit === 'prob'
            ? `${(liveValue * 100).toFixed(1)}%`
            : `${liveValue.toFixed(1)} ${node.unit}`}
        </strong>
        <span className="text-[10px]">
          r={node.corr_with_failure >= 0 ? '+' : ''}
          {node.corr_with_failure.toFixed(2)}
        </span>
      </div>

      {/* Sparkline */}
      <svg viewBox="0 0 160 32" className="w-full h-8 bg-paper border border-ink mb-1.5">
        {sparkPoints && (
          <polyline
            fill="none"
            stroke={
              isSabotaged
                ? TOKENS.colors.brick
                : node.has_causal_path_to_failure
                ? TOKENS.colors.cobalt
                : TOKENS.colors.ink
            }
            strokeWidth="2"
            points={sparkPoints}
          />
        )}
      </svg>

      {/* Linear analog meter bar */}
      <div className="w-full h-2.5 bg-paper border border-ink relative">
        <div
          className="h-full bg-ink transition-all duration-150"
          style={{ width: `${pct.toFixed(1)}%` }}
        />
      </div>
    </div>
  );
};
