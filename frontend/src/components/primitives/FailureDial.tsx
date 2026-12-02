import React from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { TOKENS } from '../../styles/tokens';
import { RubberStamp } from './RubberStamp';

interface FailureDialProps {
  probability: number | null;
  baselineProbability?: number | null;
  ci90?: [number, number] | null;
  abstain?: boolean;
  abstainReason?: string;
  label?: string;
}

const MIN_ANGLE = -120;
const MAX_ANGLE = 120;

function probToAngle(p: number): number {
  const clamped = Math.max(0, Math.min(1, p));
  return MIN_ANGLE + clamped * (MAX_ANGLE - MIN_ANGLE);
}

function polarToCartesian(cx: number, cy: number, r: number, angleDeg: number) {
  const rad = ((angleDeg - 90) * Math.PI) / 180;
  return {
    x: cx + r * Math.cos(rad),
    y: cy + r * Math.sin(rad),
  };
}

function describeArcSector(
  cx: number,
  cy: number,
  rInner: number,
  rOuter: number,
  startAngle: number,
  endAngle: number
): string {
  const sA = Math.min(startAngle, endAngle);
  const eA = Math.max(startAngle, endAngle);
  const spread = Math.max(2.5, eA - sA);
  const a0 = sA;
  const a1 = Math.min(MAX_ANGLE, a0 + spread);

  const outerStart = polarToCartesian(cx, cy, rOuter, a1);
  const outerEnd = polarToCartesian(cx, cy, rOuter, a0);
  const innerStart = polarToCartesian(cx, cy, rInner, a0);
  const innerEnd = polarToCartesian(cx, cy, rInner, a1);
  const largeArc = a1 - a0 > 180 ? 1 : 0;

  return [
    `M ${outerStart.x.toFixed(2)} ${outerStart.y.toFixed(2)}`,
    `A ${rOuter} ${rOuter} 0 ${largeArc} 0 ${outerEnd.x.toFixed(2)} ${outerEnd.y.toFixed(2)}`,
    `L ${innerStart.x.toFixed(2)} ${innerStart.y.toFixed(2)}`,
    `A ${rInner} ${rInner} 0 ${largeArc} 1 ${innerEnd.x.toFixed(2)} ${innerEnd.y.toFixed(2)}`,
    'Z',
  ].join(' ');
}

function describeArcStroke(
  cx: number,
  cy: number,
  r: number,
  startAngle: number,
  endAngle: number
): string {
  const start = polarToCartesian(cx, cy, r, endAngle);
  const end = polarToCartesian(cx, cy, r, startAngle);
  const largeArc = endAngle - startAngle <= 180 ? '0' : '1';
  return `M ${start.x.toFixed(2)} ${start.y.toFixed(2)} A ${r} ${r} 0 ${largeArc} 0 ${end.x.toFixed(2)} ${end.y.toFixed(2)}`;
}

export const FailureDial: React.FC<FailureDialProps> = ({
  probability,
  baselineProbability = null,
  ci90 = null,
  abstain = false,
  abstainReason = 'Insufficient structural identifiability',
  label = 'SYSTEM FAILURE PROBABILITY',
}) => {
  const prefersReduced = useReducedMotion();
  const isAbstaining = abstain || probability === null || Number.isNaN(probability);
  const safeProb = isAbstaining ? 0.5 : Math.max(0, Math.min(1, probability));
  const needleAngle = probToAngle(safeProb);

  const ciLo = ci90 ? Math.max(0, Math.min(1, ci90[0])) : safeProb;
  const ciHi = ci90 ? Math.max(ciLo, Math.min(1, ci90[1])) : safeProb;
  const ciWidthPct = (ciHi - ciLo) * 100;

  const cx = 150;
  const cy = 142;

  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  return (
    <div
      data-testid="failure-dial"
      className="relative bg-card border-2 border-ink shadow-hard p-4 select-none"
    >
      {/* Masking tape header */}
      <div className="flex items-center justify-between gap-2 border-b-2 border-ink pb-2 mb-2">
        <span className="font-heading font-bold text-xs tracking-wider uppercase">
          {label}
        </span>
        {isAbstaining ? (
          <RubberStamp text="CAN'T TELL" variant="mustard" size="xs" />
        ) : safeProb > 0.5 ? (
          <RubberStamp text="CRITICAL" variant="brick" size="xs" />
        ) : safeProb > 0.2 ? (
          <RubberStamp text="ELEVATED" variant="mustard" size="xs" />
        ) : (
          <RubberStamp text="SAFE SLA" variant="cobalt" size="xs" />
        )}
      </div>

      <svg
        viewBox="0 0 300 185"
        className="w-full max-w-[320px] mx-auto overflow-visible"
        role="img"
        aria-label={
          isAbstaining
            ? `${label}: CAN'T TELL`
            : `${label}: ${(safeProb * 100).toFixed(1)} percent`
        }
      >
        <defs>
          <pattern
            id="ci-hatch"
            width="6"
            height="6"
            patternTransform="rotate(45 0 0)"
            patternUnits="userSpaceOnUse"
          >
            <line
              x1="0"
              y1="0"
              x2="0"
              y2="6"
              stroke={TOKENS.colors.orange}
              strokeWidth="2.2"
            />
          </pattern>
        </defs>

        {/* Main outer bezel arc */}
        <path
          d={describeArcStroke(cx, cy, 108, MIN_ANGLE, MAX_ANGLE)}
          fill="none"
          stroke={TOKENS.colors.ink}
          strokeWidth="12"
        />
        <path
          d={describeArcStroke(cx, cy, 108, MIN_ANGLE, probToAngle(0.2))}
          fill="none"
          stroke={TOKENS.colors.cobalt}
          strokeWidth="8"
        />
        <path
          d={describeArcStroke(cx, cy, 108, probToAngle(0.2), probToAngle(0.55))}
          fill="none"
          stroke={TOKENS.colors.mustard}
          strokeWidth="8"
        />
        <path
          d={describeArcStroke(cx, cy, 108, probToAngle(0.55), MAX_ANGLE)}
          fill="none"
          stroke={TOKENS.colors.brick}
          strokeWidth="8"
        />

        {/* Confidence Interval Band Sector (wider CI => wider hatched arc) */}
        {!isAbstaining && ci90 && (
          <path
            data-testid="failure-dial-ci-band"
            data-ci-width={ciWidthPct.toFixed(1)}
            d={describeArcSector(
              cx,
              cy,
              36,
              99,
              probToAngle(ciLo),
              probToAngle(ciHi)
            )}
            fill="url(#ci-hatch)"
            stroke={TOKENS.colors.orange}
            strokeWidth="1.5"
          />
        )}

        {/* Tick marks and numeric labels */}
        {ticks.map((t) => {
          const ang = probToAngle(t);
          const pOuter = polarToCartesian(cx, cy, 116, ang);
          const pInner = polarToCartesian(cx, cy, 96, ang);
          const pLabel = polarToCartesian(cx, cy, 80, ang);
          return (
            <g key={t}>
              <line
                x1={pInner.x}
                y1={pInner.y}
                x2={pOuter.x}
                y2={pOuter.y}
                stroke={TOKENS.colors.ink}
                strokeWidth="2.2"
              />
              <text
                x={pLabel.x}
                y={pLabel.y + 3}
                textAnchor="middle"
                className="font-mono text-[10px] font-bold"
                fill={TOKENS.colors.ink}
              >
                {Math.round(t * 100)}
              </text>
            </g>
          );
        })}

        {/* Baseline ghost marker if different */}
        {!isAbstaining &&
          baselineProbability !== null &&
          Math.abs(baselineProbability - safeProb) > 0.01 && (
            <g
              transform={`rotate(${probToAngle(baselineProbability)} ${cx} ${cy})`}
            >
              <line
                x1={cx}
                y1={cy - 78}
                x2={cx}
                y2={cy - 102}
                stroke={TOKENS.colors.brick}
                strokeWidth="3"
                strokeDasharray="3 2"
              />
            </g>
          )}

        {/* Spring-physics needle */}
        {!isAbstaining && (
          <motion.g
            data-testid="failure-dial-needle"
            initial={false}
            animate={{ rotate: needleAngle }}
            transition={
              prefersReduced
                ? { duration: 0 }
                : {
                    type: 'spring',
                    stiffness: ciWidthPct > 25 ? 150 : 240,
                    damping: ciWidthPct > 25 ? 11 : 19,
                    mass: 0.9,
                  }
            }
            style={{ originX: `${cx}px`, originY: `${cy}px` }}
          >
            <polygon
              points={`${cx - 5},${cy} ${cx},${cy - 98} ${cx + 5},${cy}`}
              fill={TOKENS.colors.ink}
              stroke={TOKENS.colors.ink}
              strokeWidth="1.5"
            />
            <line
              x1={cx}
              y1={cy - 65}
              x2={cx}
              y2={cy - 95}
              stroke={TOKENS.colors.orange}
              strokeWidth="2.5"
            />
          </motion.g>
        )}

        {/* Center cap */}
        <circle
          cx={cx}
          cy={cy}
          r="12"
          fill={TOKENS.colors.card}
          stroke={TOKENS.colors.ink}
          strokeWidth="3"
        />
        <circle cx={cx} cy={cy} r="4" fill={TOKENS.colors.ink} />

        {/* Abstain overlay stamp inside dial */}
        {isAbstaining && (
          <g transform={`translate(${cx}, ${cy - 44})`}>
            <rect
              x="-74"
              y="-18"
              width="148"
              height="34"
              fill={TOKENS.colors.mustard}
              stroke={TOKENS.colors.ink}
              strokeWidth="2.5"
            />
            <text
              x="0"
              y="4"
              textAnchor="middle"
              className="font-mono text-sm font-bold"
              fill={TOKENS.colors.ink}
            >
              CAN&apos;T TELL
            </text>
          </g>
        )}
      </svg>

      {/* Bottom numeric readout */}
      <div className="border-t-2 border-ink pt-2 mt-1 flex items-center justify-between text-xs font-mono">
        {isAbstaining ? (
          <div className="w-full text-center font-bold text-brick" data-testid="failure-dial-abstain-msg">
            ABSTAINED: {abstainReason}
          </div>
        ) : (
          <>
            <div>
              <span className="text-[10px] uppercase block opacity-75">READOUT</span>
              <strong className="text-xl font-bold" data-testid="failure-dial-value">
                {(safeProb * 100).toFixed(1)}%
              </strong>
            </div>
            <div className="text-right">
              <span className="text-[10px] uppercase block opacity-75">90% CI BAND</span>
              <span className="font-semibold">
                {ci90
                  ? `[${(ci90[0] * 100).toFixed(1)}%, ${(ci90[1] * 100).toFixed(1)}%]`
                  : 'POINT EST.'}
              </span>
            </div>
          </>
        )}
      </div>
    </div>
  );
};
