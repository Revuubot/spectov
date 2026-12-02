import React from 'react';
import {
  BaseEdge,
  EdgeLabelRenderer,
  getBezierPath,
  type EdgeProps,
} from '@xyflow/react';
import { TOKENS } from '../../styles/tokens';
import type { EdgeVerdict } from '../../types/causaltwin';

export interface StringEdgeData extends Record<string, unknown> {
  verdict: EdgeVerdict;
  weight: number;
  stability: number; // 0..1 bootstrap confidence
  lag: number;
  sign: number;
  isSevered?: boolean;
  truthStatus?: 'HIT' | 'MISS' | 'FALSE STRING' | null;
  onSelectEdge?: (edgeId: string) => void;
}

export function getEdgeVisualSpec(
  verdict: EdgeVerdict,
  weight: number,
  stability: number
): {
  stroke: string;
  strokeDasharray: string | undefined;
  strokeWidth: number;
  opacity: number;
} {
  const clampedStability = Math.max(0.35, Math.min(1, stability));
  const strokeWidth = Number(
    Math.min(5.5, Math.max(2, 1.8 + Math.abs(weight) * 3.8)).toFixed(2)
  );

  if (verdict === 'CAUSAL') {
    return {
      stroke: TOKENS.colors.cobalt,
      strokeDasharray: undefined,
      strokeWidth,
      opacity: Number((0.55 + 0.45 * clampedStability).toFixed(2)),
    };
  }
  if (verdict === 'CORRELATED ONLY') {
    return {
      stroke: TOKENS.colors.brick,
      strokeDasharray: '7 5',
      strokeWidth: Math.max(2, strokeWidth - 0.5),
      opacity: 0.85,
    };
  }
  // UNRESOLVED / CONFOUNDED
  return {
    stroke: TOKENS.colors.mustard,
    strokeDasharray: '10 4 2 4',
    strokeWidth,
    opacity: Number((0.5 + 0.45 * clampedStability).toFixed(2)),
  };
}

export const StringEdge: React.FC<EdgeProps> = ({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  data,
}) => {
  const typed = (data || {}) as unknown as StringEdgeData;
  const verdict: EdgeVerdict = typed.verdict || 'CAUSAL';
  const spec = getEdgeVisualSpec(
    verdict,
    typed.weight ?? 0.4,
    typed.stability ?? 0.85
  );

  const [edgePath, labelX, labelY] = getBezierPath({
    sourceX,
    sourceY,
    sourcePosition,
    targetX,
    targetY,
    targetPosition,
    curvature: typed.lag > 0 ? 0.42 : 0.22,
  });

  const isFalseString = typed.truthStatus === 'FALSE STRING';
  const isSevered = Boolean(typed.isSevered);

  const badgeBg =
    verdict === 'CAUSAL'
      ? 'bg-cobalt text-card border-ink'
      : verdict === 'CORRELATED ONLY'
      ? 'bg-brick text-card border-ink'
      : 'bg-mustard text-ink border-ink';

  return (
    <>
      <BaseEdge
        id={id}
        path={edgePath}
        style={{
          stroke: isSevered || isFalseString ? TOKENS.colors.brick : spec.stroke,
          strokeWidth: spec.strokeWidth,
          strokeDasharray: isSevered ? '3 5' : spec.strokeDasharray,
          opacity: isSevered ? 0.4 : spec.opacity,
        }}
      />

      <EdgeLabelRenderer>
        <div
          style={{
            position: 'absolute',
            transform: `translate(-50%, -50%) translate(${labelX}px,${labelY}px)`,
            pointerEvents: 'all',
          }}
          className="nodrag nopan"
        >
          <button
            type="button"
            data-testid={`edge-stamp-${id}`}
            data-verdict={verdict}
            onClick={() => typed.onSelectEdge?.(id)}
            className={`px-1.5 py-0.5 border-2 font-mono text-[9px] font-bold uppercase shadow-hardSm flex items-center gap-1 ${badgeBg}`}
          >
            <span>
              {isSevered
                ? 'CUT BY DO()'
                : typed.lag > 0
                ? `${verdict} [L${typed.lag}]`
                : verdict}
            </span>
            {typed.truthStatus && (
              <span
                data-testid={`truth-mark-${typed.truthStatus}`}
                className={`px-1 border border-ink font-extrabold ${
                  typed.truthStatus === 'HIT'
                    ? 'bg-card text-cobalt'
                    : 'bg-card text-brick line-through'
                }`}
              >
                {typed.truthStatus === 'HIT'
                  ? '✓ HIT'
                  : typed.truthStatus === 'MISS'
                  ? '✗ MISS'
                  : '✗ FALSE'}
              </span>
            )}
          </button>
        </div>
      </EdgeLabelRenderer>
    </>
  );
};
