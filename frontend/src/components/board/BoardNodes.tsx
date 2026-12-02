import React, { useEffect, useState } from 'react';
import { Handle, Position, type NodeProps } from '@xyflow/react';
import { motion, useReducedMotion } from 'framer-motion';
import { deterministicTilt, TOKENS } from '../../styles/tokens';
import type { CausalNode } from '../../types/causaltwin';
import { RubberStamp } from '../primitives/RubberStamp';

export interface IndexCardNodeData extends Record<string, unknown> {
  node: CausalNode;
  displayValue: number;
  baselineEnd: number;
  intervenedEnd: number;
  isClamped: boolean;
  rippleSeq: number;
  rippleDelayMs: number | null;
  onStepValue?: (nodeId: string, nextVal: number) => void;
  onInspect: (nodeId: string) => void;
}

export const IndexCardNode: React.FC<NodeProps> = ({ data }) => {
  const typed = data as unknown as IndexCardNodeData;
  const {
    node,
    displayValue,
    baselineEnd,
    intervenedEnd,
    isClamped,
    rippleSeq,
    rippleDelayMs,
    onStepValue,
    onInspect,
  } = typed;

  const prefersReduced = useReducedMotion();
  const [pulsing, setPulsing] = useState(false);
  const tilt = deterministicTilt(node.id, 1.15);

  useEffect(() => {
    if (rippleSeq === 0 || rippleDelayMs === null) {
      setPulsing(false);
      return;
    }
    const t1 = window.setTimeout(() => setPulsing(true), prefersReduced ? 0 : rippleDelayMs);
    const t2 = window.setTimeout(
      () => setPulsing(false),
      prefersReduced ? 80 : rippleDelayMs + 480
    );
    return () => {
      window.clearTimeout(t1);
      window.clearTimeout(t2);
    };
  }, [rippleSeq, rippleDelayMs, prefersReduced]);

  const span = Math.max(1e-4, node.max_val - node.min_val);
  const step = Number((span / 20).toFixed(2)) || 0.5;
  const delta = intervenedEnd - baselineEnd;

  const roleBadge =
    node.discovered_role === 'root_actuator'
      ? { text: 'ACTIONABLE KNOB', variant: 'orange' as const }
      : node.discovered_role === 'failure_indicator'
      ? { text: 'TARGET HAZARD', variant: 'brick' as const }
      : node.discovered_role === 'epiphenomenon_symptom'
      ? { text: 'CORRELATED ONLY', variant: 'brick' as const }
      : node.discovered_role === 'feedback_compensator'
      ? { text: 'FEEDBACK LOOP', variant: 'mustard' as const }
      : { text: 'CAUSAL MEDIATOR', variant: 'cobalt' as const };

  return (
    <motion.div
      data-testid={`board-node-${node.id}`}
      animate={
        pulsing && !prefersReduced
          ? { scale: [1, 1.06, 1], rotate: tilt }
          : { scale: 1, rotate: tilt }
      }
      transition={{ duration: 0.32 }}
      onClick={() => onInspect(node.id)}
      className={`w-[218px] bg-card border-2 border-ink shadow-hard p-2.5 cursor-pointer select-none relative ${
        pulsing ? 'ring-4 ring-orange' : isClamped ? 'ring-2 ring-orange' : ''
      }`}
    >
      <Handle
        type="target"
        position={Position.Left}
        className="!w-2.5 !h-2.5 !bg-ink !border-2 !border-card"
      />
      <Handle
        type="source"
        position={Position.Right}
        className="!w-2.5 !h-2.5 !bg-ink !border-2 !border-card"
      />

      {/* Pushpin */}
      <svg
        viewBox="0 0 18 18"
        className="w-4 h-4 absolute -top-2.5 left-1/2 -translate-x-1/2"
        aria-hidden="true"
      >
        <circle
          cx="9"
          cy="9"
          r="7"
          fill={
            node.discovered_role === 'failure_indicator' ||
            node.discovered_role === 'epiphenomenon_symptom'
              ? TOKENS.colors.brick
              : node.controllable
              ? TOKENS.colors.orange
              : TOKENS.colors.cobalt
          }
          stroke={TOKENS.colors.ink}
          strokeWidth="2"
        />
        <circle cx="7" cy="7" r="2" fill={TOKENS.colors.card} />
      </svg>

      {/* Top ruled index-card line */}
      <div className="border-b-2 border-brick pb-1 mb-1.5 flex items-center justify-between gap-1">
        <span className="font-heading font-bold text-xs uppercase leading-tight truncate">
          {node.label}
        </span>
        {isClamped && (
          <span className="bg-orange text-ink border border-ink px-1 text-[9px] font-mono font-bold">
            DO()
          </span>
        )}
      </div>

      <div className="mb-1.5">
        <RubberStamp text={roleBadge.text} variant={roleBadge.variant} size="xs" seedId={node.id} />
      </div>

      {/* Numeric Readout */}
      <div className="flex items-baseline justify-between font-mono text-xs border-t border-ink/30 pt-1">
        <strong className="text-sm font-bold" data-testid={`board-node-val-${node.id}`}>
          {node.unit === 'prob'
            ? `${(displayValue * 100).toFixed(1)}%`
            : `${displayValue.toFixed(1)} ${node.unit}`}
        </strong>
        <span className="text-[10px]">
          {Math.abs(delta) > 0.002 ? (
            <strong className={delta < 0 ? 'text-cobalt' : 'text-brick'}>
              {delta >= 0 ? '+' : ''}
              {node.unit === 'prob' ? `${(delta * 100).toFixed(1)}pp` : delta.toFixed(1)}
            </strong>
          ) : (
            <span className="opacity-70">NO SHIFT</span>
          )}
        </span>
      </div>

      {/* Inline grab-a-knob control for actionable actuators right on the corkboard! */}
      {node.controllable && onStepValue && (
        <div
          className="mt-2 pt-1.5 border-t-2 border-ink flex items-center gap-1.5"
          onClick={(e) => e.stopPropagation()}
        >
          <button
            type="button"
            aria-label={`Lower ${node.label} on board`}
            onClick={() =>
              onStepValue(node.id, Math.max(node.min_val, Number((displayValue - step).toFixed(2))))
            }
            className="px-1.5 py-0.5 bg-paper hover:bg-mustard border border-ink font-mono text-xs font-bold"
          >
            -
          </button>
          <input
            type="range"
            aria-label={`Board slider ${node.label}`}
            data-testid={`board-slider-${node.id}`}
            min={node.min_val}
            max={node.max_val}
            step={Number((span / 80).toFixed(3)) || 0.1}
            value={displayValue}
            onChange={(e) => onStepValue(node.id, Number(e.target.value))}
            className="w-full accent-orange cursor-pointer h-2"
          />
          <button
            type="button"
            aria-label={`Raise ${node.label} on board`}
            onClick={() =>
              onStepValue(node.id, Math.min(node.max_val, Number((displayValue + step).toFixed(2))))
            }
            className="px-1.5 py-0.5 bg-paper hover:bg-mustard border border-ink font-mono text-xs font-bold"
          >
            +
          </button>
        </div>
      )}
    </motion.div>
  );
};

export interface ConfounderCardNodeData extends Record<string, unknown> {
  node: CausalNode;
  isFlipped: boolean;
  onToggleFlip: (nodeId: string) => void;
  onInspect: (nodeId: string) => void;
}

export const ConfounderCardNode: React.FC<NodeProps> = ({ data }) => {
  const typed = data as unknown as ConfounderCardNodeData;
  const { node, isFlipped, onToggleFlip, onInspect } = typed;
  const prefersReduced = useReducedMotion();
  const tilt = deterministicTilt(node.id, 1.2);

  return (
    <div
      style={{ perspective: '900px', transform: `rotate(${tilt}deg)` }}
      className="w-[222px] h-[142px] relative select-none"
    >
      <Handle
        type="source"
        position={Position.Right}
        className="!w-2.5 !h-2.5 !bg-ink !border-2 !border-card z-20"
      />

      <motion.div
        data-testid={`confounder-card-${node.id}`}
        data-flipped={isFlipped ? 'true' : 'false'}
        role="button"
        tabIndex={0}
        aria-label={
          isFlipped
            ? `Confounder revealed: ${node.label}. Click to inspect or flip.`
            : 'Hidden confounder mystery card. Click to flip and reveal.'
        }
        onClick={() => onToggleFlip(node.id)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            onToggleFlip(node.id);
          }
        }}
        animate={{ rotateY: isFlipped ? 180 : 0 }}
        transition={
          prefersReduced
            ? { duration: 0 }
            : { type: 'spring', stiffness: 260, damping: 22 }
        }
        style={{ transformStyle: 'preserve-3d' }}
        className="w-full h-full relative cursor-pointer"
      >
        {/* FRONT (Face-down "???" Mystery Dossier Card) */}
        <div
          style={{ backfaceVisibility: 'hidden' }}
          className="absolute inset-0 bg-mustard border-2 border-ink shadow-hard p-3 flex flex-col items-center justify-between text-center"
        >
          <span className="text-[10px] font-mono font-bold uppercase tracking-widest border-b-2 border-ink w-full pb-1">
            SUSPECT CONFOUNDER
          </span>
          <div className="font-heading font-extrabold text-3xl tracking-widest">???</div>
          <span className="text-[10px] font-mono font-bold bg-card border border-ink px-2 py-0.5">
            CLICK TO FLIP CARD
          </span>
        </div>

        {/* BACK (Revealed Confounder + Evidence) */}
        <div
          style={{
            backfaceVisibility: 'hidden',
            transform: 'rotateY(180deg)',
          }}
          className="absolute inset-0 bg-card border-2 border-ink shadow-hard p-2.5 flex flex-col justify-between"
        >
          <div>
            <div className="flex items-center justify-between border-b-2 border-ink pb-1 mb-1">
              <span className="font-heading font-bold text-xs uppercase truncate">
                {node.label}
              </span>
              <span className="bg-mustard border border-ink px-1 text-[9px] font-mono font-bold">
                EXOGENOUS
              </span>
            </div>
            <p className="text-[10px] font-mono leading-snug line-clamp-3">
              {node.description || 'Common upstream driver creating non-actuated correlation.'}
            </p>
          </div>
          <div className="flex items-center justify-between text-[10px] font-mono border-t border-ink pt-1">
            <span>
              VAL: <strong>{node.current_value.toFixed(1)}</strong> {node.unit}
            </span>
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onInspect(node.id);
              }}
              className="underline font-bold text-cobalt"
            >
              EVIDENCE
            </button>
          </div>
        </div>
      </motion.div>
    </div>
  );
};
