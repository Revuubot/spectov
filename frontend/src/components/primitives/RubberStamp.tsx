import React from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { deterministicTilt } from '../../styles/tokens';
import type { EdgeVerdict } from '../../types/causaltwin';

export type StampVariant =
  | EdgeVerdict
  | 'HIT'
  | 'MISS'
  | 'FALSE STRING'
  | "CAN'T TELL"
  | 'CASE ACTIVE'
  | 'STABILIZED';

interface RubberStampProps {
  text: StampVariant | string;
  variant?: 'cobalt' | 'brick' | 'mustard' | 'orange' | 'ink';
  seedId?: string;
  size?: 'xs' | 'sm' | 'md';
  className?: string;
}

export function resolveStampVariant(
  text: string,
  explicit?: RubberStampProps['variant']
): NonNullable<RubberStampProps['variant']> {
  if (explicit) return explicit;
  const upper = text.toUpperCase();
  if (upper.includes('CORRELATED') || upper === 'MISS' || upper === 'FALSE STRING' || upper === 'CASE ACTIVE') {
    return 'brick';
  }
  if (upper.includes('UNRESOLVED') || upper.includes("CAN'T TELL")) {
    return 'mustard';
  }
  if (upper.includes('CAUSAL') || upper === 'HIT' || upper === 'STABILIZED') {
    return 'cobalt';
  }
  return 'ink';
}

const VARIANT_CLASSES: Record<NonNullable<RubberStampProps['variant']>, string> = {
  cobalt: 'border-cobalt text-cobalt bg-card',
  brick: 'border-brick text-brick bg-card',
  mustard: 'border-ink text-ink bg-mustard',
  orange: 'border-ink text-ink bg-orange',
  ink: 'border-ink text-ink bg-card',
};

const SIZE_CLASSES: Record<NonNullable<RubberStampProps['size']>, string> = {
  xs: 'px-1.5 py-0.5 text-[10px] tracking-wider',
  sm: 'px-2.5 py-0.5 text-[11px] tracking-widest',
  md: 'px-3 py-1 text-xs tracking-widest',
};

export const RubberStamp: React.FC<RubberStampProps> = ({
  text,
  variant,
  seedId,
  size = 'sm',
  className = '',
}) => {
  const prefersReduced = useReducedMotion();
  const resolved = resolveStampVariant(text, variant);
  const tilt = deterministicTilt(seedId || text, 1.4);

  return (
    <motion.span
      data-testid="rubber-stamp"
      data-variant={resolved}
      initial={
        prefersReduced
          ? { opacity: 1, scale: 1, rotate: tilt }
          : { opacity: 0, scale: 1.4, rotate: tilt - 5 }
      }
      animate={{ opacity: 1, scale: 1, rotate: tilt }}
      transition={
        prefersReduced
          ? { duration: 0 }
          : { type: 'spring', stiffness: 520, damping: 22, mass: 0.7 }
      }
      className={`inline-block font-mono font-bold uppercase border-2 select-none shadow-hardSm ${VARIANT_CLASSES[resolved]} ${SIZE_CLASSES[size]} ${className}`}
    >
      {text}
    </motion.span>
  );
};
