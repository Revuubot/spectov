/**
 * SINGLE SOURCE OF TRUTH FOR "THE INVESTIGATION BOARD" DESIGN TOKENS.
 * Hex color values are defined ONLY in this file and referenced everywhere else
 * via TOKENS.* in TypeScript/SVG and Tailwind custom theme classes.
 */
export const TOKENS = {
  colors: {
    paper: '#F2EBDD',
    card: '#FBF7EE',
    ink: '#16130F',
    orange: '#FF5A1F',
    cobalt: '#1F4FFF',
    mustard: '#E8B923',
    brick: '#C8321E',
    transparent: 'transparent',
    current: 'currentColor',
  },
  fonts: {
    heading: ['"Bricolage Grotesque"', '"Archivo Black"', '"Arial Black"', 'sans-serif'],
    mono: ['"IBM Plex Mono"', '"Courier New"', 'monospace'],
  },
  shadows: {
    hard: '4px 4px 0 #16130F',
    hardSm: '2px 2px 0 #16130F',
    hardLg: '6px 6px 0 #16130F',
    none: 'none',
  },
};

export function injectTokenCssVariables() {
  if (typeof document === 'undefined') return;
  const root = document.documentElement;
  root.style.setProperty('--ct-paper', TOKENS.colors.paper);
  root.style.setProperty('--ct-card', TOKENS.colors.card);
  root.style.setProperty('--ct-ink', TOKENS.colors.ink);
  root.style.setProperty('--ct-orange', TOKENS.colors.orange);
  root.style.setProperty('--ct-cobalt', TOKENS.colors.cobalt);
  root.style.setProperty('--ct-mustard', TOKENS.colors.mustard);
  root.style.setProperty('--ct-brick', TOKENS.colors.brick);
  root.style.setProperty('--ct-shadow-hard', TOKENS.shadows.hard);
  root.style.setProperty('--ct-shadow-sm', TOKENS.shadows.hardSm);
}

/**
 * Deterministic slight card rotation in [-1.35deg, +1.35deg] keyed by stable string ID.
 * Never uses Math.random().
 */
export function deterministicTilt(id, scale = 1) {
  let hash = 2166136261;
  const str = String(id);
  for (let i = 0; i < str.length; i += 1) {
    hash ^= str.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  const normalized = ((hash >>> 0) % 271) / 100 - 1.35; // [-1.35, +1.35]
  return Number((normalized * scale).toFixed(2));
}
