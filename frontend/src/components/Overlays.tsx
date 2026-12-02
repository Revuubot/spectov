import React, { useState } from 'react';
import { useInvestigationStore } from '../store/investigationStore';
import type { ScreenId } from '../types/causaltwin';

const TOUR_STEPS: Array<{
  screen: ScreenId;
  title: string;
  body: string;
}> = [
  {
    screen: 'floor',
    title: 'STEP 1/4 — THE PLANT FLOOR & KNOBS',
    body: 'Inspect the live schematic, failure-probability dial (hatched arc = 90% confidence interval), and physical detent knobs. Try killing a sensor in the Sabotage Bench to watch graph confidence update.',
  },
  {
    screen: 'board',
    title: 'STEP 2/4 — THE INVESTIGATION BOARD',
    body: 'Pinned index cards show discovered causal structure. Solid cobalt strings = proven causal; dashed brick strings = correlated-only decoys; mustard = unresolved/feedback. Click the "???" card to flip the hidden confounder.',
  },
  {
    screen: 'board',
    title: 'STEP 3/4 — GRAB-A-KNOB RIPPLE & REGIME SCRUBBER',
    body: 'Drag an actuator slider on any card to trigger a lag-ordered causal ripple via /simulate-do. Scrub the bottom timeline across the Regime Shift tick to watch strings rewire, or press [T] to Peel Back to Truth.',
  },
  {
    screen: 'scoreboard',
    title: 'STEP 4/4 — SCOREBOARD & PICK YOUR FIX',
    body: 'Challenge CausalTwin and the GBDT-SHAP baseline head-to-head in the true physics simulator, inspect hatched evaluation plots, and download the full Markdown/JSON dossier.',
  },
];

export const GuidedTourModal: React.FC = () => {
  const { tourOpen, completeTour, setActiveScreen } = useInvestigationStore();
  const [stepIdx, setStepIdx] = useState(0);

  if (!tourOpen) return null;
  const current = TOUR_STEPS[stepIdx];

  const goNext = () => {
    if (stepIdx + 1 >= TOUR_STEPS.length) {
      setStepIdx(0);
      completeTour();
    } else {
      const next = stepIdx + 1;
      setStepIdx(next);
      setActiveScreen(TOUR_STEPS[next].screen);
    }
  };

  return (
    <div
      data-testid="guided-tour-modal"
      className="fixed inset-0 z-50 bg-ink/60 flex items-center justify-center p-4"
    >
      <div className="max-w-md w-full bg-card border-2 border-ink shadow-hardLg p-5 font-mono">
        <div className="flex items-center justify-between border-b-2 border-ink pb-2 mb-3">
          <span className="masking-tape px-2 py-0.5 text-[10px] font-bold uppercase">
            FIELD BRIEFING
          </span>
          <button
            type="button"
            data-testid="tour-skip-btn"
            onClick={() => {
              setStepIdx(0);
              completeTour();
            }}
            className="text-xs font-bold underline"
          >
            SKIP TOUR
          </button>
        </div>

        <h2 className="font-heading font-extrabold text-base uppercase mb-2">
          {current.title}
        </h2>
        <p className="text-xs leading-relaxed mb-4">{current.body}</p>

        <div className="flex items-center justify-between">
          <span className="text-[11px] font-bold">
            CARD {stepIdx + 1} OF {TOUR_STEPS.length}
          </span>
          <button
            type="button"
            data-testid="tour-next-btn"
            onClick={goNext}
            className="px-4 py-1.5 bg-orange hover:bg-mustard border-2 border-ink shadow-hardSm text-xs font-bold uppercase"
          >
            {stepIdx + 1 >= TOUR_STEPS.length ? 'FINISH BRIEFING' : 'NEXT STEP →'}
          </button>
        </div>
      </div>
    </div>
  );
};

export const ShortcutSheetModal: React.FC = () => {
  const { shortcutsOpen, setShortcutsOpen } = useInvestigationStore();
  if (!shortcutsOpen) return null;

  const rows = [
    ['1 / 2 / 3', 'Switch screens (The Floor / The Board / Scoreboard)'],
    ['SPACE', 'Play / Pause live telemetry stream'],
    ['T', 'Toggle "Peel back to truth" overlay on The Board'],
    ['R', 'Reset active case & clear do() interventions'],
    ['ARROW KEYS', 'Step focused rotary detent knob up or down'],
    ['?', 'Replay 4-step investigator tour'],
  ];

  return (
    <div
      data-testid="shortcut-sheet-modal"
      className="fixed inset-0 z-50 bg-ink/60 flex items-center justify-center p-4"
    >
      <div className="max-w-md w-full bg-card border-2 border-ink shadow-hardLg p-5 font-mono">
        <div className="flex items-center justify-between border-b-2 border-ink pb-2 mb-3">
          <h2 className="font-heading font-extrabold text-base uppercase">
            OPERATOR KEYBOARD SHORTCUTS
          </h2>
          <button
            type="button"
            onClick={() => setShortcutsOpen(false)}
            className="px-2 py-0.5 bg-paper border border-ink text-xs font-bold"
          >
            CLOSE
          </button>
        </div>

        <div className="space-y-2 text-xs">
          {rows.map(([key, desc]) => (
            <div
              key={key}
              className="flex items-center justify-between gap-3 border-b border-ink/30 pb-1.5"
            >
              <kbd className="bg-mustard border-2 border-ink px-2 py-0.5 font-bold shrink-0">
                {key}
              </kbd>
              <span className="text-right">{desc}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

export const BoardStatusCard: React.FC<{
  mode: 'loading' | 'error';
  message: string;
  onRetry?: () => void;
}> = ({ mode, message, onRetry }) => {
  return (
    <div
      data-testid={`board-status-${mode}`}
      className="max-w-lg mx-auto my-14 bg-card border-2 border-ink shadow-hardLg p-6 font-mono text-center"
    >
      <div className="inline-block masking-tape px-3 py-0.5 text-[11px] font-bold uppercase mb-3">
        {mode === 'error' ? 'WIRE FAULT DETECTED' : 'BUILDING CASE DOSSIER'}
      </div>
      <h2 className="font-heading font-extrabold text-xl uppercase mb-2">
        {mode === 'error'
          ? 'String is tangled. Retrying...'
          : 'Pinning telemetry evidence to board...'}
      </h2>
      <p className="text-xs mb-4">{message}</p>
      {onRetry && (
        <button
          type="button"
          data-testid="status-retry-btn"
          onClick={onRetry}
          className="px-4 py-2 bg-orange hover:bg-mustard border-2 border-ink shadow-hardSm text-xs font-bold uppercase"
        >
          RECONNECT WIRE NOW
        </button>
      )}
    </div>
  );
};
