import React, { useMemo } from 'react';
import { TOKENS } from '../../styles/tokens';
import type {
  CounterfactualSimResult,
  TwinAnalysisPayload,
} from '../../types/causaltwin';
import { useInvestigationStore } from '../../store/investigationStore';
import { FailureDial } from '../primitives/FailureDial';
import { DetentKnob } from '../primitives/DetentKnob';
import { SignalGaugeCard } from '../primitives/SignalGaugeCard';
import { RubberStamp } from '../primitives/RubberStamp';

interface FloorScreenProps {
  analysis: TwinAnalysisPayload;
  simResult: CounterfactualSimResult | null;
  isSimulating: boolean;
  isSabotaging: boolean;
  onKnobChange: (variable: string, value: number) => void;
  onResetKnobs: () => void;
  onStreamStep: (nTicks: number) => void;
  onSabotageSensor: (variable: string, mode: 'kill' | 'noise') => void;
  onRestoreTelemetry: () => void;
  onOpenPickYourFix: () => void;
}

export const FloorScreen: React.FC<FloorScreenProps> = ({
  analysis,
  simResult,
  isSimulating,
  isSabotaging,
  onKnobChange,
  onResetKnobs,
  onStreamStep,
  onSabotageSensor,
  onRestoreTelemetry,
  onOpenPickYourFix,
}) => {
  const {
    activeInterventions,
    playheadIndex,
    setPlayheadIndex,
    isPlaying,
    togglePlay,
    sabotage,
    soundEnabled,
    lastWhatIfMs,
  } = useInvestigationStore();

  const windowRows = analysis.telemetry_window;
  const clampedIdx = Math.max(0, Math.min(windowRows.length - 1, playheadIndex));
  const activeRow = windowRows[clampedIdx] || {};
  const activeTick = Number(activeRow.tick ?? analysis.total_ticks - 1);

  const nodes = analysis.causal_graph.nodes;
  const actuators = useMemo(
    () => nodes.filter((n) => n.controllable && n.id !== analysis.target_var),
    [nodes, analysis.target_var]
  );
  const mediators = useMemo(
    () =>
      nodes.filter(
        (n) =>
          !n.controllable &&
          n.id !== analysis.target_var &&
          (n.discovered_role === 'causal_mediator' ||
            n.discovered_role === 'feedback_compensator')
      ),
    [nodes, analysis.target_var]
  );
  const decoysAndExog = useMemo(
    () =>
      nodes.filter(
        (n) =>
          !n.controllable &&
          n.id !== analysis.target_var &&
          (n.discovered_role === 'epiphenomenon_symptom' ||
            n.discovered_role === 'exogenous_confounder')
      ),
    [nodes, analysis.target_var]
  );
  const targetNode = nodes.find((n) => n.id === analysis.target_var);
  const observableSensors = useMemo(
    () => nodes.filter((n) => !n.controllable && n.id !== analysis.target_var),
    [nodes, analysis.target_var]
  );

  // Check if backend abstains due to zero discovered target parents or collapsed confidence
  const targetIncomingCount = analysis.causal_graph.edges.filter(
    (e) => e.target === analysis.target_var
  ).length;
  const overallConfidence = analysis.explanation.confidence_breakdown.overall_confidence;
  const shouldAbstain = targetIncomingCount === 0 || overallConfidence < 0.35;

  const hasActiveDo = Object.keys(activeInterventions).length > 0;
  const dialProb = hasActiveDo && simResult
    ? simResult.counterfactual_risk
    : Number(activeRow[analysis.target_var] ?? analysis.current_failure_risk);

  const dialCi: [number, number] | null = simResult
    ? simResult.counterfactual_risk_ci90
    : analysis.optimization.recommended_intervention?.risk_ci90 || null;

  return (
    <div data-testid="screen-floor" className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
      {/* LEFT / CENTER (8 cols): Plant Schematic Blueprint + Live Signal Gauges */}
      <div className="xl:col-span-8 space-y-5">
        {/* Hand-rolled SVG Plant Schematic following the real simulator chain */}
        <section className="bg-card border-2 border-ink shadow-hard p-4 relative">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b-2 border-ink pb-2 mb-3">
            <div>
              <span className="masking-tape px-2 py-0.5 text-[10px] font-bold uppercase mr-2">
                SCHEMATIC SHEET 01
              </span>
              <h2 className="inline font-heading font-extrabold text-base uppercase">
                {analysis.name} — LIVE PROCESS PIPING &amp; TAPS
              </h2>
            </div>
            <div className="flex items-center gap-2 text-xs font-mono">
              <span className="border-2 border-ink bg-paper px-2 py-0.5 font-bold">
                TICK #{activeTick}
              </span>
              {activeTick >= analysis.crisis_start_tick ? (
                <RubberStamp text="POST-REGIME FAULT" variant="brick" size="xs" />
              ) : (
                <RubberStamp text="NOMINAL REGIME" variant="cobalt" size="xs" />
              )}
            </div>
          </div>

          {/* Dynamic SVG Schematic built directly from backend nodes */}
          <svg
            data-testid="plant-schematic-svg"
            viewBox="0 0 860 280"
            className="w-full h-auto bg-paper border-2 border-ink"
          >
            {/* Blueprint grid lines */}
            <defs>
              <pattern id="bp-grid" width="28" height="28" patternUnits="userSpaceOnUse">
                <path
                  d="M 28 0 L 0 0 0 28"
                  fill="none"
                  stroke={TOKENS.colors.ink}
                  strokeOpacity="0.09"
                  strokeWidth="1"
                />
              </pattern>
            </defs>
            <rect width="860" height="280" fill="url(#bp-grid)" />

            {/* Stage 1: Actionable Actuators Manifold */}
            <text x="24" y="24" className="font-mono text-[10px] font-bold" fill={TOKENS.colors.ink}>
              [STAGE 1: ACTUATOR MANIFOLD]
            </text>
            {actuators.slice(0, 3).map((act, idx) => {
              const y = 52 + idx * 74;
              const val = activeInterventions[act.id] ?? Number(activeRow[act.id] ?? act.current_value);
              const isSet = Object.prototype.hasOwnProperty.call(activeInterventions, act.id);
              return (
                <g key={act.id}>
                  {/* Pipe to core vessel */}
                  <path
                    d={`M 195 ${y + 22} L 300 ${135 + (idx - 1) * 28}`}
                    fill="none"
                    stroke={isSet ? TOKENS.colors.orange : TOKENS.colors.cobalt}
                    strokeWidth="4"
                  />
                  <rect
                    x="22"
                    y={y}
                    width="173"
                    height="46"
                    fill={isSet ? TOKENS.colors.orange : TOKENS.colors.card}
                    stroke={TOKENS.colors.ink}
                    strokeWidth="2.2"
                  />
                  <text x="30" y={y + 18} className="font-heading text-[11px] font-bold" fill={TOKENS.colors.ink}>
                    {act.label.slice(0, 19)}
                  </text>
                  <text x="30" y={y + 35} className="font-mono text-[11px] font-bold" fill={TOKENS.colors.ink}>
                    {val.toFixed(1)} {act.unit} {isSet ? '[DO]' : ''}
                  </text>
                </g>
              );
            })}

            {/* Stage 2: Core State Mediators & Feedback Loop */}
            <text x="305" y="24" className="font-mono text-[10px] font-bold" fill={TOKENS.colors.ink}>
              [STAGE 2: CORE PROCESS STATES]
            </text>
            {mediators.slice(0, 3).map((med, idx) => {
              const y = 50 + idx * 74;
              const val = Number(activeRow[med.id] ?? med.current_value);
              const isFeedback = med.discovered_role === 'feedback_compensator';
              return (
                <g key={med.id}>
                  {/* Pipe to Failure / Decoy */}
                  <path
                    d={
                      isFeedback
                        ? `M 395 ${y} C 395 ${y - 26}, 330 ${y - 26}, 330 ${Math.max(58, y - 48)}`
                        : `M 505 ${y + 22} L 648 92`
                    }
                    fill="none"
                    stroke={isFeedback ? TOKENS.colors.mustard : TOKENS.colors.cobalt}
                    strokeWidth="3.5"
                    strokeDasharray={isFeedback ? '6 4' : undefined}
                  />
                  <rect
                    x="300"
                    y={y}
                    width="205"
                    height="46"
                    fill={isFeedback ? TOKENS.colors.mustard : TOKENS.colors.card}
                    stroke={TOKENS.colors.ink}
                    strokeWidth="2.2"
                  />
                  <text x="310" y={y + 18} className="font-heading text-[11px] font-bold" fill={TOKENS.colors.ink}>
                    {med.label.slice(0, 22)}
                  </text>
                  <text x="310" y={y + 35} className="font-mono text-[11px] font-bold" fill={TOKENS.colors.ink}>
                    {val.toFixed(1)} {med.unit} {isFeedback ? '[LOOP L1]' : ''}
                  </text>
                </g>
              );
            })}

            {/* Stage 3 Top: Failure Chamber */}
            <text x="645" y="24" className="font-mono text-[10px] font-bold" fill={TOKENS.colors.ink}>
              [STAGE 3: OUTCOME &amp; DECOYS]
            </text>
            <rect
              x="648"
              y="52"
              width="190"
              height="76"
              fill={dialProb > 0.45 ? TOKENS.colors.brick : TOKENS.colors.card}
              stroke={TOKENS.colors.ink}
              strokeWidth="3"
            />
            <text
              x="660"
              y="76"
              className="font-heading text-xs font-extrabold uppercase"
              fill={dialProb > 0.45 ? TOKENS.colors.card : TOKENS.colors.ink}
            >
              {targetNode?.label || 'FAILURE HAZARD'}
            </text>
            <text
              x="660"
              y="108"
              className="font-mono text-2xl font-bold"
              fill={dialProb > 0.45 ? TOKENS.colors.card : TOKENS.colors.ink}
            >
              {shouldAbstain ? "CAN'T TELL" : `${(dialProb * 100).toFixed(1)}%`}
            </text>

            {/* Stage 3 Bottom: Correlated-Only Decoy / Confounder Tap */}
            {decoysAndExog.slice(0, 2).map((dec, idx) => {
              const y = 152 + idx * 58;
              const val = Number(activeRow[dec.id] ?? dec.current_value);
              return (
                <g key={dec.id}>
                  <path
                    d={`M 505 150 L 648 ${y + 22}`}
                    fill="none"
                    stroke={TOKENS.colors.brick}
                    strokeWidth="2.5"
                    strokeDasharray="5 4"
                  />
                  <rect
                    x="648"
                    y={y}
                    width="190"
                    height="46"
                    fill={TOKENS.colors.card}
                    stroke={TOKENS.colors.brick}
                    strokeWidth="2.2"
                  />
                  <text x="658" y={y + 18} className="font-heading text-[10px] font-bold" fill={TOKENS.colors.brick}>
                    {dec.discovered_role === 'epiphenomenon_symptom' ? 'DECOY: ' : 'EXOG: '}
                    {dec.label.slice(0, 18)}
                  </text>
                  <text x="658" y={y + 35} className="font-mono text-[11px] font-bold" fill={TOKENS.colors.ink}>
                    {val.toFixed(1)} {dec.unit} (0% DO EFFECT)
                  </text>
                </g>
              );
            })}
          </svg>

          {/* Time-Indexed Stream Transport Controls */}
          <div className="mt-3 pt-3 border-t-2 border-ink flex flex-wrap items-center gap-3">
            <button
              type="button"
              data-testid="floor-play-toggle"
              onClick={togglePlay}
              className="px-3 py-1.5 bg-orange hover:bg-mustard border-2 border-ink shadow-hardSm font-mono text-xs font-bold uppercase"
            >
              {isPlaying ? 'PAUSE [SPACE]' : 'PLAY STREAM [SPACE]'}
            </button>
            <div className="flex-1 min-w-[200px] flex items-center gap-2 font-mono text-xs">
              <span>SCRUB:</span>
              <input
                type="range"
                aria-label="Floor telemetry time scrubber"
                min={0}
                max={Math.max(0, windowRows.length - 1)}
                value={clampedIdx}
                onChange={(e) => setPlayheadIndex(Number(e.target.value))}
                className="w-full accent-orange cursor-pointer"
              />
              <span className="whitespace-nowrap font-bold">
                {clampedIdx + 1}/{windowRows.length}
              </span>
            </div>
            <button
              type="button"
              data-testid="floor-advance-live-btn"
              onClick={() => onStreamStep(4)}
              className="px-3 py-1.5 bg-card hover:bg-mustard border-2 border-ink shadow-hardSm font-mono text-xs font-bold uppercase"
            >
              +4 LIVE TICKS
            </button>
          </div>
        </section>

        {/* Live Gauges Per Signal */}
        <section>
          <div className="flex items-center justify-between mb-2">
            <h3 className="font-heading font-extrabold text-sm uppercase tracking-wider">
              PLANT TELEMETRY GAUGES ({observableSensors.length} SIGNALS)
            </h3>
            <span className="font-mono text-[11px]">
              SOLID COBALT = CAUSAL PATH // BRICK = DECOY SYMPTOM
            </span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
            {observableSensors.map((sensor) => {
              const history = windowRows
                .slice(0, clampedIdx + 1)
                .slice(-28)
                .map((r) => Number(r[sensor.id] ?? sensor.current_value));
              const liveVal = Number(activeRow[sensor.id] ?? sensor.current_value);
              return (
                <SignalGaugeCard
                  key={sensor.id}
                  node={sensor}
                  liveValue={liveVal}
                  historyValues={history}
                  isSabotaged={sabotage?.variable === sensor.id}
                />
              );
            })}
          </div>
        </section>

        {/* Sensor Sabotage Panel */}
        <section
          data-testid="sensor-sabotage-panel"
          className="bg-card border-2 border-ink shadow-hard p-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b-2 border-ink pb-2 mb-3">
            <div>
              <span className="bg-brick text-card border border-ink px-2 py-0.5 font-mono text-[10px] font-bold uppercase mr-2">
                FAULT INJECTION BENCH
              </span>
              <h3 className="inline font-heading font-extrabold text-sm uppercase">
                SENSOR SABOTAGE — RE-RUN DISCOVERY &amp; CONFIDENCE
              </h3>
            </div>
            {sabotage && (
              <button
                type="button"
                data-testid="sabotage-restore-btn"
                onClick={onRestoreTelemetry}
                className="px-3 py-1 bg-orange border-2 border-ink shadow-hardSm font-mono text-xs font-bold uppercase"
              >
                RESTORE CLEAN SENSOR
              </button>
            )}
          </div>

          {sabotage && (
            <div
              data-testid="sabotage-before-after"
              className="mb-3 p-3 bg-mustard border-2 border-ink font-mono text-xs grid grid-cols-1 sm:grid-cols-3 gap-2"
            >
              <div>
                <span className="block text-[10px] font-bold uppercase">SABOTAGED SIGNAL</span>
                <strong>
                  {sabotage.label} [{sabotage.mode.toUpperCase()}]
                </strong>
              </div>
              <div>
                <span className="block text-[10px] font-bold uppercase">GRAPH CONFIDENCE</span>
                <strong>
                  {(sabotage.beforeConfidence * 100).toFixed(0)}% →{' '}
                  {(sabotage.afterConfidence * 100).toFixed(0)}%
                </strong>
              </div>
              <div>
                <span className="block text-[10px] font-bold uppercase">BOOTSTRAP STABILITY</span>
                <strong>
                  {(sabotage.beforeStability * 100).toFixed(0)}% →{' '}
                  {(sabotage.afterStability * 100).toFixed(0)}% ({sabotage.beforeEdgeCount}→
                  {sabotage.afterEdgeCount} edges)
                </strong>
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
            {observableSensors.slice(0, 6).map((sensor) => (
              <div
                key={sensor.id}
                className="bg-paper border-2 border-ink p-2.5 flex items-center justify-between gap-2"
              >
                <span className="font-mono text-xs font-bold truncate" title={sensor.label}>
                  {sensor.label}
                </span>
                <div className="flex items-center gap-1 shrink-0">
                  <button
                    type="button"
                    disabled={isSabotaging}
                    data-testid={`sabotage-kill-${sensor.id}`}
                    onClick={() => onSabotageSensor(sensor.id, 'kill')}
                    className="px-2 py-1 bg-brick text-card border border-ink font-mono text-[10px] font-bold uppercase disabled:opacity-50"
                  >
                    KILL
                  </button>
                  <button
                    type="button"
                    disabled={isSabotaging}
                    data-testid={`sabotage-noise-${sensor.id}`}
                    onClick={() => onSabotageSensor(sensor.id, 'noise')}
                    className="px-2 py-1 bg-mustard text-ink border border-ink font-mono text-[10px] font-bold uppercase disabled:opacity-50"
                  >
                    +NOISE
                  </button>
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* RIGHT DESK (4 cols): Big Failure Dial + Actionable Physical Detent Knobs */}
      <aside className="xl:col-span-4 space-y-5">
        <FailureDial
          probability={dialProb}
          baselineProbability={simResult?.baseline_forecast_risk ?? analysis.current_failure_risk}
          ci90={dialCi}
          abstain={shouldAbstain}
          abstainReason="Sabotage severed observable causal parents"
        />

        <div className="bg-card border-2 border-ink shadow-hard p-4">
          <div className="flex items-center justify-between border-b-2 border-ink pb-2 mb-3">
            <div>
              <h3 className="font-heading font-extrabold text-sm uppercase">
                ACTIONABLE CONTROL KNOBS
              </h3>
              <p className="font-mono text-[10px]">
                {isSimulating
                  ? 'Calling /simulate-do...'
                  : lastWhatIfMs !== null
                  ? `Last /whatif RTT: ${lastWhatIfMs.toFixed(1)} ms`
                  : 'Drag or use Arrow keys'}
              </p>
            </div>
            <button
              type="button"
              data-testid="floor-reset-knobs"
              onClick={onResetKnobs}
              className="px-2.5 py-1 bg-paper hover:bg-mustard border-2 border-ink font-mono text-[10px] font-bold uppercase"
            >
              RESET [R]
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {actuators.map((act) => {
              const isClamped = Object.prototype.hasOwnProperty.call(
                activeInterventions,
                act.id
              );
              const val = isClamped ? activeInterventions[act.id] : act.current_value;
              return (
                <DetentKnob
                  key={act.id}
                  id={act.id}
                  label={act.label}
                  unit={act.unit}
                  value={val}
                  observedValue={act.current_value}
                  min={act.min_val}
                  max={act.max_val}
                  isClamped={isClamped}
                  soundEnabled={soundEnabled}
                  onChange={(nextVal) => onKnobChange(act.id, nextVal)}
                />
              );
            })}
          </div>

          <button
            type="button"
            data-testid="floor-open-challenge"
            onClick={onOpenPickYourFix}
            className="w-full mt-4 py-2.5 bg-orange hover:bg-mustard border-2 border-ink shadow-hardSm font-heading font-extrabold text-xs uppercase tracking-wider"
          >
            LAUNCH &quot;PICK YOUR FIX&quot; CHALLENGE →
          </button>
        </div>
      </aside>
    </div>
  );
};
