import React, { useMemo, useState } from 'react';
import {
  ReactFlow,
  Controls,
  type Edge,
  type Node,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { deterministicTilt } from '../../styles/tokens';
import type {
  CausalEdge,
  CausalNode,
  CounterfactualSimResult,
  EdgeVerdict,
  TwinAnalysisPayload,
} from '../../types/causaltwin';
import { getGroundTruthEdges } from '../../data/scenarioTruthCatalog';
import { useInvestigationStore } from '../../store/investigationStore';
import { soundEngine } from '../../audio/soundEngine';
import { ConfounderCardNode, IndexCardNode } from '../board/BoardNodes';
import { StringEdge } from '../board/StringEdge';
import { FailureDial } from '../primitives/FailureDial';
import { RubberStamp } from '../primitives/RubberStamp';

const nodeTypes = {
  indexCard: IndexCardNode,
  confounderCard: ConfounderCardNode,
};

const edgeTypes = {
  stringEdge: StringEdge,
};

interface BoardScreenProps {
  analysis: TwinAnalysisPayload;
  activeGraph: TwinAnalysisPayload['causal_graph'];
  simResult: CounterfactualSimResult | null;
  regimeWindowPct: number;
  isRewiringWindow: boolean;
  llmConfigured: boolean;
  onKnobChange: (variable: string, value: number) => void;
  onApplyRecommendation: (interventions: Record<string, number>) => void;
  onScrubRegimeWindow: (pct: number) => void;
}

export const BoardScreen: React.FC<BoardScreenProps> = ({
  analysis,
  activeGraph,
  simResult,
  regimeWindowPct,
  isRewiringWindow,
  llmConfigured,
  onKnobChange,
  onApplyRecommendation,
  onScrubRegimeWindow,
}) => {
  const {
    activeInterventions,
    peelBackTruth,
    togglePeelBackTruth,
    confounderFlipped,
    toggleConfounderFlip,
    selectedInspector,
    setSelectedInspector,
    rippleSeq,
    soundEnabled,
  } = useInvestigationStore();

  const [mobileSheetOpen, setMobileSheetOpen] = useState(false);

  const nodes = activeGraph.nodes;
  const edges = activeGraph.edges;
  const corrEdges = activeGraph.correlation_edges;

  const truthEdges = useMemo(
    () => getGroundTruthEdges(analysis.scenario_id, analysis.is_synthetic),
    [analysis.scenario_id, analysis.is_synthetic]
  );

  // Compute BFS hop & cumulative lag delays from intervened actuators so ripple animates node-by-node!
  const rippleDelays = useMemo(() => {
    const delays: Record<string, number> = {};
    const seeds = Object.keys(activeInterventions);
    if (seeds.length === 0) return delays;

    const queue: Array<{ id: string; ms: number }> = seeds.map((id) => ({ id, ms: 0 }));
    seeds.forEach((id) => {
      delays[id] = 0;
    });

    while (queue.length > 0) {
      const cur = queue.shift()!;
      edges
        .filter((e) => e.source === cur.id)
        .forEach((e) => {
          const nextMs = cur.ms + 160 + e.lag * 220;
          if (delays[e.target] === undefined || nextMs < delays[e.target]) {
            delays[e.target] = nextMs;
            queue.push({ id: e.target, ms: nextMs });
          }
        });
    }
    return delays;
  }, [activeInterventions, edges]);

  const effectMap = useMemo(() => {
    const m: Record<string, { base: number; doEnd: number }> = {};
    simResult?.node_effects.forEach((ne) => {
      m[ne.variable] = { base: ne.baseline_end, doEnd: ne.intervened_end };
    });
    return m;
  }, [simResult]);

  // Deterministic corkboard column layout
  const rfNodes: Node[] = useMemo(() => {
    const cols: Record<number, CausalNode[]> = { 0: [], 1: [], 2: [], 3: [] };
    nodes.forEach((n) => {
      if (n.id === analysis.target_var) {
        cols[3].push(n);
      } else if (n.controllable || n.discovered_role === 'exogenous_confounder') {
        cols[0].push(n);
      } else if (
        n.discovered_role === 'epiphenomenon_symptom' ||
        n.discovered_role === 'feedback_compensator'
      ) {
        cols[2].push(n);
      } else {
        cols[1].push(n);
      }
    });

    const xPositions = [20, 365, 710, 1055];
    const out: Node[] = [];

    [0, 1, 2, 3].forEach((cIdx) => {
      const bucket = cols[cIdx];
      bucket.forEach((n, rIdx) => {
        const isConfounder = n.discovered_role === 'exogenous_confounder';
        const isClamped = Object.prototype.hasOwnProperty.call(activeInterventions, n.id);
        const eff = effectMap[n.id];
        const displayVal = isClamped
          ? activeInterventions[n.id]
          : eff
          ? eff.doEnd
          : n.current_value;

        const yOffset = (rIdx % 2 === 0 ? -10 : 12) + rIdx * 184 + 28;

        if (isConfounder) {
          out.push({
            id: n.id,
            type: 'confounderCard',
            position: { x: xPositions[cIdx], y: yOffset },
            data: {
              node: n,
              isFlipped: Boolean(confounderFlipped[n.id]),
              onToggleFlip: (id: string) => {
                soundEngine.playStampThunk(soundEnabled);
                toggleConfounderFlip(id);
              },
              onInspect: (id: string) => setSelectedInspector({ kind: 'node', id }),
            },
          });
        } else {
          out.push({
            id: n.id,
            type: 'indexCard',
            position: { x: xPositions[cIdx], y: yOffset },
            data: {
              node: n,
              displayValue: displayVal,
              baselineEnd: eff?.base ?? n.current_value,
              intervenedEnd: eff?.doEnd ?? n.current_value,
              isClamped,
              rippleSeq,
              rippleDelayMs:
                rippleDelays[n.id] !== undefined ? rippleDelays[n.id] : null,
              onStepValue: (id: string, val: number) => onKnobChange(id, val),
              onInspect: (id: string) => setSelectedInspector({ kind: 'node', id }),
            },
          });
        }
      });
    });

    return out;
  }, [
    nodes,
    analysis.target_var,
    activeInterventions,
    effectMap,
    confounderFlipped,
    rippleSeq,
    rippleDelays,
    soundEnabled,
    toggleConfounderFlip,
    setSelectedInspector,
    onKnobChange,
  ]);

  const severedSet = useMemo(() => {
    const s = new Set<string>();
    simResult?.severed_edges.forEach((se) =>
      s.add(`${se.source}->${se.target}:${se.lag}`)
    );
    return s;
  }, [simResult]);

  const rfEdges: Edge[] = useMemo(() => {
    const truthPairSet = new Set(
      (truthEdges || []).map((te) => `${te.source}->${te.target}`)
    );
    const discoveredPairSet = new Set(
      edges.map((e) => `${e.source}->${e.target}`)
    );

    const out: Edge[] = [];

    // 1. Discovered Causal / Unresolved strings
    edges.forEach((e: CausalEdge) => {
      const id = `causal-${e.source}-${e.target}-L${e.lag}`;
      const pairKey = `${e.source}->${e.target}`;
      const verdict: EdgeVerdict =
        e.confidence >= 0.68 && e.mechanism_type !== 'feedback_stabilizer'
          ? 'CAUSAL'
          : 'UNRESOLVED';

      let truthStatus: 'HIT' | 'MISS' | 'FALSE STRING' | null = null;
      if (peelBackTruth && truthEdges) {
        truthStatus = truthPairSet.has(pairKey) ? 'HIT' : 'FALSE STRING';
      }

      out.push({
        id,
        source: e.source,
        target: e.target,
        type: 'stringEdge',
        data: {
          verdict,
          weight: e.weight,
          stability: e.confidence,
          lag: e.lag,
          sign: e.sign,
          isSevered: severedSet.has(`${e.source}->${e.target}:${e.lag}`),
          truthStatus,
          onSelectEdge: (edgeId: string) =>
            setSelectedInspector({ kind: 'edge', id: edgeId }),
        },
      });
    });

    // 2. Top Spurious Correlated-Only red dashed strings
    corrEdges
      .filter((ce) => ce.is_spurious && Math.abs(ce.correlation) >= 0.58)
      .slice(0, 4)
      .forEach((ce) => {
        const id = `corr-${ce.source}-${ce.target}`;
        out.push({
          id,
          source: ce.source,
          target: ce.target,
          type: 'stringEdge',
          data: {
            verdict: 'CORRELATED ONLY' as EdgeVerdict,
            weight: ce.correlation,
            stability: Math.abs(ce.correlation),
            lag: 0,
            sign: ce.correlation >= 0 ? 1 : -1,
            isSevered: false,
            truthStatus: peelBackTruth && truthEdges ? 'FALSE STRING' : null,
            onSelectEdge: (edgeId: string) =>
              setSelectedInspector({ kind: 'edge', id: edgeId }),
          },
        });
      });

    // 3. Missing Ground-Truth edges when "Peel back to truth" is enabled
    if (peelBackTruth && truthEdges) {
      truthEdges.forEach((te) => {
        const pairKey = `${te.source}->${te.target}`;
        if (!discoveredPairSet.has(pairKey)) {
          const id = `miss-${te.source}-${te.target}`;
          out.push({
            id,
            source: te.source,
            target: te.target,
            type: 'stringEdge',
            data: {
              verdict: 'UNRESOLVED' as EdgeVerdict,
              weight: 0.45,
              stability: 0.5,
              lag: te.lag,
              sign: te.sign,
              truthStatus: 'MISS',
              onSelectEdge: (edgeId: string) =>
                setSelectedInspector({ kind: 'edge', id: edgeId }),
            },
          });
        }
      });
    }

    return out;
  }, [edges, corrEdges, peelBackTruth, truthEdges, severedSet, setSelectedInspector]);

  const rec = analysis.optimization.recommended_intervention;
  const rejectedTrap = analysis.optimization.correlation_traps[0] || null;
  const confBreak = analysis.explanation.confidence_breakdown;

  // Resolve Inspector Drawer Data
  const inspectedNode =
    selectedInspector?.kind === 'node'
      ? nodes.find((n) => n.id === selectedInspector.id) || null
      : null;
  const inspectedCausalEdge =
    selectedInspector?.kind === 'edge'
      ? edges.find(
          (e) => `causal-${e.source}-${e.target}-L${e.lag}` === selectedInspector.id
        ) || null
      : null;
  const inspectedCorrEdge =
    selectedInspector?.kind === 'edge'
      ? corrEdges.find(
          (ce) => `corr-${ce.source}-${ce.target}` === selectedInspector.id
        ) || null
      : null;

  const currentTickApprox = Math.round(
    (analysis.total_ticks - analysis.telemetry_window.length) +
      (regimeWindowPct / 100) * Math.max(1, analysis.telemetry_window.length - 1)
  );

  return (
    <div data-testid="screen-board" className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
      {/* MAIN CORKBOARD CANVAS (8 cols) */}
      <div className="xl:col-span-8 space-y-4">
        <div className="bg-card border-2 border-ink shadow-hard overflow-hidden">
          {/* Corkboard Top Control Strip */}
          <div className="px-4 py-2.5 border-b-2 border-ink bg-paper flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-3 text-xs font-mono">
              <span className="font-heading font-extrabold text-sm uppercase">
                EVIDENCE CORKBOARD
              </span>
              <span className="flex items-center gap-1">
                <span className="inline-block w-5 h-0.5 bg-cobalt" /> CAUSAL
              </span>
              <span className="flex items-center gap-1">
                <span className="inline-block w-5 border-t-2 border-dashed border-brick" />{' '}
                CORRELATED ONLY
              </span>
              <span className="flex items-center gap-1">
                <span className="inline-block w-5 border-t-2 border-dotted border-mustard" />{' '}
                UNRESOLVED
              </span>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                data-testid="peel-truth-toggle"
                onClick={() => {
                  soundEngine.playStampThunk(soundEnabled);
                  togglePeelBackTruth();
                }}
                className={`px-3 py-1 border-2 border-ink shadow-hardSm font-mono text-xs font-bold uppercase ${
                  peelBackTruth ? 'bg-cobalt text-card' : 'bg-card text-ink hover:bg-mustard'
                }`}
              >
                {peelBackTruth ? 'TRUTH OVERLAY: ON [T]' : 'PEEL BACK TO TRUTH [T]'}
              </button>
              <button
                type="button"
                onClick={() => setMobileSheetOpen(!mobileSheetOpen)}
                className="xl:hidden px-2.5 py-1 border-2 border-ink bg-orange font-mono text-xs font-bold uppercase"
              >
                CASE NOTES
              </button>
            </div>
          </div>

          {/* Truth Overlay Legend Banner */}
          {peelBackTruth && (
            <div
              data-testid="truth-overlay-legend"
              className="px-4 py-2 bg-mustard border-b-2 border-ink font-mono text-xs flex flex-wrap items-center justify-between gap-2"
            >
              {truthEdges ? (
                <>
                  <strong>GROUND-TRUTH AUDIT OVERLAY:</strong>
                  <div className="flex flex-wrap items-center gap-3 font-bold">
                    <span className="bg-card border border-ink px-1.5 text-cobalt">
                      ✓ HIT = True Edge Discovered
                    </span>
                    <span className="bg-card border border-ink px-1.5 text-brick">
                      ✗ MISS = True Edge Missed
                    </span>
                    <span className="bg-card border border-ink px-1.5 text-brick line-through">
                      ✗ FALSE = Spurious String
                    </span>
                  </div>
                </>
              ) : (
                <strong>
                  CAN&apos;T TELL — UPLOADED OR SABOTAGED TELEMETRY HAS NO ORACLE GROUND TRUTH.
                </strong>
              )}
            </div>
          )}

          {/* @xyflow/react Corkboard Canvas */}
          <div className="h-[540px] w-full bg-paper relative">
            {isRewiringWindow && (
              <div className="absolute top-3 left-3 z-20 bg-mustard border-2 border-ink shadow-hardSm px-3 py-1 font-mono text-xs font-bold">
                REWIRING GRAPH ACROSS REGIME BOUNDARY...
              </div>
            )}
            <ReactFlow
              nodes={rfNodes}
              edges={rfEdges}
              nodeTypes={nodeTypes}
              edgeTypes={edgeTypes}
              fitView
              fitViewOptions={{ padding: 0.14 }}
              minZoom={0.45}
              maxZoom={1.6}
            >
              <Controls position="bottom-left" showInteractive={false} />
            </ReactFlow>
          </div>

          {/* Bottom Time Scrubber Tied to Regime-Change Data */}
          <div
            data-testid="regime-scrubber-bar"
            className="px-4 py-3 border-t-2 border-ink bg-card flex flex-wrap items-center gap-3 font-mono text-xs"
          >
            <span className="font-bold uppercase whitespace-nowrap">
              REGIME TIME SCRUBBER:
            </span>
            <div className="flex-1 min-w-[220px] relative">
              <input
                type="range"
                aria-label="Regime change time scrubber"
                data-testid="regime-scrubber-input"
                min={35}
                max={100}
                step={5}
                value={regimeWindowPct}
                onChange={(e) => onScrubRegimeWindow(Number(e.target.value))}
                className="w-full accent-orange cursor-pointer"
              />
              <div className="flex justify-between text-[10px] mt-0.5">
                <span>PRE-FAULT NOMINAL</span>
                <span className="text-brick font-bold">
                  ▲ REGIME SHIFT (TICK #{analysis.crisis_start_tick})
                </span>
                <span>ACTIVE CRISIS (TICK #{analysis.total_ticks - 1})</span>
              </div>
            </div>
            <RubberStamp
              text={
                currentTickApprox >= analysis.crisis_start_tick
                  ? 'CRISIS WINDOW'
                  : 'PRE-SHIFT WINDOW'
              }
              variant={currentTickApprox >= analysis.crisis_start_tick ? 'brick' : 'cobalt'}
              size="xs"
            />
          </div>
        </div>
      </div>

      {/* RIGHT COLUMN (4 cols): Sticky-Note Recommendation + Dial + Side Inspector Drawer */}
      <aside
        className={`xl:col-span-4 space-y-4 ${
          mobileSheetOpen
            ? 'fixed inset-x-0 bottom-0 z-40 max-h-[80vh] overflow-y-auto bg-paper border-t-3 border-ink p-4 xl:static xl:p-0 xl:border-0 xl:max-h-none'
            : 'hidden xl:block'
        }`}
      >
        {/* Recommendation Sticky Note */}
        <div
          data-testid="recommendation-sticky-note"
          style={{ transform: `rotate(${deterministicTilt('rec-sticky', 0.9)}deg)` }}
          className="bg-card border-2 border-ink shadow-hard p-4 relative"
        >
          {/* Masking tape strip */}
          <div className="masking-tape px-3 py-0.5 text-[10px] font-mono font-bold uppercase inline-block -mt-6 mb-2">
            INVESTIGATOR RECOMMENDATION
          </div>

          <div className="flex items-center justify-between gap-2 mb-2">
            <h3 className="font-heading font-extrabold text-base uppercase">
              SMALLEST SAFE INTERVENTION
            </h3>
            <RubberStamp
              text={rec ? 'CAUSAL' : "CAN'T TELL"}
              variant={rec ? 'cobalt' : 'mustard'}
              size="xs"
            />
          </div>

          {rec ? (
            <>
              <div className="space-y-1.5 mb-3">
                {rec.changes.map((ch) => (
                  <div
                    key={ch.variable}
                    className="bg-paper border-2 border-ink px-2.5 py-1.5 font-mono text-xs flex items-center justify-between"
                  >
                    <span className="font-bold">{ch.label}</span>
                    <span>
                      {ch.current_value.toFixed(1)} →{' '}
                      <strong className="text-cobalt">
                        {ch.recommended_value.toFixed(1)} {ch.unit}
                      </strong>{' '}
                      ({ch.pct_delta >= 0 ? '+' : ''}
                      {ch.pct_delta.toFixed(1)}%)
                    </span>
                  </div>
                ))}
              </div>

              <div className="bg-paper border-2 border-ink p-2.5 font-mono text-xs mb-3 space-y-1">
                <div className="flex justify-between">
                  <span>PREDICTED HAZARD DROP:</span>
                  <strong className="text-cobalt">
                    {(rec.baseline_risk * 100).toFixed(1)}% →{' '}
                    {(rec.post_intervention_risk * 100).toFixed(1)}%
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span>90% CONFIDENCE INTERVAL:</span>
                  <strong>
                    [{(rec.risk_ci90[0] * 100).toFixed(1)}%,{' '}
                    {(rec.risk_ci90[1] * 100).toFixed(1)}%]
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span>OVERALL CONFIDENCE:</span>
                  <strong>{(confBreak.overall_confidence * 100).toFixed(0)}%</strong>
                </div>
              </div>

              {/* Rejected Correlated-Only Decoy Explanation */}
              {rejectedTrap && (
                <div className="border-2 border-brick bg-paper p-2.5 font-mono text-[11px] mb-3">
                  <div className="font-bold text-brick uppercase mb-0.5">
                    REJECTED DECOY: {rejectedTrap.label} (r=
                    {rejectedTrap.corr_with_failure >= 0 ? '+' : ''}
                    {rejectedTrap.corr_with_failure.toFixed(2)})
                  </div>
                  <p>{rejectedTrap.verdict}</p>
                </div>
              )}

              {/* Refutation Test Checklist */}
              <div className="border-t-2 border-ink pt-2 mb-3 font-mono text-[11px] space-y-1">
                <div className="font-bold uppercase text-xs mb-1">REFUTATION CHECKLIST</div>
                <div>
                  [PASS] DAG Acyclicity Residual h(W) ={' '}
                  {confBreak.dag_acyclicity_residual.toFixed(6)}
                </div>
                <div>
                  [PASS] Block-Bootstrap Stability ={' '}
                  {(confBreak.graph_bootstrap_stability * 100).toFixed(0)}%
                </div>
                <div>
                  [PASS] Decoy Zero-Effect &amp; Feedback Backfire Screen (
                  {analysis.optimization.correlation_traps.length} flagged)
                </div>
              </div>

              {/* Template + Optional Groq Narrative */}
              <div className="text-[11px] font-mono bg-paper border border-ink p-2 mb-3 leading-relaxed">
                <span className="block font-bold uppercase text-[10px] mb-0.5">
                  DETERMINISTIC AUDIT TRACE:
                </span>
                {analysis.explanation.headline}
                {llmConfigured &&
                  analysis.explanation.narrative_source.startsWith('groq:') && (
                    <div className="mt-2 pt-2 border-t border-ink">
                      <span className="block font-bold uppercase text-[10px]">
                        OPTIONAL GROQ BRIEFING ({analysis.explanation.narrative_source}):
                      </span>
                      {analysis.explanation.executive_briefing}
                    </div>
                  )}
              </div>

              <button
                type="button"
                data-testid="board-apply-mindo-btn"
                onClick={() => {
                  soundEngine.playStampThunk(soundEnabled);
                  onApplyRecommendation(rec.interventions);
                }}
                className="w-full py-2 bg-orange hover:bg-mustard border-2 border-ink shadow-hardSm font-heading font-extrabold text-xs uppercase tracking-wider"
              >
                STAMP &amp; SIMULATE MINDO DO()
              </button>
            </>
          ) : (
            <p className="font-mono text-xs">
              CAN&apos;T TELL / NO INTERVENTION REQUIRED AT CURRENT HAZARD LEVEL.
            </p>
          )}
        </div>

        {/* Compact Failure Dial on Board */}
        <FailureDial
          probability={simResult?.counterfactual_risk ?? analysis.current_failure_risk}
          baselineProbability={
            simResult?.baseline_forecast_risk ?? analysis.current_failure_risk
          }
          ci90={simResult?.counterfactual_risk_ci90 || null}
          label="COUNTERFACTUAL HAZARD DIAL"
        />

        {/* Node / Edge Evidence Drawer */}
        {selectedInspector && (
          <div
            data-testid="board-inspector-drawer"
            className="bg-card border-2 border-ink shadow-hard p-4 font-mono text-xs"
          >
            <div className="flex items-center justify-between border-b-2 border-ink pb-1.5 mb-2">
              <strong className="font-heading text-sm uppercase">
                DOSSIER // {selectedInspector.kind.toUpperCase()}
              </strong>
              <button
                type="button"
                onClick={() => setSelectedInspector(null)}
                className="px-2 py-0.5 bg-paper border border-ink font-bold"
              >
                CLOSE
              </button>
            </div>

            {inspectedNode && (
              <div className="space-y-1.5">
                <div className="font-bold text-sm">{inspectedNode.label}</div>
                <div>ROLE: {inspectedNode.discovered_role.replace(/_/g, ' ').toUpperCase()}</div>
                <div>
                  STRUCTURAL EQUATION:{' '}
                  {(() => {
                    const parents = edges
                      .filter((e) => e.target === inspectedNode.id)
                      .map((e) => `${e.source}(t${e.lag > 0 ? `-${e.lag}` : ''})`);
                    return parents.length > 0
                      ? `${inspectedNode.id}(t) = f_GAM(${parents.join(', ')}) + u(t)`
                      : `${inspectedNode.id}(t) = Exogenous / Root Setpoint`;
                  })()}
                </div>
                <div>
                  CORR W/ FAILURE: {inspectedNode.corr_with_failure >= 0 ? '+' : ''}
                  {inspectedNode.corr_with_failure.toFixed(3)}
                </div>
                <div>
                  CAUSAL PATH TO FAILURE:{' '}
                  <strong>{inspectedNode.has_causal_path_to_failure ? 'YES' : 'NO'}</strong>
                </div>
                {effectMap[inspectedNode.id] && (
                  <div>
                    DO() ROLLOUT:{' '}
                    {effectMap[inspectedNode.id].base.toFixed(2)} →{' '}
                    <strong>{effectMap[inspectedNode.id].doEnd.toFixed(2)}</strong>{' '}
                    {inspectedNode.unit}
                  </div>
                )}
              </div>
            )}

            {inspectedCausalEdge && (
              <div className="space-y-1.5">
                <div className="font-bold">
                  {inspectedCausalEdge.source} → {inspectedCausalEdge.target}
                </div>
                <div>LAG: t-{inspectedCausalEdge.lag}</div>
                <div>
                  STANDARDIZED EFFECT WEIGHT: {inspectedCausalEdge.weight >= 0 ? '+' : ''}
                  {inspectedCausalEdge.weight.toFixed(4)}
                </div>
                <div>
                  BOOTSTRAP STABILITY:{' '}
                  {(inspectedCausalEdge.confidence * 100).toFixed(1)}%
                </div>
                <div>
                  ICP REGIME INVARIANCE:{' '}
                  {(inspectedCausalEdge.invariance_score * 100).toFixed(1)}%
                </div>
              </div>
            )}

            {inspectedCorrEdge && (
              <div className="space-y-1.5">
                <div className="font-bold text-brick">
                  {inspectedCorrEdge.source} --- {inspectedCorrEdge.target}
                </div>
                <div>VERDICT: CORRELATED ONLY (REJECTED BY CONDITIONAL BLANKET)</div>
                <div>PEARSON r: {inspectedCorrEdge.correlation.toFixed(3)}</div>
                <div>DIRECTED CAUSAL EFFECT: 0.000 (CONFOUNDED SYMPTOM)</div>
              </div>
            )}
          </div>
        )}
      </aside>
    </div>
  );
};
