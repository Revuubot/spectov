import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import {
  apiClient,
  serializeTelemetrySliceToCsv,
} from './api/client';
import type {
  CounterfactualSimResult,
  TwinAnalysisPayload,
} from './types/causaltwin';
import { useInvestigationStore } from './store/investigationStore';
import { CaseFolderHeader } from './components/CaseFolderHeader';
import {
  BoardStatusCard,
  GuidedTourModal,
  ShortcutSheetModal,
} from './components/Overlays';
import { FloorScreen } from './components/screens/FloorScreen';
import { BoardScreen } from './components/screens/BoardScreen';
import { ScoreboardScreen } from './components/screens/ScoreboardScreen';

export const App: React.FC = () => {
  const queryClient = useQueryClient();
  const {
    activeScreen,
    setActiveScreen,
    scenarioId,
    setScenarioId,
    activeInterventions,
    setInterventionValue,
    replaceInterventions,
    clearInterventions,
    setPlayheadIndex,
    isPlaying,
    togglePlay,
    togglePeelBackTruth,
    setPeelBackTruth,
    setSabotage,
    recordWhatIfLatency,
    tourSeen,
    setTourOpen,
    setDemoState,
  } = useInvestigationStore();

  const [overrideAnalysis, setOverrideAnalysis] =
    useState<TwinAnalysisPayload | null>(null);
  const [windowedGraph, setWindowedGraph] =
    useState<TwinAnalysisPayload['causal_graph'] | null>(null);
  const [regimeWindowPct, setRegimeWindowPct] = useState<number>(100);
  const [isRewiringWindow, setIsRewiringWindow] = useState(false);
  const [simResult, setSimResult] = useState<CounterfactualSimResult | null>(null);
  const [isSimulating, setIsSimulating] = useState(false);
  const [isSabotaging, setIsSabotaging] = useState(false);
  const [transientError, setTransientError] = useState<string | null>(null);

  const whatIfAbortRef = useRef<AbortController | null>(null);
  const whatIfTimerRef = useRef<number | null>(null);
  const demoCancelRef = useRef<boolean>(false);

  // Health + Scenarios + Primary Analysis via TanStack Query
  const healthQuery = useQuery({
    queryKey: ['health'],
    queryFn: ({ signal }) => apiClient.getHealth(signal),
    retry: 2,
  });

  const scenariosQuery = useQuery({
    queryKey: ['scenarios'],
    queryFn: ({ signal }) => apiClient.listScenarios(signal),
    retry: 2,
  });

  const analysisQuery = useQuery({
    queryKey: ['analysis', scenarioId],
    queryFn: ({ signal }) => apiClient.analyzeScenario(scenarioId, false, 20, signal),
    retry: 2,
  });

  const benchmarkQuery = useQuery({
    queryKey: ['benchmarks'],
    queryFn: ({ signal }) => apiClient.getBenchmarks(false, signal),
    retry: 1,
  });

  const activeAnalysis: TwinAnalysisPayload | null =
    overrideAnalysis || analysisQuery.data || null;

  // Sync default counterfactual & playhead whenever fresh scenario analysis arrives
  useEffect(() => {
    if (!analysisQuery.data) return;
    setOverrideAnalysis(null);
    setWindowedGraph(null);
    setRegimeWindowPct(100);
    setSimResult(analysisQuery.data.default_counterfactual);
    setPlayheadIndex(Math.max(0, analysisQuery.data.telemetry_window.length - 1));
  }, [analysisQuery.data, setPlayheadIndex]);

  // First-run 4-step tour auto-open once on fresh browser profile
  useEffect(() => {
    if (!tourSeen && analysisQuery.data) {
      setTourOpen(true);
    }
  }, [tourSeen, analysisQuery.data, setTourOpen]);

  // Live Playhead Ticker when stream playback is enabled
  useEffect(() => {
    if (!isPlaying || !activeAnalysis) return;
    const maxLen = activeAnalysis.telemetry_window.length;
    const timer = window.setInterval(() => {
      setPlayheadIndex((prev) => (prev + 1 >= maxLen ? 0 : prev + 1));
    }, 350);
    return () => window.clearInterval(timer);
  }, [isPlaying, activeAnalysis, setPlayheadIndex]);

  // Debounced /whatif simulation with in-flight request cancellation!
  const scheduleWhatIf = useCallback(
    (targetScenarioId: string, nextInterventions: Record<string, number>) => {
      if (whatIfTimerRef.current) {
        window.clearTimeout(whatIfTimerRef.current);
      }
      if (whatIfAbortRef.current) {
        whatIfAbortRef.current.abort();
      }

      whatIfTimerRef.current = window.setTimeout(async () => {
        const controller = new AbortController();
        whatIfAbortRef.current = controller;
        setIsSimulating(true);
        setTransientError(null);
        try {
          const { result, latencyMs } = await apiClient.simulateDoTimed(
            targetScenarioId,
            nextInterventions,
            20,
            controller.signal
          );
          setSimResult(result);
          recordWhatIfLatency(latencyMs);
        } catch (err) {
          if ((err as Error).name !== 'AbortError') {
            setTransientError((err as Error).message);
          }
        } finally {
          if (whatIfAbortRef.current === controller) {
            setIsSimulating(false);
          }
        }
      }, 65);
    },
    [recordWhatIfLatency]
  );

  const handleKnobChange = useCallback(
    (variable: string, value: number) => {
      if (!activeAnalysis) return;
      const next = { ...activeInterventions, [variable]: value };
      setInterventionValue(variable, value);
      scheduleWhatIf(activeAnalysis.scenario_id, next);
    },
    [activeAnalysis, activeInterventions, setInterventionValue, scheduleWhatIf]
  );

  const handleApplyRecommendation = useCallback(
    (interventions: Record<string, number>) => {
      if (!activeAnalysis) return;
      replaceInterventions(interventions);
      scheduleWhatIf(activeAnalysis.scenario_id, interventions);
    },
    [activeAnalysis, replaceInterventions, scheduleWhatIf]
  );

  const handleResetCase = useCallback(async () => {
    setTransientError(null);
    clearInterventions();
    setSabotage(null);
    setOverrideAnalysis(null);
    setWindowedGraph(null);
    setRegimeWindowPct(100);
    try {
      const fresh = await apiClient.analyzeScenario(scenarioId, true);
      queryClient.setQueryData(['analysis', scenarioId], fresh);
      setSimResult(fresh.default_counterfactual);
    } catch (err) {
      setTransientError((err as Error).message);
    }
  }, [scenarioId, clearInterventions, setSabotage, queryClient]);

  const handleStreamStep = useCallback(
    async (nTicks: number) => {
      if (!activeAnalysis) return;
      setTransientError(null);
      try {
        const updated = await apiClient.streamStep(
          scenarioId,
          nTicks,
          Object.keys(activeInterventions).length > 0
            ? activeInterventions
            : undefined
        );
        setOverrideAnalysis(updated);
        setSimResult(updated.default_counterfactual);
        setPlayheadIndex(Math.max(0, updated.telemetry_window.length - 1));
      } catch (err) {
        setTransientError((err as Error).message);
      }
    },
    [activeAnalysis, scenarioId, activeInterventions, setPlayheadIndex]
  );

  // Sensor Sabotage -> Real backend /ingest-custom re-discovery!
  const handleSabotageSensor = useCallback(
    async (variable: string, mode: 'kill' | 'noise') => {
      const base = analysisQuery.data;
      if (!base) return;
      setIsSabotaging(true);
      setTransientError(null);
      try {
        const csv = serializeTelemetrySliceToCsv({
          rows: base.telemetry_window,
          nodes: base.causal_graph.nodes,
          sabotage: { variable, mode },
        });
        const ctrlVars = base.causal_graph.nodes
          .filter((n) => n.controllable)
          .map((n) => n.id);
        const sabotagedPayload = await apiClient.ingestCustomCsv({
          csv_text: csv,
          name: `${base.name} [SABOTAGED]`,
          domain: base.domain,
          target_var: base.target_var,
          controllable_vars: ctrlVars,
        });

        const sensorNode = base.causal_graph.nodes.find((n) => n.id === variable);
        setSabotage({
          originScenarioId: scenarioId,
          variable,
          label: sensorNode?.label || variable,
          mode,
          beforeStability: base.causal_graph.structural_stability,
          beforeConfidence: base.explanation.confidence_breakdown.overall_confidence,
          beforeEdgeCount: base.causal_graph.edges.length,
          afterStability: sabotagedPayload.causal_graph.structural_stability,
          afterConfidence:
            sabotagedPayload.explanation.confidence_breakdown.overall_confidence,
          afterEdgeCount: sabotagedPayload.causal_graph.edges.length,
        });
        setOverrideAnalysis(sabotagedPayload);
        setSimResult(sabotagedPayload.default_counterfactual);
      } catch (err) {
        setTransientError((err as Error).message);
      } finally {
        setIsSabotaging(false);
      }
    },
    [analysisQuery.data, scenarioId, setSabotage]
  );

  // Time Scrubber Across Regime Boundary -> Real windowed backend discovery!
  const handleScrubRegimeWindow = useCallback(
    async (pct: number) => {
      setRegimeWindowPct(pct);
      const base = analysisQuery.data;
      if (!base) return;
      if (pct >= 95) {
        setWindowedGraph(null);
        return;
      }
      const totalRows = base.telemetry_window.length;
      const endRow = Math.max(34, Math.round((pct / 100) * totalRows));
      const sliceRows = base.telemetry_window.slice(0, endRow);
      if (sliceRows.length < 32) return;

      setIsRewiringWindow(true);
      try {
        const csv = serializeTelemetrySliceToCsv({
          rows: sliceRows,
          nodes: base.causal_graph.nodes,
        });
        const ctrlVars = base.causal_graph.nodes
          .filter((n) => n.controllable)
          .map((n) => n.id);
        const windowed = await queryClient.fetchQuery({
          queryKey: ['regime-window', scenarioId, Math.round(pct / 10)],
          queryFn: ({ signal }) =>
            apiClient.ingestCustomCsv(
              {
                csv_text: csv,
                name: `${base.name} [T<=${endRow}]`,
                domain: base.domain,
                target_var: base.target_var,
                controllable_vars: ctrlVars,
              },
              signal
            ),
          staleTime: 60_000,
        });
        setWindowedGraph(windowed.causal_graph);
      } catch (err) {
        if ((err as Error).name !== 'AbortError') {
          setTransientError((err as Error).message);
        }
      } finally {
        setIsRewiringWindow(false);
      }
    },
    [analysisQuery.data, scenarioId, queryClient]
  );

  // Scripted Real-Endpoint Demo Mode
  const startDemoMode = useCallback(async () => {
    demoCancelRef.current = false;
    const sleep = (ms: number) =>
      new Promise<void>((resolve) => window.setTimeout(resolve, ms));

    try {
      setDemoState({
        active: true,
        stepIndex: 1,
        totalSteps: 5,
        caption: 'Resetting 300mm Plasma Etch Chamber to active thermal runaway crisis...',
      });
      setActiveScreen('floor');
      setScenarioId('plasma-etch-chamber');
      const fresh = await apiClient.analyzeScenario('plasma-etch-chamber', true);
      queryClient.setQueryData(['analysis', 'plasma-etch-chamber'], fresh);
      setOverrideAnalysis(null);
      setSimResult(fresh.default_counterfactual);
      if (demoCancelRef.current) return;
      await sleep(1600);

      setDemoState({
        active: true,
        stepIndex: 2,
        totalSteps: 5,
        caption: 'Opening The Board: Baseline GBDT chases correlated decoy; testing decoy via /simulate-do -> 0.0% drop!',
      });
      setActiveScreen('board');
      const trap = fresh.optimization.correlation_traps.find(
        (t) => t.trap_type === 'epiphenomenon_symptom'
      );
      if (trap) {
        const decoyDo = { [trap.variable]: trap.tested_do_value };
        replaceInterventions(decoyDo);
        const decoyRes = await apiClient.simulateDoTimed(
          'plasma-etch-chamber',
          decoyDo
        );
        setSimResult(decoyRes.result);
        recordWhatIfLatency(decoyRes.latencyMs);
      }
      if (demoCancelRef.current) return;
      await sleep(1800);

      setDemoState({
        active: true,
        stepIndex: 3,
        totalSteps: 5,
        caption: 'Peeling back to truth & applying CausalTwin MinDo minimal intervention...',
      });
      setPeelBackTruth(true);
      const rec = fresh.optimization.recommended_intervention;
      if (rec) {
        replaceInterventions(rec.interventions);
        const optRes = await apiClient.simulateDoTimed(
          'plasma-etch-chamber',
          rec.interventions
        );
        setSimResult(optRes.result);
        recordWhatIfLatency(optRes.latencyMs);
      }
      if (demoCancelRef.current) return;
      await sleep(1800);

      setDemoState({
        active: true,
        stepIndex: 4,
        totalSteps: 5,
        caption: 'Executing MinDo intervention in the live plant simulator (+8 ticks)...',
      });
      if (rec) {
        const realized = await apiClient.streamStep(
          'plasma-etch-chamber',
          8,
          rec.interventions
        );
        setOverrideAnalysis(realized);
        setSimResult(realized.default_counterfactual);
      }
      if (demoCancelRef.current) return;
      await sleep(1600);

      setDemoState({
        active: true,
        stepIndex: 5,
        totalSteps: 5,
        caption: 'Reviewing official 12-episode oracle evaluation on Scoreboard.',
      });
      setActiveScreen('scoreboard');
      await sleep(1800);
    } catch (err) {
      setTransientError((err as Error).message);
    } finally {
      setDemoState(null);
    }
  }, [
    queryClient,
    recordWhatIfLatency,
    replaceInterventions,
    setActiveScreen,
    setDemoState,
    setPeelBackTruth,
    setScenarioId,
  ]);

  const stopDemoMode = useCallback(() => {
    demoCancelRef.current = true;
    setDemoState(null);
  }, [setDemoState]);

  // Global Keyboard Shortcuts (Space, T, R, 1/2/3, ?)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'select' || tag === 'textarea') return;

      if (e.key === '1') setActiveScreen('floor');
      else if (e.key === '2') setActiveScreen('board');
      else if (e.key === '3') setActiveScreen('scoreboard');
      else if (e.key === ' ') {
        e.preventDefault();
        togglePlay();
      } else if (e.key === 't' || e.key === 'T') {
        togglePeelBackTruth();
      } else if (e.key === 'r' || e.key === 'R') {
        void handleResetCase();
      } else if (e.key === '?') {
        setTourOpen(true);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    setActiveScreen,
    togglePlay,
    togglePeelBackTruth,
    handleResetCase,
    setTourOpen,
  ]);

  const caseRunId = activeAnalysis
    ? `${activeAnalysis.scenario_id.slice(0, 6).toUpperCase()}-T${activeAnalysis.total_ticks}`
    : 'INIT-000';

  const hasActiveDo = Object.keys(activeInterventions).length > 0;
  const currentHazard = activeAnalysis
    ? hasActiveDo && simResult
      ? simResult.counterfactual_risk
      : activeAnalysis.current_failure_risk
    : null;

  return (
    <div className="min-h-screen flex flex-col bg-paper text-ink">
      <CaseFolderHeader
        caseRunId={caseRunId}
        scenarios={scenariosQuery.data || []}
        currentHazard={currentHazard}
        isBusy={analysisQuery.isFetching || isSabotaging}
        onSelectScenario={(id) => {
          setOverrideAnalysis(null);
          setWindowedGraph(null);
          setScenarioId(id);
        }}
        onResetCase={() => void handleResetCase()}
        onStartDemoMode={() => void startDemoMode()}
        onStopDemoMode={stopDemoMode}
      />

      <main className="flex-1 w-full px-4 sm:px-6 py-5">
        {transientError && (
          <div
            data-testid="transient-error-banner"
            className="mb-4 p-3 bg-card border-2 border-brick shadow-hardSm font-mono text-xs flex items-center justify-between gap-3"
          >
            <span className="font-bold text-brick">
              String is tangled. Retrying... ({transientError})
            </span>
            <button
              type="button"
              onClick={() => {
                setTransientError(null);
                void analysisQuery.refetch();
              }}
              className="px-2.5 py-1 bg-orange border-2 border-ink font-bold uppercase"
            >
              RETRY WIRE
            </button>
          </div>
        )}

        {analysisQuery.isError && !activeAnalysis ? (
          <BoardStatusCard
            mode="error"
            message={
              (analysisQuery.error as Error)?.message ||
              'Backend control desk did not respond on /api/v1.'
            }
            onRetry={() => {
              void healthQuery.refetch();
              void scenariosQuery.refetch();
              void analysisQuery.refetch();
            }}
          />
        ) : !activeAnalysis ? (
          <BoardStatusCard
            mode="loading"
            message="Running II-DYNOTEARS continuous structure discovery & ANM-SCM calibration..."
          />
        ) : (
          <>
            {activeScreen === 'floor' && (
              <FloorScreen
                analysis={activeAnalysis}
                simResult={simResult}
                isSimulating={isSimulating}
                isSabotaging={isSabotaging}
                onKnobChange={handleKnobChange}
                onResetKnobs={() => {
                  clearInterventions();
                  scheduleWhatIf(activeAnalysis.scenario_id, {});
                }}
                onStreamStep={(n) => void handleStreamStep(n)}
                onSabotageSensor={(v, m) => void handleSabotageSensor(v, m)}
                onRestoreTelemetry={() => void handleResetCase()}
                onOpenPickYourFix={() => setActiveScreen('scoreboard')}
              />
            )}

            {activeScreen === 'board' && (
              <BoardScreen
                analysis={activeAnalysis}
                activeGraph={windowedGraph || activeAnalysis.causal_graph}
                simResult={simResult}
                regimeWindowPct={regimeWindowPct}
                isRewiringWindow={isRewiringWindow}
                llmConfigured={Boolean(healthQuery.data?.llm_enrichment_configured)}
                onKnobChange={handleKnobChange}
                onApplyRecommendation={handleApplyRecommendation}
                onScrubRegimeWindow={(pct) => void handleScrubRegimeWindow(pct)}
              />
            )}

            {activeScreen === 'scoreboard' && (
              <ScoreboardScreen
                benchmark={benchmarkQuery.data || null}
                isBenchmarkLoading={benchmarkQuery.isFetching}
                scenarios={scenariosQuery.data || []}
                currentAnalysis={activeAnalysis}
                onRefreshBenchmark={() => void benchmarkQuery.refetch()}
              />
            )}
          </>
        )}
      </main>

      <GuidedTourModal />
      <ShortcutSheetModal />
    </div>
  );
};

export default App;
