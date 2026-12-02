import React, { useState } from 'react';
import { TOKENS } from '../../styles/tokens';
import { apiClient } from '../../api/client';
import type {
  BenchmarkReport,
  ChallengeRoundRecord,
  ScenarioSummary,
  TwinAnalysisPayload,
} from '../../types/causaltwin';
import { useInvestigationStore } from '../../store/investigationStore';
import { soundEngine } from '../../audio/soundEngine';
import { RubberStamp } from '../primitives/RubberStamp';

interface ScoreboardScreenProps {
  benchmark: BenchmarkReport | null;
  isBenchmarkLoading: boolean;
  scenarios: ScenarioSummary[];
  currentAnalysis: TwinAnalysisPayload;
  onRefreshBenchmark: () => void;
}

export const ScoreboardScreen: React.FC<ScoreboardScreenProps> = ({
  benchmark,
  isBenchmarkLoading,
  scenarios,
  currentAnalysis,
  onRefreshBenchmark,
}) => {
  const { challengeTally, recordChallengeRound, resetChallengeTally, soundEnabled } =
    useInvestigationStore();

  const [challengeScenarioId, setChallengeScenarioId] = useState<string>(
    currentAnalysis.scenario_id === 'custom-uploaded-twin'
      ? 'plasma-etch-chamber'
      : currentAnalysis.scenario_id
  );
  const [challengeAnalysis, setChallengeAnalysis] =
    useState<TwinAnalysisPayload>(currentAnalysis);
  const [pickedVar, setPickedVar] = useState<string>(
    currentAnalysis.causal_graph.nodes.find((n) => n.controllable)?.id || ''
  );
  const [roundSeedOffset, setRoundSeedOffset] = useState<number>(0);
  const [runningChallenge, setRunningChallenge] = useState(false);
  const [challengeError, setChallengeError] = useState<string | null>(null);
  const [latestRound, setLatestRound] = useState<ChallengeRoundRecord | null>(null);

  const loadNewChallengeRound = async (nextScenarioId: string, advanceTicks = 2) => {
    setRunningChallenge(true);
    setChallengeError(null);
    setLatestRound(null);
    try {
      await apiClient.analyzeScenario(nextScenarioId, true);
      const stepped = await apiClient.streamStep(nextScenarioId, advanceTicks);
      setChallengeAnalysis(stepped);
      const firstCandidate = stepped.causal_graph.nodes.find(
        (n) => n.id !== stepped.target_var
      );
      if (firstCandidate) setPickedVar(firstCandidate.id);
      setRoundSeedOffset((s) => s + 1);
    } catch (err) {
      setChallengeError((err as Error).message);
    } finally {
      setRunningChallenge(false);
    }
  };

  const executePickYourFix = async () => {
    setRunningChallenge(true);
    setChallengeError(null);
    try {
      const sid = challengeScenarioId;
      // 1. Fresh crisis state at current round seed offset
      const baseSnap = await apiClient.analyzeScenario(sid, true);
      const seededSnap =
        roundSeedOffset > 0
          ? await apiClient.streamStep(sid, (roundSeedOffset % 3) + 1)
          : baseSnap;

      const initialRisk = seededSnap.current_failure_risk;
      const nodesMap = Object.fromEntries(
        seededSnap.causal_graph.nodes.map((n) => [n.id, n])
      );

      const filterPhysicalActuation = (rawDo: Record<string, number>) => {
        const filtered: Record<string, number> = {};
        Object.entries(rawDo).forEach(([k, v]) => {
          const nd = nodesMap[k];
          if (
            nd &&
            (nd.controllable ||
              nd.discovered_role === 'feedback_compensator' ||
              nd.discovered_role === 'epiphenomenon_symptom')
          ) {
            filtered[k] = v;
          }
        });
        return filtered;
      };

      // Compute user's intervention direction (move chosen variable toward safe nominal/extremum)
      const chosenNode =
        nodesMap[pickedVar] ||
        seededSnap.causal_graph.nodes.find((n) => n.id !== seededSnap.target_var)!;
      const span = chosenNode.max_val - chosenNode.min_val;
      const userTargetVal =
        chosenNode.corr_with_failure > 0
          ? Math.max(chosenNode.min_val, chosenNode.current_value - 0.45 * span)
          : Math.min(chosenNode.max_val, chosenNode.current_value + 0.45 * span);
      const userDo = filterPhysicalActuation({
        [chosenNode.id]: Number(userTargetVal.toFixed(2)),
      });

      const baselineTop =
        seededSnap.baseline_comparison.gbdt_shap.top_overall_recommendation;
      const baselineDo = filterPhysicalActuation(baselineTop.interventions);

      const ctTop = seededSnap.optimization.recommended_intervention;
      const ctDo = ctTop ? filterPhysicalActuation(ctTop.interventions) : {};

      // Run all 3 choices sequentially against the REAL simulator via /stream-step!
      await apiClient.analyzeScenario(sid, true);
      if (roundSeedOffset > 0) {
        await apiClient.streamStep(sid, (roundSeedOffset % 3) + 1);
      }
      const userRealizedSnap = await apiClient.streamStep(sid, 10, userDo);
      const userRealizedRisk = userRealizedSnap.current_failure_risk;

      await apiClient.analyzeScenario(sid, true);
      if (roundSeedOffset > 0) {
        await apiClient.streamStep(sid, (roundSeedOffset % 3) + 1);
      }
      const baseRealizedSnap = await apiClient.streamStep(sid, 10, baselineDo);
      const baselineRealizedRisk = baseRealizedSnap.current_failure_risk;

      await apiClient.analyzeScenario(sid, true);
      if (roundSeedOffset > 0) {
        await apiClient.streamStep(sid, (roundSeedOffset % 3) + 1);
      }
      const ctRealizedSnap = await apiClient.streamStep(sid, 10, ctDo);
      const causalTwinRealizedRisk = ctRealizedSnap.current_failure_risk;

      const minRisk = Math.min(
        userRealizedRisk,
        baselineRealizedRisk,
        causalTwinRealizedRisk
      );
      let winner: ChallengeRoundRecord['winner'] = 'causaltwin';
      if (Math.abs(userRealizedRisk - causalTwinRealizedRisk) < 0.015 && userRealizedRisk <= minRisk + 0.015) {
        winner = 'tie';
      } else if (userRealizedRisk <= minRisk + 0.005) {
        winner = 'user';
      } else if (baselineRealizedRisk <= minRisk + 0.005) {
        winner = 'baseline';
      }

      const round: ChallengeRoundRecord = {
        id: `${sid}-${Date.now()}`,
        timestamp: new Date().toISOString(),
        scenarioId: sid,
        scenarioName: seededSnap.name,
        initialRisk,
        userPickLabel: `${chosenNode.label} → ${userTargetVal.toFixed(1)} ${chosenNode.unit}`,
        userRealizedRisk,
        baselinePickLabel: `${baselineTop.label}`,
        baselineRealizedRisk,
        causalTwinPickLabel: ctTop
          ? ctTop.changes.map((c) => `${c.label} (${c.pct_delta >= 0 ? '+' : ''}${c.pct_delta.toFixed(0)}%)`).join(' + ')
          : 'No Action',
        causalTwinRealizedRisk,
        winner,
      };

      soundEngine.playStampThunk(soundEnabled);
      setLatestRound(round);
      recordChallengeRound(round);
    } catch (err) {
      setChallengeError((err as Error).message);
    } finally {
      setRunningChallenge(false);
    }
  };

  const handleDownloadJson = () => {
    if (!benchmark) return;
    const blob = new Blob([JSON.stringify(benchmark, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'causaltwin_evaluation_report.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDownloadMarkdown = async () => {
    try {
      const md = await apiClient.downloadBenchmarkMarkdown();
      const blob = new Blob([md], { type: 'text/markdown' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'BENCHMARK_REPORT.md';
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setChallengeError((err as Error).message);
    }
  };

  const builtinScenarios = scenarios.filter((s) => s.is_synthetic);
  const candidateNodes = challengeAnalysis.causal_graph.nodes.filter(
    (n) => n.id !== challengeAnalysis.target_var
  );

  return (
    <div data-testid="screen-scoreboard" className="space-y-6">
      {/* SECTION 1: PICK YOUR FIX CHALLENGE MODE */}
      <section
        data-testid="pick-your-fix-section"
        className="bg-card border-2 border-ink shadow-hard p-5"
      >
        <div className="flex flex-wrap items-center justify-between gap-3 border-b-2 border-ink pb-3 mb-4">
          <div>
            <span className="masking-tape px-2 py-0.5 text-[10px] font-mono font-bold uppercase mr-2">
              INTERACTIVE CHALLENGE
            </span>
            <h2 className="inline font-heading font-extrabold text-lg uppercase">
              &quot;PICK YOUR FIX&quot; — USER vs. BASELINE vs. CAUSALTWIN IN TRUE SIMULATOR
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
            <span className="bg-paper border-2 border-ink px-2.5 py-1 font-bold" data-testid="challenge-tally-badge">
              ROUNDS: {challengeTally.rounds} // YOU: {challengeTally.userWins} // CAUSALTWIN:{' '}
              {challengeTally.causalTwinWins} // BASELINE: {challengeTally.baselineWins}
            </span>
            <button
              type="button"
              data-testid="challenge-reset-tally"
              onClick={resetChallengeTally}
              className="px-2.5 py-1 bg-paper hover:bg-mustard border-2 border-ink font-bold uppercase"
            >
              RESET TALLY
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-end mb-4">
          <label className="lg:col-span-4 block font-mono text-xs">
            <span className="font-bold uppercase block mb-1">1. SELECT CASE SCENARIO</span>
            <select
              data-testid="challenge-scenario-select"
              value={challengeScenarioId}
              disabled={runningChallenge}
              onChange={(e) => {
                setChallengeScenarioId(e.target.value);
                void loadNewChallengeRound(e.target.value, 1);
              }}
              className="w-full bg-paper border-2 border-ink px-3 py-2 font-mono text-xs font-bold"
            >
              {builtinScenarios.map((s) => (
                <option key={s.scenario_id} value={s.scenario_id}>
                  {s.name} ({s.domain})
                </option>
              ))}
            </select>
          </label>

          <label className="lg:col-span-4 block font-mono text-xs">
            <span className="font-bold uppercase block mb-1">
              2. PICK ONE VARIABLE TO INTERVENE ON
            </span>
            <select
              data-testid="challenge-variable-select"
              value={pickedVar}
              disabled={runningChallenge}
              onChange={(e) => setPickedVar(e.target.value)}
              className="w-full bg-paper border-2 border-ink px-3 py-2 font-mono text-xs font-bold"
            >
              {candidateNodes.map((n) => (
                <option key={n.id} value={n.id}>
                  {n.label} (r={n.corr_with_failure >= 0 ? '+' : ''}
                  {n.corr_with_failure.toFixed(2)} {n.controllable ? '// KNOB' : '// SENSOR'})
                </option>
              ))}
            </select>
          </label>

          <div className="lg:col-span-4 flex gap-2">
            <button
              type="button"
              disabled={runningChallenge}
              data-testid="challenge-run-btn"
              onClick={() => void executePickYourFix()}
              className="flex-1 py-2.5 px-3 bg-orange hover:bg-mustard disabled:opacity-50 border-2 border-ink shadow-hardSm font-heading font-extrabold text-xs uppercase"
            >
              {runningChallenge ? 'RUNNING SIMULATOR...' : 'TEST ALL 3 IN SIMULATOR'}
            </button>
            <button
              type="button"
              disabled={runningChallenge}
              onClick={() => void loadNewChallengeRound(challengeScenarioId, 3)}
              className="py-2.5 px-3 bg-paper hover:bg-mustard border-2 border-ink shadow-hardSm font-mono text-xs font-bold uppercase"
            >
              NEW SEED
            </button>
          </div>
        </div>

        {challengeError && (
          <div className="p-3 border-2 border-brick bg-paper font-mono text-xs text-brick font-bold mb-3">
            String is tangled: {challengeError}
          </div>
        )}

        {/* 3-Way Side-by-Side Realized Comparison */}
        {latestRound && (
          <div
            data-testid="challenge-results-grid"
            className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-3 border-t-2 border-ink"
          >
            {/* User's Pick */}
            <div className="bg-paper border-2 border-ink shadow-hardSm p-3 font-mono text-xs">
              <div className="flex items-center justify-between mb-1">
                <span className="font-heading font-bold uppercase text-sm">YOUR PICK</span>
                {latestRound.winner === 'user' || latestRound.winner === 'tie' ? (
                  <RubberStamp text="CAUSAL HIT" variant="cobalt" size="xs" />
                ) : (
                  <RubberStamp text="SUBOPTIMAL" variant="mustard" size="xs" />
                )}
              </div>
              <div className="font-bold mb-2">{latestRound.userPickLabel}</div>
              <div className="text-lg font-bold">
                {(latestRound.initialRisk * 100).toFixed(1)}% →{' '}
                <span className="text-cobalt">
                  {(latestRound.userRealizedRisk * 100).toFixed(1)}%
                </span>
              </div>
              <div className="text-[11px] mt-1">
                Realized Drop:{' '}
                <strong>
                  {((latestRound.initialRisk - latestRound.userRealizedRisk) * 100).toFixed(1)} pp
                </strong>
              </div>
            </div>

            {/* Baseline's Pick */}
            <div className="bg-paper border-2 border-ink shadow-hardSm p-3 font-mono text-xs">
              <div className="flex items-center justify-between mb-1">
                <span className="font-heading font-bold uppercase text-sm">
                  BASELINE (GBDT-SHAP)
                </span>
                <RubberStamp text="CORRELATED ONLY" variant="brick" size="xs" />
              </div>
              <div className="font-bold mb-2">{latestRound.baselinePickLabel}</div>
              <div className="text-lg font-bold">
                {(latestRound.initialRisk * 100).toFixed(1)}% →{' '}
                <span className="text-brick">
                  {(latestRound.baselineRealizedRisk * 100).toFixed(1)}%
                </span>
              </div>
              <div className="text-[11px] mt-1">
                Realized Drop:{' '}
                <strong>
                  {((latestRound.initialRisk - latestRound.baselineRealizedRisk) * 100).toFixed(1)}{' '}
                  pp
                </strong>
              </div>
            </div>

            {/* CausalTwin's Pick */}
            <div className="bg-card border-2 border-cobalt shadow-hardSm p-3 font-mono text-xs">
              <div className="flex items-center justify-between mb-1">
                <span className="font-heading font-bold uppercase text-sm text-cobalt">
                  CAUSALTWIN (MINDO)
                </span>
                <RubberStamp text="STABILIZED" variant="cobalt" size="xs" />
              </div>
              <div className="font-bold mb-2">{latestRound.causalTwinPickLabel}</div>
              <div className="text-lg font-bold">
                {(latestRound.initialRisk * 100).toFixed(1)}% →{' '}
                <span className="text-cobalt">
                  {(latestRound.causalTwinRealizedRisk * 100).toFixed(1)}%
                </span>
              </div>
              <div className="text-[11px] mt-1">
                Realized Drop:{' '}
                <strong>
                  {(
                    (latestRound.initialRisk - latestRound.causalTwinRealizedRisk) *
                    100
                  ).toFixed(1)}{' '}
                  pp
                </strong>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* SECTION 2: REPRODUCIBLE EVALUATION REPORT & HAND-ROLLED SVG CHARTS */}
      {!benchmark ? (
        <div className="bg-card border-2 border-ink shadow-hard p-8 text-center font-mono">
          <p className="text-sm font-bold mb-3">
            {isBenchmarkLoading
              ? 'Tallying 12-episode oracle dossier...'
              : 'Evaluation dossier not loaded.'}
          </p>
          <button
            type="button"
            onClick={onRefreshBenchmark}
            className="px-4 py-2 bg-orange border-2 border-ink shadow-hardSm text-xs font-bold uppercase"
          >
            LOAD EVALUATION DOSSIER
          </button>
        </div>
      ) : (
        <section className="bg-card border-2 border-ink shadow-hard p-5 space-y-5">
          <div className="flex flex-wrap items-start justify-between gap-4 border-b-2 border-ink pb-3">
            <div>
              <h2 className="font-heading font-extrabold text-lg uppercase">
                OFFICIAL EVALUATION DOSSIER // CAUSALTWIN vs. 4 BASELINES
              </h2>
              <p className="font-mono text-xs mt-1">
                SEEDS: <strong>[{benchmark.protocol.seeds.join(', ')}]</strong> · GENERATED AT:{' '}
                <strong>{benchmark.generated_at}</strong> · EPISODES:{' '}
                <strong>
                  {benchmark.protocol.total_episodes} ({benchmark.protocol.ticks_per_episode} ticks, H=
                  {benchmark.protocol.counterfactual_horizon})
                </strong>
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                data-testid="download-report-json"
                onClick={handleDownloadJson}
                className="px-3 py-1.5 bg-paper hover:bg-mustard border-2 border-ink shadow-hardSm font-mono text-xs font-bold uppercase"
              >
                DOWNLOAD JSON
              </button>
              <button
                type="button"
                data-testid="download-report-md"
                onClick={() => void handleDownloadMarkdown()}
                className="px-3 py-1.5 bg-orange hover:bg-mustard border-2 border-ink shadow-hardSm font-mono text-xs font-bold uppercase"
              >
                DOWNLOAD MARKDOWN
              </button>
            </div>
          </div>

          {/* Hand-rolled SVG Hatch-Fill Bar Charts */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            {/* SVG Chart 1: Structural F1 vs Crisis Stabilization */}
            <div className="bg-paper border-2 border-ink p-3">
              <div className="font-heading font-bold text-xs uppercase mb-2">
                FIG A. GRAPH DISCOVERY F1 vs. ORACLE STABILIZATION (%)
              </div>
              <svg viewBox="0 0 520 230" className="w-full h-auto">
                <defs>
                  <pattern
                    id="cobalt-hatch"
                    width="6"
                    height="6"
                    patternTransform="rotate(45 0 0)"
                    patternUnits="userSpaceOnUse"
                  >
                    <rect width="6" height="6" fill={TOKENS.colors.card} />
                    <line
                      x1="0"
                      y1="0"
                      x2="0"
                      y2="6"
                      stroke={TOKENS.colors.cobalt}
                      strokeWidth="3"
                    />
                  </pattern>
                  <pattern
                    id="orange-hatch"
                    width="6"
                    height="6"
                    patternTransform="rotate(-45 0 0)"
                    patternUnits="userSpaceOnUse"
                  >
                    <rect width="6" height="6" fill={TOKENS.colors.card} />
                    <line
                      x1="0"
                      y1="0"
                      x2="0"
                      y2="6"
                      stroke={TOKENS.colors.orange}
                      strokeWidth="3"
                    />
                  </pattern>
                </defs>

                <line x1="150" y1="18" x2="150" y2="195" stroke={TOKENS.colors.ink} strokeWidth="2" />
                <line x1="150" y1="195" x2="500" y2="195" stroke={TOKENS.colors.ink} strokeWidth="2" />

                {benchmark.overall_comparison.map((row, idx) => {
                  const yBase = 26 + idx * 33;
                  const f1W = row.structural_f1 * 310;
                  const stabW = (row.stabilization_success_pct / 100) * 310;
                  const shortLabel = row.method.includes('Actuators-Only')
                    ? 'GBDT (Knobs)'
                    : row.method.includes('Associative')
                    ? 'GBDT (All)'
                    : row.method.split(' (')[0];
                  return (
                    <g key={row.method}>
                      <text
                        x="144"
                        y={yBase + 14}
                        textAnchor="end"
                        className="font-mono text-[10px] font-bold"
                        fill={TOKENS.colors.ink}
                      >
                        {shortLabel}
                      </text>
                      {/* F1 bar */}
                      <rect
                        x="150"
                        y={yBase}
                        width={Math.max(3, f1W)}
                        height="11"
                        fill="url(#cobalt-hatch)"
                        stroke={TOKENS.colors.ink}
                        strokeWidth="1.5"
                      />
                      <text
                        x={155 + f1W}
                        y={yBase + 9}
                        className="font-mono text-[9px] font-bold"
                        fill={TOKENS.colors.cobalt}
                      >
                        F1 {(row.structural_f1 * 100).toFixed(0)}%
                      </text>
                      {/* Stabilization bar */}
                      <rect
                        x="150"
                        y={yBase + 13}
                        width={Math.max(3, stabW)}
                        height="11"
                        fill="url(#orange-hatch)"
                        stroke={TOKENS.colors.ink}
                        strokeWidth="1.5"
                      />
                      <text
                        x={155 + stabW}
                        y={yBase + 22}
                        className="font-mono text-[9px] font-bold"
                        fill={TOKENS.colors.ink}
                      >
                        STAB {row.stabilization_success_pct.toFixed(0)}%
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>

            {/* SVG Chart 2: Domain Robustness Sweep (Confounder & Feedback Complexity) */}
            <div className="bg-paper border-2 border-ink p-3">
              <div className="font-heading font-bold text-xs uppercase mb-2">
                FIG B. MULTI-DOMAIN ROBUSTNESS SWEEP (PRE vs. POST ORACLE HAZARD)
              </div>
              <svg viewBox="0 0 520 230" className="w-full h-auto">
                <line x1="165" y1="18" x2="165" y2="195" stroke={TOKENS.colors.ink} strokeWidth="2" />
                <line x1="165" y1="195" x2="500" y2="195" stroke={TOKENS.colors.ink} strokeWidth="2" />

                {benchmark.per_domain_breakdown.map((dom, idx) => {
                  const ours = dom.results[0];
                  const yBase = 28 + idx * 40;
                  const preW = ours.pre_intervention_risk * 290;
                  const postW = ours.oracle_post_risk * 290;
                  return (
                    <g key={dom.scenario_id}>
                      <text
                        x="159"
                        y={yBase + 15}
                        textAnchor="end"
                        className="font-mono text-[10px] font-bold"
                        fill={TOKENS.colors.ink}
                      >
                        {dom.name.slice(0, 21)}
                      </text>
                      <rect
                        x="165"
                        y={yBase}
                        width={preW}
                        height="12"
                        fill={TOKENS.colors.brick}
                        stroke={TOKENS.colors.ink}
                        strokeWidth="1.5"
                      />
                      <text
                        x={170 + preW}
                        y={yBase + 10}
                        className="font-mono text-[9px] font-bold"
                        fill={TOKENS.colors.brick}
                      >
                        PRE {(ours.pre_intervention_risk * 100).toFixed(0)}%
                      </text>

                      <rect
                        x="165"
                        y={yBase + 14}
                        width={Math.max(4, postW)}
                        height="12"
                        fill={TOKENS.colors.cobalt}
                        stroke={TOKENS.colors.ink}
                        strokeWidth="1.5"
                      />
                      <text
                        x={170 + postW}
                        y={yBase + 24}
                        className="font-mono text-[9px] font-bold"
                        fill={TOKENS.colors.cobalt}
                      >
                        ORACLE POST {(ours.oracle_post_risk * 100).toFixed(1)}% (ACEErr{' '}
                        {ours.ace_mae.toFixed(3)})
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>
          </div>

          {/* Ledger Table */}
          <div className="overflow-x-auto border-2 border-ink">
            <table className="w-full text-left font-mono text-xs">
              <thead className="bg-ink text-card uppercase text-[10px]">
                <tr>
                  <th className="px-3 py-2">METHOD</th>
                  <th className="px-2 py-2 text-right">PREC</th>
                  <th className="px-2 py-2 text-right">REC</th>
                  <th className="px-2 py-2 text-right">F1</th>
                  <th className="px-2 py-2 text-right">SHD</th>
                  <th className="px-2 py-2 text-right">ACE-MAE</th>
                  <th className="px-2 py-2 text-right">PRE-RISK</th>
                  <th className="px-2 py-2 text-right">ORACLE POST</th>
                  <th className="px-2 py-2 text-right">STABILIZED</th>
                  <th className="px-2 py-2 text-right">BACKFIRE</th>
                </tr>
              </thead>
              <tbody className="divide-y-2 divide-ink bg-card">
                {benchmark.overall_comparison.map((row, idx) => (
                  <tr key={row.method} className={idx === 0 ? 'bg-mustard/35 font-bold' : ''}>
                    <td className="px-3 py-2">{row.method}</td>
                    <td className="px-2 py-2 text-right">{row.edge_precision.toFixed(3)}</td>
                    <td className="px-2 py-2 text-right">{row.edge_recall.toFixed(3)}</td>
                    <td className="px-2 py-2 text-right text-cobalt">
                      {row.structural_f1.toFixed(3)}
                    </td>
                    <td className="px-2 py-2 text-right">{row.shd.toFixed(2)}</td>
                    <td className="px-2 py-2 text-right">{row.ace_mae.toFixed(4)}</td>
                    <td className="px-2 py-2 text-right">
                      {row.pre_intervention_risk_pct.toFixed(1)}%
                    </td>
                    <td className="px-2 py-2 text-right">
                      {row.oracle_post_risk_pct.toFixed(1)}%
                    </td>
                    <td className="px-2 py-2 text-right">
                      {row.stabilization_success_pct.toFixed(1)}%
                    </td>
                    <td className="px-2 py-2 text-right">
                      {row.catastrophic_backfire_pct.toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
};
