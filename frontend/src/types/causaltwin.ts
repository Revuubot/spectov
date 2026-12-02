export type ScreenId = 'floor' | 'board' | 'scoreboard';

export type EdgeVerdict = 'CAUSAL' | 'CORRELATED ONLY' | 'UNRESOLVED';

export interface ScenarioSummary {
  scenario_id: string;
  name: string;
  domain: string;
  subtitle: string;
  description: string;
  variable_count: number;
  controllable_count: number;
  target_var: string;
  is_synthetic: boolean;
}

export type DiscoveredRole =
  | 'root_actuator'
  | 'exogenous_confounder'
  | 'causal_mediator'
  | 'feedback_compensator'
  | 'epiphenomenon_symptom'
  | 'failure_indicator';

export interface CausalNode {
  id: string;
  label: string;
  unit: string;
  controllable: boolean;
  min_val: number;
  max_val: number;
  nominal: number;
  current_value: number;
  baseline_mean: number;
  pct_shift_from_normal: number;
  corr_with_failure: number;
  has_causal_path_to_failure: boolean;
  discovered_role: DiscoveredRole;
  description: string;
}

export interface CausalEdge {
  source: string;
  target: string;
  lag: number;
  weight: number;
  sign: number;
  confidence: number;
  invariance_score: number;
  mechanism_type: 'instantaneous' | 'lagged' | 'feedback_stabilizer';
}

export interface CorrelationEdge {
  source: string;
  target: string;
  correlation: number;
  is_spurious: boolean;
}

export interface InterventionChange {
  variable: string;
  label: string;
  unit: string;
  current_value: number;
  recommended_value: number;
  absolute_delta: number;
  pct_delta: number;
  range_effort_pct: number;
}

export interface InterventionCandidate {
  rank: number;
  cardinality: number;
  interventions: Record<string, number>;
  changes: InterventionChange[];
  baseline_risk: number;
  post_intervention_risk: number;
  risk_ci90: [number, number];
  absolute_risk_reduction: number;
  relative_risk_reduction_pct: number;
  normalized_cost: number;
  meets_safety_target: boolean;
  causal_paths: string[][];
}

export interface CorrelationTrap {
  variable: string;
  label: string;
  trap_type: 'epiphenomenon_symptom' | 'feedback_compensator_backfire';
  corr_with_failure: number;
  tested_do_value: number;
  current_value: number;
  unit: string;
  baseline_risk: number;
  counterfactual_risk: number;
  risk_delta: number;
  verdict: string;
}

export interface TrajectorySeries {
  historical: number[];
  baseline_mean: number[];
  intervened_mean: number[];
  intervened_p10: number[];
  intervened_p90: number[];
}

export interface NodeCounterfactualEffect {
  variable: string;
  label: string;
  unit: string;
  baseline_end: number;
  intervened_end: number;
  delta: number;
  pct_change: number;
}

export interface CounterfactualSimResult {
  interventions: Record<string, number>;
  horizon: number;
  current_observed_risk: number;
  baseline_forecast_risk: number;
  counterfactual_risk: number;
  counterfactual_risk_ci90: [number, number];
  absolute_risk_reduction: number;
  relative_risk_reduction_pct: number;
  severed_edges: Array<{ source: string; target: string; lag: number }>;
  active_causal_paths: string[][];
  node_effects: NodeCounterfactualEffect[];
  trajectories: Record<string, TrajectorySeries>;
}

export interface DiscreteEventLog {
  tick: number;
  timestamp: string;
  event_type: string;
  target_var: string;
  magnitude: number;
  source: string;
  description: string;
}

export interface TwinAnalysisPayload {
  scenario_id: string;
  name: string;
  domain: string;
  subtitle: string;
  description: string;
  is_synthetic: boolean;
  target_var: string;
  total_ticks: number;
  crisis_start_tick: number;
  compute_latency_ms: number;
  current_failure_risk: number;
  drift_diagnostics: {
    drift_detected: boolean;
    cusum_score: number;
    regime_status: string;
    shifted_variables: Array<{ variable: string; z_score: number }>;
  };
  causal_graph: {
    nodes: CausalNode[];
    edges: CausalEdge[];
    correlation_edges: CorrelationEdge[];
    acyclicity_residual: number;
    structural_stability: number;
    topological_order: string[];
  };
  optimization: {
    target_safe_threshold: number;
    baseline_forecast_risk: number;
    recommended_intervention: InterventionCandidate | null;
    alternative_interventions: InterventionCandidate[];
    pareto_frontier: Array<{
      label: string;
      cardinality: number;
      normalized_cost: number;
      post_risk_pct: number;
      risk_reduction_pct: number;
      meets_safety_target: boolean;
    }>;
    correlation_traps: CorrelationTrap[];
  };
  default_counterfactual: CounterfactualSimResult;
  baseline_comparison: {
    gbdt_shap: {
      method: string;
      baseline_predicted_risk: number;
      top_overall_recommendation: {
        interventions: Record<string, number>;
        variable: string;
        label: string;
        predicted_risk: number;
        normalized_cost: number;
      };
      top_actuator_recommendation?: {
        interventions: Record<string, number>;
        variable: string;
        label: string;
        predicted_risk: number;
        normalized_cost: number;
      };
      feature_ranking: Array<{
        variable: string;
        label: string;
        controllable: boolean;
        feature_importance: number;
        shap_like_drop: number;
        correlation: number;
      }>;
    };
    var_granger: {
      method: string;
      baseline_predicted_risk: number;
    };
  };
  explanation: {
    headline: string;
    executive_briefing: string;
    narrative_source: string;
    verified_causal_chains: string[];
    associative_ml_contrast: string;
    confidence_breakdown: {
      overall_confidence: number;
      graph_bootstrap_stability: number;
      counterfactual_interval_tightness: number;
      dag_acyclicity_residual: number;
    };
  };
  telemetry_window: Array<Record<string, number | string>>;
  events: DiscreteEventLog[];
}

export interface BenchmarkMethodRow {
  method: string;
  edge_precision: number;
  edge_recall: number;
  structural_f1: number;
  shd: number;
  ace_mae: number;
  pre_intervention_risk_pct: number;
  oracle_post_risk_pct: number;
  oracle_risk_reduction_pct: number;
  stabilization_success_pct: number;
  catastrophic_backfire_pct: number;
  mean_intervention_cost: number;
  mean_latency_ms: number;
}

export interface BenchmarkReport {
  generated_at: string;
  protocol: {
    domains_evaluated: number;
    seeds: number[];
    total_episodes: number;
    ticks_per_episode: number;
    counterfactual_horizon: number;
    safe_risk_threshold: number;
    total_benchmark_runtime_sec: number;
  };
  overall_comparison: BenchmarkMethodRow[];
  per_domain_breakdown: Array<{
    scenario_id: string;
    name: string;
    domain: string;
    results: Array<{
      method: string;
      structural_f1: number;
      shd: number;
      ace_mae: number;
      pre_intervention_risk: number;
      oracle_post_risk: number;
      stabilization_rate_pct: number;
      backfire_rate_pct: number;
    }>;
  }>;
}

export interface AuditHistoryResponse {
  analyses: Array<{
    id: number;
    created_at: string;
    scenario_id: string;
    scenario_name: string;
    domain: string;
    current_failure_risk: number;
    baseline_forecast_risk: number;
    recommended_post_risk: number | null;
    headline: string;
    compute_latency_ms: number;
  }>;
  experiments: Array<{
    id: number;
    created_at: string;
    scenario_id: string;
    interventions: Record<string, number>;
    horizon: number;
    baseline_risk: number;
    counterfactual_risk: number;
    relative_reduction_pct: number;
    severed_edges_count: number;
  }>;
}

export interface GroundTruthEdgeSpec {
  source: string;
  target: string;
  lag: number;
  sign: number;
}

export interface ChallengeRoundRecord {
  id: string;
  timestamp: string;
  scenarioId: string;
  scenarioName: string;
  initialRisk: number;
  userPickLabel: string;
  userRealizedRisk: number;
  baselinePickLabel: string;
  baselineRealizedRisk: number;
  causalTwinPickLabel: string;
  causalTwinRealizedRisk: number;
  winner: 'user' | 'causaltwin' | 'baseline' | 'tie';
}
