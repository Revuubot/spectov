"""End-to-End CausalTwin Orchestration Pipeline & Live Session Registry."""

from __future__ import annotations

from dataclasses import asdict
import time
from typing import Any

from backend.config import settings
from backend.engine.baselines import run_gbdt_shap_baseline, run_var_granger_baseline
from backend.engine.discovery import DiscoveredCausalGraph, discover_causal_graph
from backend.engine.explainer import build_explanation_layer
from backend.engine.optimizer import optimize_minimal_intervention
from backend.engine.scm import StructuralCausalTwinModel
from backend.engine.streaming import detect_structural_drift
from backend.scenarios.twins import (
    SCENARIO_CATALOG,
    TwinScenarioDataset,
    build_custom_scenario_from_csv,
    generate_twin_dataset,
    step_live_telemetry,
)


class TwinSessionManager:
    """In-memory active Digital Twin cache supporting instant `do()` queries & streaming."""

    def __init__(self) -> None:
        self.datasets: dict[str, TwinScenarioDataset] = {}
        self.graphs: dict[str, DiscoveredCausalGraph] = {}
        self.scms: dict[str, StructuralCausalTwinModel] = {}
        self.latest_payloads: dict[str, dict[str, Any]] = {}

    def ensure_scenario(self, scenario_id: str, force_reset: bool = False) -> TwinScenarioDataset:
        if force_reset or scenario_id not in self.datasets:
            if scenario_id not in SCENARIO_CATALOG:
                raise KeyError(f"Scenario '{scenario_id}' not found.")
            self.datasets[scenario_id] = generate_twin_dataset(scenario_id, n_steps=360, seed=42)
        return self.datasets[scenario_id]

    def analyze_dataset(
        self,
        dataset: TwinScenarioDataset,
        target_risk: float | None = None,
        horizon: int | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        hz = horizon or settings.default_horizon
        safe_tau = target_risk if target_risk is not None else settings.safe_risk_threshold

        graph = discover_causal_graph(dataset)
        scm = StructuralCausalTwinModel(dataset, graph, n_bootstrap=15, seed=101)
        optimization = optimize_minimal_intervention(scm, target_risk=safe_tau, horizon=hz)
        gbdt_res = run_gbdt_shap_baseline(dataset, horizon=hz)
        var_res = run_var_granger_baseline(dataset, horizon=hz)
        drift = detect_structural_drift(dataset)
        explanation = build_explanation_layer(dataset, graph, optimization, gbdt_res)

        # Precompute counterfactual simulation of the #1 recommended intervention for instant UI chart
        rec = optimization.get("recommended_intervention")
        default_sim = (
            scm.simulate_do(rec["interventions"], horizon=hz, deterministic=False)
            if rec
            else scm.simulate_do({}, horizon=hz, deterministic=False)
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        self.datasets[dataset.scenario_id] = dataset
        self.graphs[dataset.scenario_id] = graph
        self.scms[dataset.scenario_id] = scm

        # Serialize last 90 ticks of telemetry for responsive frontend charts
        tail_n = min(96, len(dataset.telemetry))
        tail_df = dataset.telemetry.iloc[-tail_n:].reset_index(drop=True)
        tail_ts = dataset.timestamps[-tail_n:]
        start_tick = len(dataset.telemetry) - tail_n
        telemetry_records = []
        for i in range(tail_n):
            row_dict = {col: round(float(tail_df[col].iloc[i]), 4) for col in tail_df.columns}
            row_dict["tick"] = start_tick + i
            row_dict["timestamp"] = tail_ts[i]
            telemetry_records.append(row_dict)

        payload = {
            "scenario_id": dataset.scenario_id,
            "name": dataset.name,
            "domain": dataset.domain,
            "subtitle": dataset.subtitle,
            "description": dataset.description,
            "is_synthetic": dataset.is_synthetic,
            "target_var": dataset.target_var,
            "total_ticks": len(dataset.telemetry),
            "crisis_start_tick": dataset.crisis_start_tick,
            "compute_latency_ms": elapsed_ms,
            "current_failure_risk": round(float(dataset.telemetry[dataset.target_var].iloc[-1]), 4),
            "drift_diagnostics": drift,
            "causal_graph": {
                "nodes": graph.nodes,
                "edges": [asdict(e) for e in graph.edges],
                "correlation_edges": graph.correlation_edges,
                "acyclicity_residual": graph.acyclicity_residual,
                "structural_stability": graph.structural_stability,
                "topological_order": graph.topological_order,
            },
            "optimization": optimization,
            "default_counterfactual": default_sim,
            "baseline_comparison": {
                "gbdt_shap": gbdt_res,
                "var_granger": var_res,
            },
            "explanation": explanation,
            "telemetry_window": telemetry_records,
            "events": [asdict(ev) for ev in dataset.events[-12:]],
        }
        self.latest_payloads[dataset.scenario_id] = payload
        return payload

    def simulate_custom_do(
        self,
        scenario_id: str,
        interventions: dict[str, float],
        horizon: int = 20,
    ) -> dict[str, Any]:
        if scenario_id not in self.scms:
            ds = self.ensure_scenario(scenario_id)
            self.analyze_dataset(ds)
        scm = self.scms[scenario_id]
        return scm.simulate_do(interventions, horizon=horizon, deterministic=False)

    def stream_advance(
        self,
        scenario_id: str,
        n_ticks: int = 4,
        apply_interventions: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        ds = self.ensure_scenario(scenario_id)
        updated_ds = step_live_telemetry(ds, n_ticks=n_ticks, active_interventions=apply_interventions)
        return self.analyze_dataset(updated_ds)

    def ingest_and_analyze_csv(
        self,
        csv_text: str,
        name: str = "Custom Uploaded System Twin",
        domain: str = "Custom Telemetry",
        target_var: str | None = None,
        controllable_vars: list[str] | None = None,
    ) -> dict[str, Any]:
        custom_ds = build_custom_scenario_from_csv(
            csv_text=csv_text,
            name=name,
            domain=domain,
            target_var=target_var,
            controllable_vars=controllable_vars,
        )
        return self.analyze_dataset(custom_ds)


session_manager = TwinSessionManager()
