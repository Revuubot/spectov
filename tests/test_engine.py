"""Automated Unit & Mathematical Property Tests for the CausalTwin Core Engine."""

from __future__ import annotations

import networkx as nx

from backend.engine.discovery import discover_causal_graph
from backend.engine.optimizer import optimize_minimal_intervention
from backend.engine.scm import StructuralCausalTwinModel
from backend.scenarios.twins import generate_twin_dataset, oracle_simulate_do


def test_instantaneous_graph_is_strictly_acyclic():
    ds = generate_twin_dataset("plasma-etch-chamber", n_steps=240, seed=42)
    graph = discover_causal_graph(ds)

    G0 = nx.DiGraph()
    for e in graph.edges:
        if e.lag == 0:
            G0.add_edge(e.source, e.target)

    assert nx.is_directed_acyclic_graph(G0), "Instantaneous causal graph W_0 must be a valid DAG"
    assert graph.acyclicity_residual < 1e-4


def test_epiphenomenal_symptom_do_intervention_has_zero_failure_effect():
    ds = generate_twin_dataset("plasma-etch-chamber", n_steps=300, seed=42)
    graph = discover_causal_graph(ds)
    scm = StructuralCausalTwinModel(ds, graph, n_bootstrap=10, seed=101)

    node_roles = {n["id"]: n["discovered_role"] for n in graph.nodes}
    assert node_roles["casing_ir_index"] == "epiphenomenon_symptom"

    # Clamping a pure symptom via Pearl's do() must have exact 0.0 effect on failure probability
    sim = scm.simulate_do({"casing_ir_index": 20.0}, horizon=16, deterministic=False)
    assert abs(sim["absolute_risk_reduction"]) < 1e-6
    assert len(sim["severed_edges"]) >= 1


def test_mindo_optimizer_reduces_risk_in_both_scm_and_true_oracle():
    ds = generate_twin_dataset("cloud-payment-cluster", n_steps=360, seed=42)
    graph = discover_causal_graph(ds)
    scm = StructuralCausalTwinModel(ds, graph, n_bootstrap=10, seed=101)
    opt = optimize_minimal_intervention(scm, horizon=20)

    rec = opt["recommended_intervention"]
    assert rec is not None
    assert rec["post_intervention_risk"] < opt["baseline_forecast_risk"] - 0.30

    # Verify in true hidden physics oracle that CausalTwin's recommendation genuinely prevents failure!
    ora = oracle_simulate_do(
        "cloud-payment-cluster", ds.telemetry, rec["interventions"], horizon=20, n_mc=30, enforce_physical_actuation=True
    )
    assert ora["oracle_intervened_risk"] < ora["oracle_baseline_risk"] - 0.45
    assert ora["oracle_intervened_risk"] < 0.25


def test_correlation_traps_detected():
    ds = generate_twin_dataset("plasma-etch-chamber", n_steps=360, seed=42)
    graph = discover_causal_graph(ds)
    scm = StructuralCausalTwinModel(ds, graph, n_bootstrap=10, seed=101)
    opt = optimize_minimal_intervention(scm, horizon=20)

    trap_types = {t["trap_type"] for t in opt["correlation_traps"]}
    assert "epiphenomenon_symptom" in trap_types
    assert "feedback_compensator_backfire" in trap_types
