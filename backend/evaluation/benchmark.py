"""Reproducible Benchmark Pipeline Comparing CausalTwin vs 3 Conventional Baselines.

Evaluates across all 4 dynamical Digital Twin domains x multiple random seeds on:
1. Directed Causal Graph Recovery (Precision, Recall, Structural F1, SHD)
2. Interventional Effect Estimation Error (ACE-MAE against True Physics Oracle)
3. Post-Intervention True Physics Failure Risk, Stabilization Rate & Backfire Rate
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from backend.config import ROOT_DIR
from backend.engine.baselines import (
    run_gbdt_shap_baseline,
    run_pc_observational_baseline,
    run_var_granger_baseline,
)
from backend.engine.discovery import discover_causal_graph
from backend.engine.optimizer import optimize_minimal_intervention
from backend.engine.scm import StructuralCausalTwinModel
from backend.scenarios.twins import (
    SCENARIO_CATALOG,
    generate_twin_dataset,
    oracle_simulate_do,
)

BENCHMARK_JSON_PATH = ROOT_DIR / "data" / "benchmark_results.json"
BENCHMARK_MD_PATH = ROOT_DIR / "data" / "benchmark_report.md"


def compute_graph_metrics(
    pred_edges: list[tuple[str, str]],
    true_edges: list[tuple[str, str]],
) -> dict[str, float]:
    """Compute directed Precision, Recall, Structural F1, and Structural Hamming Distance (SHD)."""
    pred_set = {(u, v) for u, v in pred_edges if u != v}
    true_set = {(u, v) for u, v in true_edges if u != v}

    tp = len(pred_set & true_set)
    fp_all = pred_set - true_set
    fn_all = true_set - pred_set

    # Reversed edges count once in SHD (rather than FP + FN = 2)
    reversed_pairs = {(u, v) for (u, v) in fp_all if (v, u) in fn_all}
    pure_fp = len(fp_all) - len(reversed_pairs)
    pure_fn = len(fn_all) - len(reversed_pairs)
    shd = pure_fp + pure_fn + len(reversed_pairs)

    precision = tp / max(1, len(pred_set))
    recall = tp / max(1, len(true_set))
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "shd": float(shd),
        "reversed_edges": float(len(reversed_pairs)),
    }


def run_full_benchmark(
    seeds: tuple[int, ...] = (42, 108, 256),
    n_steps: int = 360,
    horizon: int = 20,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run deterministic multi-seed benchmark across all 4 Digital Twin domains."""
    t_start = time.perf_counter()
    methods = [
        "CausalTwin (II-DYNOTEARS + MinDo)",
        "GBDT-SHAP (Associative ML)",
        "GBDT-SHAP (Actuators-Only)",
        "VAR-Granger (Lag-Only Linear)",
        "PC-Obs (Static Observational DAG)",
    ]

    agg: dict[str, dict[str, list[float]]] = {
        m: {
            "precision": [],
            "recall": [],
            "f1": [],
            "shd": [],
            "ace_mae": [],
            "pre_risk": [],
            "oracle_post_risk": [],
            "oracle_risk_reduction": [],
            "stabilized": [],
            "backfired": [],
            "cost": [],
            "latency_ms": [],
        }
        for m in methods
    }

    per_scenario_summary: list[dict[str, Any]] = []

    for scenario_id, meta in SCENARIO_CATALOG.items():
        scen_bucket: dict[str, list[dict[str, float]]] = {m: [] for m in methods}

        for seed in seeds:
            ds = generate_twin_dataset(scenario_id, n_steps=n_steps, seed=seed, crisis_mode=True)
            true_edges = [(e["source"], e["target"]) for e in ds.ground_truth_edges]
            df = ds.telemetry
            cols = [v.name for v in ds.variables if v.name != ds.target_var]
            specs = {v.name: v for v in ds.variables}

            # Ground-truth +1 std interventional effects from the hidden physics oracle
            oracle_base = oracle_simulate_do(scenario_id, df, {}, horizon=horizon, n_mc=35, seed=seed + 500)
            pre_oracle_risk = float(oracle_base["oracle_baseline_risk"])

            oracle_plus1_effects: dict[str, float] = {}
            for c_name in cols:
                sp = specs[c_name]
                std_c = float(np.std(df[c_name].to_numpy(dtype=float)))
                v_plus = float(np.clip(float(df[c_name].iloc[-1]) + std_c, sp.min_val, sp.max_val))
                ora_c = oracle_simulate_do(
                    scenario_id, df, {c_name: v_plus}, horizon=horizon, n_mc=30, seed=seed + 700
                )
                oracle_plus1_effects[c_name] = float(ora_c["oracle_intervened_risk"] - pre_oracle_risk)

            # --- 1. CausalTwin ---
            t0 = time.perf_counter()
            ct_graph = discover_causal_graph(ds)
            ct_scm = StructuralCausalTwinModel(ds, ct_graph, n_bootstrap=12, seed=seed)
            ct_opt = optimize_minimal_intervention(ct_scm, target_risk=0.045, horizon=horizon)
            ct_ms = (time.perf_counter() - t0) * 1000.0

            ct_edges = [(e.source, e.target) for e in ct_graph.edges if e.source != e.target]
            ct_gm = compute_graph_metrics(ct_edges, true_edges)

            ct_eff_errs = []
            base_ct_sim = ct_scm.simulate_do({}, horizon=horizon, deterministic=True)
            for c_name in cols:
                sp = specs[c_name]
                std_c = float(np.std(df[c_name].to_numpy(dtype=float)))
                v_plus = float(np.clip(float(df[c_name].iloc[-1]) + std_c, sp.min_val, sp.max_val))
                sim_c = ct_scm.simulate_do({c_name: v_plus}, horizon=horizon, deterministic=True)
                pred_delta = float(sim_c["counterfactual_risk"] - base_ct_sim["baseline_forecast_risk"])
                ct_eff_errs.append(abs(pred_delta - oracle_plus1_effects[c_name]))

            ct_rec = ct_opt["recommended_intervention"]
            ct_do = ct_rec["interventions"] if ct_rec else {}
            ct_cost = float(ct_rec["normalized_cost"]) if ct_rec else 0.0
            ct_ora = oracle_simulate_do(
                scenario_id, df, ct_do, horizon=horizon, n_mc=40, seed=seed + 900, enforce_physical_actuation=True
            )
            ct_post = float(ct_ora["oracle_intervened_risk"])

            # --- 2 & 3. GBDT-SHAP (Overall & Actuators-Only) ---
            t0 = time.perf_counter()
            gbdt_res = run_gbdt_shap_baseline(ds, horizon=horizon)
            gbdt_ms = (time.perf_counter() - t0) * 1000.0
            gbdt_gm = compute_graph_metrics(gbdt_res["discovered_edges"], true_edges)
            gbdt_ace = float(np.mean([
                abs(gbdt_res["estimated_plus1std_effects"][c] - oracle_plus1_effects[c]) for c in cols
            ]))

            gbdt_ov = gbdt_res["top_overall_recommendation"]
            gbdt_ov_ora = oracle_simulate_do(
                scenario_id, df, gbdt_ov["interventions"], horizon=horizon, n_mc=40, seed=seed + 901, enforce_physical_actuation=True
            )
            gbdt_ov_post = float(gbdt_ov_ora["oracle_intervened_risk"])

            gbdt_ac = gbdt_res["top_actuator_recommendation"]
            gbdt_ac_ora = oracle_simulate_do(
                scenario_id, df, gbdt_ac["interventions"], horizon=horizon, n_mc=40, seed=seed + 902, enforce_physical_actuation=True
            )
            gbdt_ac_post = float(gbdt_ac_ora["oracle_intervened_risk"])

            # --- 4. VAR-Granger ---
            t0 = time.perf_counter()
            var_res = run_var_granger_baseline(ds, horizon=horizon)
            var_ms = (time.perf_counter() - t0) * 1000.0
            var_gm = compute_graph_metrics(var_res["discovered_edges"], true_edges)
            var_ace = float(np.mean([
                abs(var_res["estimated_plus1std_effects"][c] - oracle_plus1_effects[c]) for c in cols
            ]))
            var_rec = var_res["recommended_intervention"]
            var_ora = oracle_simulate_do(
                scenario_id, df, var_rec["interventions"] if var_rec else {}, horizon=horizon, n_mc=40, seed=seed + 903, enforce_physical_actuation=True
            )
            var_post = float(var_ora["oracle_intervened_risk"])

            # --- 5. PC-Obs ---
            t0 = time.perf_counter()
            pc_res = run_pc_observational_baseline(ds, horizon=horizon)
            pc_ms = (time.perf_counter() - t0) * 1000.0
            pc_gm = compute_graph_metrics(pc_res["discovered_edges"], true_edges)
            pc_ace = float(np.mean([
                abs(pc_res["estimated_plus1std_effects"][c] - oracle_plus1_effects[c]) for c in cols
            ]))
            pc_rec = pc_res["recommended_intervention"]
            pc_ora = oracle_simulate_do(
                scenario_id, df, pc_rec["interventions"] if pc_rec else {}, horizon=horizon, n_mc=40, seed=seed + 904, enforce_physical_actuation=True
            )
            pc_post = float(pc_ora["oracle_intervened_risk"])

            trial_records = [
                ("CausalTwin (II-DYNOTEARS + MinDo)", ct_gm, float(np.mean(ct_eff_errs)), ct_post, ct_cost, ct_ms),
                ("GBDT-SHAP (Associative ML)", gbdt_gm, gbdt_ace, gbdt_ov_post, float(gbdt_ov["normalized_cost"]), gbdt_ms),
                ("GBDT-SHAP (Actuators-Only)", gbdt_gm, gbdt_ace, gbdt_ac_post, float(gbdt_ac["normalized_cost"]), gbdt_ms),
                ("VAR-Granger (Lag-Only Linear)", var_gm, var_ace, var_post, float(var_rec["normalized_cost"]) if var_rec else 0.0, var_ms),
                ("PC-Obs (Static Observational DAG)", pc_gm, pc_ace, pc_post, float(pc_rec["normalized_cost"]) if pc_rec else 0.0, pc_ms),
            ]

            for m_name, gm, ace, post_r, cost_v, lat_v in trial_records:
                rec_entry = {
                    "precision": gm["precision"],
                    "recall": gm["recall"],
                    "f1": gm["f1"],
                    "shd": gm["shd"],
                    "ace_mae": ace,
                    "pre_risk": pre_oracle_risk,
                    "oracle_post_risk": post_r,
                    "oracle_risk_reduction": pre_oracle_risk - post_r,
                    "stabilized": 1.0 if post_r <= 0.20 else 0.0,
                    "backfired": 1.0 if post_r > pre_oracle_risk + 0.02 else 0.0,
                    "cost": cost_v,
                    "latency_ms": lat_v,
                }
                scen_bucket[m_name].append(rec_entry)
                for k_metric, val_m in rec_entry.items():
                    agg[m_name][k_metric].append(val_m)

        scen_methods_out = []
        for m_name in methods:
            rows_m = scen_bucket[m_name]
            scen_methods_out.append({
                "method": m_name,
                "structural_f1": round(float(np.mean([r["f1"] for r in rows_m])), 3),
                "shd": round(float(np.mean([r["shd"] for r in rows_m])), 2),
                "ace_mae": round(float(np.mean([r["ace_mae"] for r in rows_m])), 4),
                "pre_intervention_risk": round(float(np.mean([r["pre_risk"] for r in rows_m])), 4),
                "oracle_post_risk": round(float(np.mean([r["oracle_post_risk"] for r in rows_m])), 4),
                "stabilization_rate_pct": round(float(np.mean([r["stabilized"] for r in rows_m])) * 100.0, 1),
                "backfire_rate_pct": round(float(np.mean([r["backfired"] for r in rows_m])) * 100.0, 1),
            })

        per_scenario_summary.append({
            "scenario_id": scenario_id,
            "name": meta["name"],
            "domain": meta["domain"],
            "results": scen_methods_out,
        })

    overall_table: list[dict[str, Any]] = []
    for m_name in methods:
        b = agg[m_name]
        overall_table.append({
            "method": m_name,
            "edge_precision": round(float(np.mean(b["precision"])), 3),
            "edge_recall": round(float(np.mean(b["recall"])), 3),
            "structural_f1": round(float(np.mean(b["f1"])), 3),
            "shd": round(float(np.mean(b["shd"])), 2),
            "ace_mae": round(float(np.mean(b["ace_mae"])), 4),
            "pre_intervention_risk_pct": round(float(np.mean(b["pre_risk"])) * 100.0, 1),
            "oracle_post_risk_pct": round(float(np.mean(b["oracle_post_risk"])) * 100.0, 1),
            "oracle_risk_reduction_pct": round(float(np.mean(b["oracle_risk_reduction"])) * 100.0, 1),
            "stabilization_success_pct": round(float(np.mean(b["stabilized"])) * 100.0, 1),
            "catastrophic_backfire_pct": round(float(np.mean(b["backfired"])) * 100.0, 1),
            "mean_intervention_cost": round(float(np.mean(b["cost"])), 3),
            "mean_latency_ms": round(float(np.mean(b["latency_ms"])), 1),
        })

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "domains_evaluated": len(SCENARIO_CATALOG),
            "seeds": list(seeds),
            "total_episodes": len(SCENARIO_CATALOG) * len(seeds),
            "ticks_per_episode": n_steps,
            "counterfactual_horizon": horizon,
            "safe_risk_threshold": 0.20,
            "total_benchmark_runtime_sec": round(time.perf_counter() - t_start, 2),
        },
        "overall_comparison": overall_table,
        "per_domain_breakdown": per_scenario_summary,
    }

    if save_artifacts:
        BENCHMARK_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        BENCHMARK_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        BENCHMARK_MD_PATH.write_text(_render_markdown_report(report), encoding="utf-8")

    return report


def _render_markdown_report(report: dict[str, Any]) -> str:
    proto = report["protocol"]
    lines = [
        "# CausalTwin Reproducible Evaluation & Baseline Benchmark Report",
        "",
        f"- **Generated At:** `{report['generated_at']}`",
        f"- **Evaluation Protocol:** {proto['domains_evaluated']} Dynamical Twin Domains × {len(proto['seeds'])} Seeds = **{proto['total_episodes']} Crisis Episodes** ({proto['ticks_per_episode']} ticks/episode, horizon $H={proto['counterfactual_horizon']}$)",
        f"- **Oracle Evaluation:** Every recommended intervention is executed directly inside the **hidden Ground-Truth Differential/Difference Physics Simulator** (`oracle_simulate_do`) to measure true causal remediation vs. correlation traps.",
        "",
        "## 1. Aggregate Performance Across All Domains",
        "",
        "| Method | Edge Precision | Edge Recall | Structural F1 ↑ | SHD ↓ | ACE-MAE ↓ | Pre-Risk | True Oracle Post-Risk ↓ | Crisis Stabilized (≤20%) ↑ | Backfire Rate ↓ | Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["overall_comparison"]:
        lines.append(
            f"| **{row['method']}** | {row['edge_precision']:.3f} | {row['edge_recall']:.3f} | "
            f"**{row['structural_f1']:.3f}** | {row['shd']:.2f} | {row['ace_mae']:.4f} | "
            f"{row['pre_intervention_risk_pct']:.1f}% | **{row['oracle_post_risk_pct']:.1f}%** | "
            f"**{row['stabilization_success_pct']:.1f}%** | {row['catastrophic_backfire_pct']:.1f}% | "
            f"{row['mean_latency_ms']:.1f} |"
        )

    lines.extend(["", "## 2. Per-Domain Breakdown", ""])
    for dom in report["per_domain_breakdown"]:
        lines.append(f"### {dom['name']} (`{dom['domain']}`)")
        lines.append("")
        lines.append("| Method | Structural F1 ↑ | SHD ↓ | ACE-MAE ↓ | Pre-Risk | Oracle Post-Risk ↓ | Stabilized ↑ | Backfire ↓ |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in dom["results"]:
            lines.append(
                f"| {r['method']} | {r['structural_f1']:.3f} | {r['shd']:.2f} | {r['ace_mae']:.4f} | "
                f"{r['pre_intervention_risk']*100:.1f}% | {r['oracle_post_risk']*100:.1f}% | "
                f"{r['stabilization_rate_pct']:.1f}% | {r['backfire_rate_pct']:.1f}% |"
            )
        lines.append("")

    return "\n".join(lines)


def load_or_run_benchmark() -> dict[str, Any]:
    if BENCHMARK_JSON_PATH.exists():
        return json.loads(BENCHMARK_JSON_PATH.read_text(encoding="utf-8"))
    return run_full_benchmark()
