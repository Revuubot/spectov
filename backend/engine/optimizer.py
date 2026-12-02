"""MinDo: Constrained Minimum-Intervention Counterfactual Optimizer & Trap Detector.

Finds the smallest, sparse, physically feasible actuator adjustment `Δu*` that drives
counterfactual failure probability below `target_risk` while flagging:
1. Epiphenomenal Symptom Traps (high correlation with failure, ~0% causal effect).
2. Feedback Compensator Backfire Traps (high positive correlation with failure because a
   safety loop ramps up during crises, where reducing the variable worsens failure).
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from backend.engine.scm import StructuralCausalTwinModel


def optimize_minimal_intervention(
    scm: StructuralCausalTwinModel,
    target_risk: float = 0.045,
    horizon: int = 20,
) -> dict[str, Any]:
    """Solve sparse minimum-cost counterfactual intervention problem over controllable variables."""
    df = scm.dataset.telemetry
    current_vals = {c: float(df[c].iloc[-1]) for c in scm.cols}
    base_risk = scm.fast_deterministic_risk({}, horizon=horizon)

    controllable_specs = [
        v for v in scm.dataset.variables
        if v.controllable and v.name != scm.dataset.target_var
    ]

    candidates: list[dict[str, Any]] = []

    # 1. Evaluate optimal single-actuator interventions (|I| = 1)
    single_best_vals: dict[str, tuple[float, float]] = {}
    for spec in controllable_specs:
        cur = current_vals[spec.name]
        span = max(1e-4, spec.max_val - spec.min_val)

        def single_obj(val: float) -> float:
            r = scm.fast_deterministic_risk({spec.name: float(val)}, horizon=horizon)
            norm_effort = spec.cost_weight * abs(val - cur) / span
            shortfall = max(0.0, r - target_risk)
            return norm_effort + 28.0 * (shortfall ** 2) + 0.35 * r

        grid = np.linspace(spec.min_val, spec.max_val, 11)
        grid_scores = [single_obj(float(g)) for g in grid]
        best_g = float(grid[int(np.argmin(grid_scores))])
        lo_b = max(spec.min_val, best_g - 0.18 * span)
        hi_b = min(spec.max_val, best_g + 0.18 * span)
        res = minimize_scalar(single_obj, bounds=(lo_b, hi_b), method="bounded", options={"maxiter": 22})
        opt_val = float(res.x)
        single_best_vals[spec.name] = (opt_val, float(res.fun))

        # Full stochastic ensemble validation on candidate optimum
        full_sim = scm.simulate_do({spec.name: opt_val}, horizon=horizon, deterministic=False)
        cf_risk = float(full_sim["counterfactual_risk"])
        delta_val = opt_val - cur
        pct_param_delta = (delta_val / (abs(cur) + 1e-6)) * 100.0
        effort_pct = (abs(delta_val) / span) * 100.0

        if abs(delta_val) / span > 0.01 and (base_risk - cf_risk) > 0.015:
            candidates.append({
                "rank": 0,
                "cardinality": 1,
                "interventions": {spec.name: round(opt_val, 3)},
                "changes": [
                    {
                        "variable": spec.name,
                        "label": spec.label,
                        "unit": spec.unit,
                        "current_value": round(cur, 3),
                        "recommended_value": round(opt_val, 3),
                        "absolute_delta": round(delta_val, 3),
                        "pct_delta": round(pct_param_delta, 1),
                        "range_effort_pct": round(effort_pct, 1),
                    }
                ],
                "baseline_risk": round(base_risk, 4),
                "post_intervention_risk": round(cf_risk, 4),
                "risk_ci90": full_sim["counterfactual_risk_ci90"],
                "absolute_risk_reduction": round(base_risk - cf_risk, 4),
                "relative_risk_reduction_pct": full_sim["relative_risk_reduction_pct"],
                "normalized_cost": round(spec.cost_weight * (abs(delta_val) / span), 4),
                "meets_safety_target": cf_risk <= target_risk + 0.02,
                "causal_paths": full_sim["active_causal_paths"],
            })

    # 2. Evaluate synergistic 2-actuator interventions (|I| = 2) for minimal-perturbation Pareto
    sparsity_penalty = 0.045
    for sp1, sp2 in combinations(controllable_specs, 2):
        cur1, cur2 = current_vals[sp1.name], current_vals[sp2.name]
        span1 = max(1e-4, sp1.max_val - sp1.min_val)
        span2 = max(1e-4, sp2.max_val - sp2.min_val)

        def pair_obj(u_vec: np.ndarray) -> float:
            v1 = float(np.clip(u_vec[0], sp1.min_val, sp1.max_val))
            v2 = float(np.clip(u_vec[1], sp2.min_val, sp2.max_val))
            r = scm.fast_deterministic_risk({sp1.name: v1, sp2.name: v2}, horizon=horizon)
            effort = (
                sp1.cost_weight * abs(v1 - cur1) / span1
                + sp2.cost_weight * abs(v2 - cur2) / span2
                + 0.20 * (((v1 - cur1) / span1) ** 2 + ((v2 - cur2) / span2) ** 2)
            )
            shortfall = max(0.0, r - target_risk)
            return effort + sparsity_penalty + 45.0 * (shortfall ** 2) + 0.45 * r

        # Coarse 5x5 global grid scan + Nelder-Mead local refinement to escape sigmoid plateaus
        g1_vals = np.linspace(sp1.min_val, sp1.max_val, 5)
        g2_vals = np.linspace(sp2.min_val, sp2.max_val, 5)
        best_init = np.array([
            0.35 * cur1 + 0.65 * single_best_vals[sp1.name][0],
            0.35 * cur2 + 0.65 * single_best_vals[sp2.name][0],
        ], dtype=float)
        best_init_score = pair_obj(best_init)
        for g1 in g1_vals:
            for g2 in g2_vals:
                cand_pt = np.array([float(g1), float(g2)], dtype=float)
                sc = pair_obj(cand_pt)
                if sc < best_init_score:
                    best_init_score = sc
                    best_init = cand_pt

        res_pair = minimize(
            pair_obj,
            x0=best_init,
            method="Nelder-Mead",
            options={"maxiter": 38, "xatol": 1e-2, "fatol": 1e-3},
        )
        v1_opt = float(np.clip(res_pair.x[0], sp1.min_val, sp1.max_val))
        v2_opt = float(np.clip(res_pair.x[1], sp2.min_val, sp2.max_val))

        if abs(v1_opt - cur1) / span1 < 0.015 or abs(v2_opt - cur2) / span2 < 0.015:
            continue

        full_sim = scm.simulate_do(
            {sp1.name: v1_opt, sp2.name: v2_opt}, horizon=horizon, deterministic=False
        )
        cf_risk = float(full_sim["counterfactual_risk"])
        if (base_risk - cf_risk) <= 0.03:
            continue

        d1, d2 = v1_opt - cur1, v2_opt - cur2
        norm_cost = (
            sp1.cost_weight * abs(d1) / span1
            + sp2.cost_weight * abs(d2) / span2
            + sparsity_penalty
        )
        candidates.append({
            "rank": 0,
            "cardinality": 2,
            "interventions": {sp1.name: round(v1_opt, 3), sp2.name: round(v2_opt, 3)},
            "changes": [
                {
                    "variable": sp1.name,
                    "label": sp1.label,
                    "unit": sp1.unit,
                    "current_value": round(cur1, 3),
                    "recommended_value": round(v1_opt, 3),
                    "absolute_delta": round(d1, 3),
                    "pct_delta": round((d1 / (abs(cur1) + 1e-6)) * 100.0, 1),
                    "range_effort_pct": round((abs(d1) / span1) * 100.0, 1),
                },
                {
                    "variable": sp2.name,
                    "label": sp2.label,
                    "unit": sp2.unit,
                    "current_value": round(cur2, 3),
                    "recommended_value": round(v2_opt, 3),
                    "absolute_delta": round(d2, 3),
                    "pct_delta": round((d2 / (abs(cur2) + 1e-6)) * 100.0, 1),
                    "range_effort_pct": round((abs(d2) / span2) * 100.0, 1),
                },
            ],
            "baseline_risk": round(base_risk, 4),
            "post_intervention_risk": round(cf_risk, 4),
            "risk_ci90": full_sim["counterfactual_risk_ci90"],
            "absolute_risk_reduction": round(base_risk - cf_risk, 4),
            "relative_risk_reduction_pct": full_sim["relative_risk_reduction_pct"],
            "normalized_cost": round(norm_cost, 4),
            "meets_safety_target": cf_risk <= target_risk + 0.02,
            "causal_paths": full_sim["active_causal_paths"],
        })

    # Rank candidates: prioritize meeting upper-CI safety (<20% P90 & mean <= target_risk+0.03), then lowest cost
    candidates.sort(
        key=lambda c: (
            0 if (c["meets_safety_target"] and c["risk_ci90"][1] <= 0.20) else (1 if c["meets_safety_target"] else 2),
            c["normalized_cost"] + (3.0 * c["post_intervention_risk"] if not c["meets_safety_target"] else 0.45 * c["post_intervention_risk"]),
        )
    )
    for idx, c in enumerate(candidates):
        c["rank"] = idx + 1

    # 3. Detect & Quantify Correlation Traps (Symptom Traps + Feedback Compensator Backfire Traps!)
    node_meta = {n["id"]: n for n in scm.graph.nodes}
    correlation_traps: list[dict[str, Any]] = []
    for node_id, ninfo in node_meta.items():
        if node_id == scm.dataset.target_var or ninfo["controllable"]:
            continue
        r_fail = float(ninfo["corr_with_failure"])
        if abs(r_fail) < 0.35:
            continue

        spec = scm.var_specs[node_id]
        cur = current_vals[node_id]
        span = max(1e-4, spec.max_val - spec.min_val)
        # Naive associative intuition: if r_fail > 0, an operator/ML heuristic tries to
        # suppress/lower the variable toward its minimum; if r_fail < 0, raise toward maximum.
        test_val = float(
            np.clip(
                spec.min_val + 0.08 * span if r_fail > 0 else spec.max_val - 0.08 * span,
                spec.min_val,
                spec.max_val,
            )
        )
        trap_sim = scm.simulate_do({node_id: test_val}, horizon=horizon, deterministic=False)
        paired_base = float(trap_sim["baseline_forecast_risk"])
        cf_r = float(trap_sim["counterfactual_risk"])
        risk_change = cf_r - paired_base  # negative = helped, 0.0 = useless symptom, positive = BACKFIRED!

        if abs(risk_change) < 0.008 and not ninfo["has_causal_path_to_failure"]:
            correlation_traps.append({
                "variable": node_id,
                "label": spec.label,
                "trap_type": "epiphenomenon_symptom",
                "corr_with_failure": round(r_fail, 3),
                "tested_do_value": round(test_val, 2),
                "current_value": round(cur, 2),
                "unit": spec.unit,
                "baseline_risk": round(paired_base, 4),
                "counterfactual_risk": round(cf_r, 4),
                "risk_delta": round(risk_change, 4),
                "verdict": (
                    f"Changing {spec.label} produces negligible causal improvement "
                    f"(ΔRisk = {risk_change * 100:+.1f}%) despite r = {r_fail:+.2f} correlation—pure downstream symptom."
                ),
            })
        elif risk_change >= 0.010:
            correlation_traps.append({
                "variable": node_id,
                "label": spec.label,
                "trap_type": "feedback_compensator_backfire",
                "corr_with_failure": round(r_fail, 3),
                "tested_do_value": round(test_val, 2),
                "current_value": round(cur, 2),
                "unit": spec.unit,
                "baseline_risk": round(paired_base, 4),
                "counterfactual_risk": round(cf_r, 4),
                "risk_delta": round(risk_change, 4),
                "verdict": (
                    f"DANGER: {spec.label} correlates with failure (r = {r_fail:+.2f}) ONLY because it "
                    f"activates to fight rising stress. Suppressing it BACKFIRES (Risk {paired_base*100:.1f}% → {cf_r*100:.1f}%)."
                ),
            })

    best_rec = candidates[0] if candidates else None
    pareto_points = [
        {
            "label": " + ".join(f"{ch['label']} ({ch['pct_delta']:+.1f}%)" for ch in c["changes"]),
            "cardinality": c["cardinality"],
            "normalized_cost": c["normalized_cost"],
            "post_risk_pct": round(c["post_intervention_risk"] * 100.0, 2),
            "risk_reduction_pct": round(c["absolute_risk_reduction"] * 100.0, 2),
            "meets_safety_target": c["meets_safety_target"],
        }
        for c in candidates[:6]
    ]

    return {
        "target_safe_threshold": target_risk,
        "baseline_forecast_risk": round(base_risk, 4),
        "recommended_intervention": best_rec,
        "alternative_interventions": candidates[1:6],
        "pareto_frontier": pareto_points,
        "correlation_traps": correlation_traps,
    }
