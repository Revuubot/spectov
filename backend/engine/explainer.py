"""Confidence & Explanation Layer for CausalTwin.

Compiles a deterministic, verifiable mathematical audit explanation from the
discovered Structural Causal Model, counterfactual `do()` intervals, and MinDo
optimizer, with optional Groq LLM executive briefing enrichment and seamless
offline fallback.
"""

from __future__ import annotations

import logging
from typing import Any

from backend.config import settings
from backend.engine.discovery import DiscoveredCausalGraph
from backend.scenarios.twins import TwinScenarioDataset

logger = logging.getLogger(__name__)


def build_explanation_layer(
    dataset: TwinScenarioDataset,
    graph: DiscoveredCausalGraph,
    optimization: dict[str, Any],
    gbdt_baseline: dict[str, Any],
) -> dict[str, Any]:
    """Generate transparent causal explanation, confidence breakdown, and contrast summary."""
    rec = optimization.get("recommended_intervention")
    traps = optimization.get("correlation_traps", [])
    base_risk = float(optimization.get("baseline_forecast_risk", 0.0))

    label_map = {v.name: v.label for v in dataset.variables}

    # Build primary counterfactual headline directly in the style required by SNH-AI-01
    if rec:
        action_clauses = []
        for ch in rec["changes"]:
            verb = "Increasing" if ch["pct_delta"] >= 0 else "Reducing"
            action_clauses.append(
                f"{verb} {ch['label']} by {abs(ch['pct_delta']):.1f}% "
                f"({ch['current_value']:.2f} → {ch['recommended_value']:.2f} {ch['unit']})"
            )
        action_str = " and ".join(action_clauses)
        post_risk = rec["post_intervention_risk"]
        ci_lo, ci_hi = rec["risk_ci90"]
        abs_drop = rec["absolute_risk_reduction"] * 100.0

        trap_clause = ""
        symptom_traps = [t for t in traps if t["trap_type"] == "epiphenomenon_symptom"]
        backfire_traps = [t for t in traps if t["trap_type"] == "feedback_compensator_backfire"]
        if symptom_traps:
            st = symptom_traps[0]
            trap_clause = (
                f", whereas modifying {st['label']} (r = {st['corr_with_failure']:+.2f}) "
                f"produces negligible causal improvement ({st['risk_delta'] * 100:+.1f}%)"
            )
        if backfire_traps:
            bt = backfire_traps[0]
            trap_clause += (
                f" and suppressing {bt['label']} (r = {bt['corr_with_failure']:+.2f}) "
                f"actually worsens failure risk to {bt['counterfactual_risk'] * 100:.1f}%."
            )
        else:
            trap_clause += "."

        headline = (
            f"{action_str} is predicted via do()-calculus to reduce failure probability by "
            f"{abs_drop:.1f} percentage points (from {base_risk * 100:.1f}% to {post_risk * 100:.1f}%, "
            f"90% CI [{ci_lo * 100:.1f}%, {ci_hi * 100:.1f}%]){trap_clause}"
        )
    else:
        headline = (
            f"System baseline failure hazard is {base_risk * 100:.1f}%. "
            "No further actuator intervention is required within current safety thresholds."
        )

    # Trace root-to-failure causal chains
    causal_chains: list[str] = []
    if rec and rec.get("causal_paths"):
        for path in rec["causal_paths"][:4]:
            pretty = " → ".join(label_map.get(p, p) for p in path)
            causal_chains.append(pretty)

    # Contrast against conventional Associative ML (GBDT-SHAP)
    gbdt_top = gbdt_baseline.get("top_overall_recommendation", {})
    gbdt_var_label = gbdt_top.get("label", "correlated feature")
    associative_contrast = (
        f"A conventional Gradient Boosted / SHAP model flags '{gbdt_var_label}' as a top "
        f"predictive driver based on observational association P(Failure | X), failing to "
        f"separate upstream controllable root causes from downstream mediators, symptoms, "
        f"and active safety compensators."
    )

    # Overall epistemic confidence score
    edge_conf = float(graph.structural_stability)
    ci_span = (
        (rec["risk_ci90"][1] - rec["risk_ci90"][0]) if rec else 0.12
    )
    ci_tightness = max(0.35, 1.0 - 1.4 * ci_span)
    overall_confidence = round(0.55 * edge_conf + 0.45 * ci_tightness, 3)

    # Optional Groq LLM Executive Synthesis (strictly non-blocking & fallback-safe)
    llm_narrative = None
    narrative_source = "deterministic_causal_compiler"
    if settings.groq_api_key:
        try:
            from groq import Groq

            client = Groq(api_key=settings.groq_api_key, timeout=4.0)
            prompt = (
                f"You are Principal Reliability Engineer reviewing CausalTwin output for {dataset.name}.\n"
                f"Verified Causal Headline: {headline}\n"
                f"Causal Chains: {'; '.join(causal_chains)}\n"
                "Write a crisp 3-sentence technical briefing explaining the root mechanism and exact action. "
                "Do not alter any numbers."
            )
            resp = client.chat.completions.create(
                model=settings.groq_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=180,
            )
            llm_narrative = resp.choices[0].message.content.strip()
            narrative_source = f"groq:{settings.groq_model}"
        except Exception as exc:
            logger.warning("Groq optional narrative unavailable, using deterministic compiler: %s", exc)

    if not llm_narrative:
        chain_text = (
            f" Propagation follows the verified structural pathways: {'; '.join(causal_chains)}."
            if causal_chains
            else ""
        )
        llm_narrative = f"{headline}{chain_text} {associative_contrast}"

    return {
        "headline": headline,
        "executive_briefing": llm_narrative,
        "narrative_source": narrative_source,
        "verified_causal_chains": causal_chains,
        "associative_ml_contrast": associative_contrast,
        "confidence_breakdown": {
            "overall_confidence": overall_confidence,
            "graph_bootstrap_stability": edge_conf,
            "counterfactual_interval_tightness": round(ci_tightness, 3),
            "dag_acyclicity_residual": graph.acyclicity_residual,
        },
    }
