"""Conventional ML and Time-Series Baselines for Rigorous Head-to-Head Comparison.

Implements three authentic, widely used baselines on the exact same observable data:
1. `GBDT-SHAP`: Gradient Boosted Decision Tree failure predictor + local Shapley/permutation
   attribution & associative intervention selection (`P(Y | X)` without causal propagation).
2. `VAR-Granger`: Multi-variable Vector Autoregression with Granger F-test edge discovery
   and linear lagged rollout (`X_t = c + A X_{t-1}`), lacking instantaneous DAG `W_0`.
3. `PC-Obs`: Constraint-based observational partial-correlation skeleton + v-structure
   collider orientation without lag SVAR or operational event invariance.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import networkx as nx
import numpy as np
from scipy.stats import f as f_dist
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV

from backend.scenarios.twins import TwinScenarioDataset


def run_gbdt_shap_baseline(
    dataset: TwinScenarioDataset,
    horizon: int = 20,
) -> dict[str, Any]:
    """Associative Predictive ML Baseline (`P(Y | X)` via GradientBoostingRegressor)."""
    df = dataset.telemetry
    target = dataset.target_var
    feature_specs = [v for v in dataset.variables if v.name != target]
    feat_names = [v.name for v in feature_specs]

    X = df[feat_names].to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=float)

    gbdt = GradientBoostingRegressor(
        n_estimators=90, max_depth=3, learning_rate=0.06, random_state=42
    )
    gbdt.fit(X, y)

    x_now = X[-1].copy()
    x_baseline_med = np.median(X[: max(20, dataset.crisis_start_tick)], axis=0)
    pred_now = float(np.clip(gbdt.predict(x_now.reshape(1, -1))[0], 0.005, 0.995))

    # Local interventional-ignorant feature attribution (SHAP/counterfactual-feature style:
    # replace feature_i with its healthy baseline median while holding other columns fixed!)
    attributions: list[dict[str, Any]] = []
    implied_edges: list[tuple[str, str]] = []

    for i, sp in enumerate(feature_specs):
        x_cf = x_now.copy()
        x_cf[i] = x_baseline_med[i]
        pred_cf = float(np.clip(gbdt.predict(x_cf.reshape(1, -1))[0], 0.005, 0.995))
        attrib_drop = pred_now - pred_cf
        imp = float(gbdt.feature_importances_[i])
        r_corr = float(np.corrcoef(X[:, i], y)[0, 1])

        if imp > 0.045 or abs(r_corr) > 0.45:
            implied_edges.append((sp.name, target))

        # Naive associative recommendation direction: push variable opposite its correlation with failure
        span = sp.max_val - sp.min_val
        naive_step = (-0.28 if r_corr >= 0 else 0.28) * span
        proposed_val = float(np.clip(x_now[i] + naive_step, sp.min_val, sp.max_val))
        x_prop = x_now.copy()
        x_prop[i] = proposed_val
        pred_prop = float(np.clip(gbdt.predict(x_prop.reshape(1, -1))[0], 0.005, 0.995))

        attributions.append({
            "variable": sp.name,
            "label": sp.label,
            "controllable": sp.controllable,
            "feature_importance": round(imp, 4),
            "shap_like_drop": round(attrib_drop, 4),
            "correlation": round(r_corr, 3),
            "proposed_value": round(proposed_val, 3),
            "current_value": round(float(x_now[i]), 3),
            "predicted_post_risk": round(pred_prop, 4),
            "cost": round(sp.cost_weight * abs(proposed_val - x_now[i]) / max(1e-4, span), 4),
        })

    # Rank by GBDT's combined tree importance + associative correlation magnitude
    # Note: Associative ML routinely ranks downstream symptoms / mediators / feedback loops first!
    attributions.sort(
        key=lambda a: (a["feature_importance"] + 0.35 * abs(a["correlation"]) + 0.5 * max(0.0, a["shap_like_drop"])),
        reverse=True,
    )
    top_unconstrained = attributions[0]

    # Also compute what GBDT picks if restricted strictly to controllable actuators
    ctrl_attribs = [a for a in attributions if a["controllable"]]
    top_ctrl = ctrl_attribs[0] if ctrl_attribs else top_unconstrained

    # Estimate pairwise associative effects `E[Y | X_k = x_k + 1 std]` holding other features fixed
    estimated_effects: dict[str, float] = {}
    for i, sp in enumerate(feature_specs):
        std_i = float(np.std(X[:, i]))
        x_plus = x_now.copy()
        x_plus[i] = float(np.clip(x_now[i] + std_i, sp.min_val, sp.max_val))
        p_plus = float(np.clip(gbdt.predict(x_plus.reshape(1, -1))[0], 0.005, 0.995))
        estimated_effects[sp.name] = p_plus - pred_now

    return {
        "method": "GBDT-SHAP (Associative ML)",
        "discovered_edges": implied_edges,
        "baseline_predicted_risk": round(pred_now, 4),
        "top_overall_recommendation": {
            "interventions": {top_unconstrained["variable"]: top_unconstrained["proposed_value"]},
            "variable": top_unconstrained["variable"],
            "label": top_unconstrained["label"],
            "predicted_risk": top_unconstrained["predicted_post_risk"],
            "normalized_cost": top_unconstrained["cost"],
        },
        "top_actuator_recommendation": {
            "interventions": {top_ctrl["variable"]: top_ctrl["proposed_value"]},
            "variable": top_ctrl["variable"],
            "label": top_ctrl["label"],
            "predicted_risk": top_ctrl["predicted_post_risk"],
            "normalized_cost": top_ctrl["cost"],
        },
        "feature_ranking": attributions[:6],
        "estimated_plus1std_effects": estimated_effects,
    }


def run_var_granger_baseline(
    dataset: TwinScenarioDataset,
    horizon: int = 20,
) -> dict[str, Any]:
    """Multi-variable lag-1 Vector Autoregression (`VAR(1)`) + Granger F-test baseline."""
    df = dataset.telemetry
    cols = [v.name for v in dataset.variables]
    specs = {v.name: v for v in dataset.variables}
    target = dataset.target_var
    t_idx = cols.index(target)

    X_raw = df[cols].to_numpy(dtype=float)
    n, d = X_raw.shape[0] - 1, X_raw.shape[1]
    Y_curr = X_raw[1:]
    X_prev = X_raw[:-1]

    # Fit VAR(1) with intercept
    X_aug = np.column_stack([np.ones(n), X_prev])
    reg = 1e-3 * np.eye(d + 1)
    reg[0, 0] = 0.0
    B_full = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ Y_curr)  # (d+1, d)
    intercept = B_full[0]
    A_var = B_full[1:]  # A_var[i, j] => i(t-1) -> j(t)

    discovered_edges: list[tuple[str, str]] = []
    A_masked = np.zeros_like(A_var)
    for j in range(d):
        A_masked[j, j] = A_var[j, j]
        res_full = Y_curr[:, j] - X_aug @ B_full[:, j]
        rss_full = float(np.dot(res_full, res_full)) + 1e-12
        df_den = max(5, n - (d + 1))

        for i in range(d):
            if i == j:
                continue
            keep_cols = [0] + [k + 1 for k in range(d) if k != i]
            X_red = X_aug[:, keep_cols]
            reg_r = 1e-3 * np.eye(len(keep_cols))
            reg_r[0, 0] = 0.0
            b_red = np.linalg.solve(X_red.T @ X_red + reg_r, X_red.T @ Y_curr[:, j])
            res_red = Y_curr[:, j] - X_red @ b_red
            rss_red = float(np.dot(res_red, res_red)) + 1e-12
            f_stat = max(0.0, (rss_red - rss_full) / (rss_full / df_den))
            p_val = float(1.0 - f_dist.cdf(f_stat, 1, df_den))
            if p_val < 0.015:
                discovered_edges.append((cols[i], cols[j]))
                A_masked[i, j] = A_var[i, j]

    def var_rollout(do_map: dict[str, float]) -> float:
        state = X_raw[-1].copy()
        risks = []
        for _ in range(horizon):
            nxt = intercept + state @ A_masked
            for k_idx, c_name in enumerate(cols):
                sp = specs[c_name]
                if c_name in do_map:
                    nxt[k_idx] = do_map[c_name]
                else:
                    nxt[k_idx] = float(np.clip(nxt[k_idx], sp.min_val, sp.max_val))
            state = nxt
            risks.append(float(np.clip(state[t_idx], 0.005, 0.995)))
        return float(np.mean(risks[-5:]))

    base_risk = var_rollout({})
    estimated_effects: dict[str, float] = {}
    for c_name in cols:
        if c_name == target:
            continue
        sp = specs[c_name]
        std_c = float(np.std(df[c_name].to_numpy(dtype=float)))
        v_plus = float(np.clip(float(df[c_name].iloc[-1]) + std_c, sp.min_val, sp.max_val))
        estimated_effects[c_name] = var_rollout({c_name: v_plus}) - base_risk

    # Search best single controllable intervention according to VAR(1)
    best_act = None
    for sp in dataset.variables:
        if not sp.controllable or sp.name == target:
            continue
        cur = float(df[sp.name].iloc[-1])
        span = max(1e-4, sp.max_val - sp.min_val)
        grid = np.linspace(sp.min_val, sp.max_val, 15)
        for g in grid:
            r = var_rollout({sp.name: float(g)})
            cost = sp.cost_weight * abs(float(g) - cur) / span
            score = cost + 18.0 * max(0.0, r - 0.16) ** 2 + 0.4 * r
            if best_act is None or score < best_act["score"]:
                best_act = {
                    "score": score,
                    "interventions": {sp.name: round(float(g), 3)},
                    "variable": sp.name,
                    "label": sp.label,
                    "predicted_risk": round(r, 4),
                    "normalized_cost": round(cost, 4),
                }

    return {
        "method": "VAR-Granger (Lag-Only Linear)",
        "discovered_edges": discovered_edges,
        "baseline_predicted_risk": round(base_risk, 4),
        "recommended_intervention": best_act,
        "estimated_plus1std_effects": estimated_effects,
    }


def run_pc_observational_baseline(
    dataset: TwinScenarioDataset,
    horizon: int = 20,
) -> dict[str, Any]:
    """Observational Constraint-Based PC Skeleton + Collider Orientation Baseline."""
    df = dataset.telemetry
    cols = [v.name for v in dataset.variables]
    specs = {v.name: v for v in dataset.variables}
    target = dataset.target_var

    X = df[cols].to_numpy(dtype=float)
    X_std = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-8)
    d = len(cols)

    # 1. Undirected skeleton via depth-0 and depth-1 partial correlation tests
    adj = np.zeros((d, d), dtype=bool)
    sep_sets: dict[tuple[int, int], set[int]] = {}
    corr = np.corrcoef(X_std.T)

    for i in range(d):
        for j in range(i + 1, d):
            if abs(corr[i, j]) >= 0.18:
                adj[i, j] = adj[j, i] = True
            else:
                sep_sets[(i, j)] = set()
                sep_sets[(j, i)] = set()

    # Depth-1 conditioning
    for i in range(d):
        for j in range(i + 1, d):
            if not adj[i, j]:
                continue
            neighbors = [k for k in range(d) if k not in (i, j) and (adj[i, k] or adj[j, k])]
            for k in neighbors:
                z = X_std[:, [k]]
                gram = z.T @ z + 1e-4 * np.eye(1)
                ri = X_std[:, i] - z @ np.linalg.solve(gram, z.T @ X_std[:, i])
                rj = X_std[:, j] - z @ np.linalg.solve(gram, z.T @ X_std[:, j])
                pcorr = float(np.dot(ri, rj) / (np.linalg.norm(ri) * np.linalg.norm(rj) + 1e-12))
                if abs(pcorr) < 0.13:
                    adj[i, j] = adj[j, i] = False
                    sep_sets[(i, j)] = {k}
                    sep_sets[(j, i)] = {k}
                    break

    # Depth-2 conditioning
    for i in range(d):
        for j in range(i + 1, d):
            if not adj[i, j]:
                continue
            neighbors = [k for k in range(d) if k not in (i, j) and adj[i, k]]
            for k1, k2 in combinations(neighbors[:6], 2):
                z = X_std[:, [k1, k2]]
                gram = z.T @ z + 1e-4 * np.eye(2)
                ri = X_std[:, i] - z @ np.linalg.solve(gram, z.T @ X_std[:, i])
                rj = X_std[:, j] - z @ np.linalg.solve(gram, z.T @ X_std[:, j])
                pcorr = float(np.dot(ri, rj) / (np.linalg.norm(ri) * np.linalg.norm(rj) + 1e-12))
                if abs(pcorr) < 0.13:
                    adj[i, j] = adj[j, i] = False
                    sep_sets[(i, j)] = {k1, k2}
                    sep_sets[(j, i)] = {k1, k2}
                    break

    # 2. Orient v-structures i -> k <- j where i, j non-adjacent and k not in sep(i, j)
    directed = np.zeros((d, d), dtype=bool)
    for k in range(d):
        nbrs = [i for i in range(d) if adj[i, k]]
        for i, j in combinations(nbrs, 2):
            if not adj[i, j]:
                if k not in sep_sets.get((i, j), set()):
                    directed[i, k] = True
                    directed[j, k] = True

    # Arbitrarily orient remaining undirected Markov-equivalent edges by index/variance order
    # (illustrating classical Markov equivalence ambiguity without time lags or event invariance!)
    G = nx.DiGraph()
    for c in cols:
        G.add_node(c)
    for i in range(d):
        for j in range(d):
            if directed[i, j] and not directed[j, i]:
                G.add_edge(cols[i], cols[j])
                if not nx.is_directed_acyclic_graph(G):
                    G.remove_edge(cols[i], cols[j])

    raw_vars = np.var(X, axis=0)
    for i in range(d):
        for j in range(i + 1, d):
            if adj[i, j] and not G.has_edge(cols[i], cols[j]) and not G.has_edge(cols[j], cols[i]):
                # Standard naive varsortability orientation (lower raw variance -> higher raw variance)
                u, v = (cols[i], cols[j]) if raw_vars[i] <= raw_vars[j] else (cols[j], cols[i])
                G.add_edge(u, v)
                if not nx.is_directed_acyclic_graph(G):
                    G.remove_edge(u, v)
                    G.add_edge(v, u)
                    if not nx.is_directed_acyclic_graph(G):
                        G.remove_edge(v, u)

    topo = list(nx.topological_sort(G))
    discovered_edges = list(G.edges())

    # Fit static linear Ridge mechanisms along PC's static DAG
    models: dict[str, tuple[list[str], RidgeCV | None, float]] = {}
    for c in topo:
        parents = list(G.predecessors(c))
        if not parents:
            models[c] = ([], None, float(df[c].iloc[-1]))
        else:
            mdl = RidgeCV(alphas=np.logspace(-2, 2, 6))
            mdl.fit(df[parents].to_numpy(dtype=float), df[c].to_numpy(dtype=float))
            models[c] = (parents, mdl, float(df[c].iloc[-1]))

    def pc_predict(do_map: dict[str, float]) -> float:
        vals: dict[str, float] = {}
        for c in topo:
            sp = specs[c]
            if c in do_map:
                vals[c] = float(np.clip(do_map[c], sp.min_val, sp.max_val))
            else:
                parents, mdl, cur_v = models[c]
                if mdl is None:
                    vals[c] = cur_v
                else:
                    p_vec = np.array([[vals[p] for p in parents]], dtype=float)
                    vals[c] = float(np.clip(mdl.predict(p_vec)[0], sp.min_val, sp.max_val))
        return float(np.clip(vals[target], 0.005, 0.995))

    base_risk = pc_predict({})
    estimated_effects: dict[str, float] = {}
    for c_name in cols:
        if c_name == target:
            continue
        sp = specs[c_name]
        std_c = float(np.std(df[c_name].to_numpy(dtype=float)))
        v_plus = float(np.clip(float(df[c_name].iloc[-1]) + std_c, sp.min_val, sp.max_val))
        estimated_effects[c_name] = pc_predict({c_name: v_plus}) - base_risk

    best_act = None
    for sp in dataset.variables:
        if not sp.controllable or sp.name == target:
            continue
        cur = float(df[sp.name].iloc[-1])
        span = max(1e-4, sp.max_val - sp.min_val)
        for g in np.linspace(sp.min_val, sp.max_val, 15):
            r = pc_predict({sp.name: float(g)})
            cost = sp.cost_weight * abs(float(g) - cur) / span
            score = cost + 18.0 * max(0.0, r - 0.16) ** 2 + 0.4 * r
            if best_act is None or score < best_act["score"]:
                best_act = {
                    "score": score,
                    "interventions": {sp.name: round(float(g), 3)},
                    "variable": sp.name,
                    "label": sp.label,
                    "predicted_risk": round(r, 4),
                    "normalized_cost": round(cost, 4),
                }

    return {
        "method": "PC-Obs (Static Observational DAG)",
        "discovered_edges": discovered_edges,
        "baseline_predicted_risk": round(base_risk, 4),
        "recommended_intervention": best_act,
        "estimated_plus1std_effects": estimated_effects,
    }
