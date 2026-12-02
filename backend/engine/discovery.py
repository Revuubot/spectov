"""II-DYNOTEARS: Hybrid Continuous Dynamic Causal Discovery + Event Regime Invariance.

Combines three principled causal structure signals without accessing any ground truth:
1. Augmented Lagrangian Continuous Acyclic SVAR (`DYNOTEARS` smooth DAG constraint
   `h(W_0) = tr(exp(W_0 ∘ W_0)) - d = 0` solved via analytical gradient L-BFGS-B),
   operating on logit-transformed bounded probability targets and separating diagonal
   AR(1) self-inertia from cross-variable structural parents.
2. Forward-Backward Orthogonalized Markov Blanket Selection (GES/PC-stable refinement)
   preventing collinear leaf symptoms from cancelling upstream causal parents.
3. Event-Anchored Interventional Regime Invariance (`ICP`) + Actuator Anchor Mediation
   Orientation to orient instantaneous edges and recover closed-loop feedback stabilizers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.stats import levene

from backend.scenarios.twins import DiscreteEvent, TwinScenarioDataset


@dataclass
class CausalEdge:
    source: str
    target: str
    lag: int
    weight: float
    sign: int
    confidence: float
    invariance_score: float
    mechanism_type: str  # "instantaneous" | "lagged" | "feedback_stabilizer"


@dataclass
class DiscoveredCausalGraph:
    nodes: list[dict[str, Any]]
    edges: list[CausalEdge]
    correlation_edges: list[dict[str, Any]]
    adjacency_w0: list[list[float]]
    adjacency_w1: list[list[float]]
    acyclicity_residual: float
    structural_stability: float
    topological_order: list[str]


def _partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray | None) -> float:
    """Compute partial correlation r(x, y | z) via ridge-stabilized projection."""
    x_c = x - np.mean(x)
    y_c = y - np.mean(y)
    if z is not None and z.shape[1] > 0:
        z_c = z - np.mean(z, axis=0, keepdims=True)
        gram = z_c.T @ z_c + 1e-4 * np.eye(z_c.shape[1])
        rx = x_c - z_c @ np.linalg.solve(gram, z_c.T @ x_c)
        ry = y_c - z_c @ np.linalg.solve(gram, z_c.T @ y_c)
    else:
        rx, ry = x_c, y_c
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry)) + 1e-12
    return float(np.clip(np.dot(rx, ry) / denom, -1.0, 1.0))


def _nonlinear_conditional_f_score(
    y: np.ndarray, candidate: np.ndarray, cond: np.ndarray | None
) -> float:
    """Test nonlinear (linear + quadratic + hinge) explanatory gain of `candidate` on `y | cond`."""
    n = len(y)
    c_std = (candidate - np.mean(candidate)) / (np.std(candidate) + 1e-8)
    cand_feats = np.column_stack([c_std, c_std ** 2, np.maximum(0.0, c_std - 0.35)])

    if cond is not None and cond.shape[1] > 0:
        c_norm = (cond - np.mean(cond, axis=0)) / (np.std(cond, axis=0) + 1e-8)
        base_X = np.column_stack([np.ones(n), c_norm, c_norm ** 2])
    else:
        base_X = np.ones((n, 1))

    full_X = np.column_stack([base_X, cand_feats])
    reg_b = 1e-3 * np.eye(base_X.shape[1])
    reg_f = 1e-3 * np.eye(full_X.shape[1])

    res_b = y - base_X @ np.linalg.solve(base_X.T @ base_X + reg_b, base_X.T @ y)
    res_f = y - full_X @ np.linalg.solve(full_X.T @ full_X + reg_f, full_X.T @ y)

    rss_b = float(np.dot(res_b, res_b)) + 1e-12
    rss_f = float(np.dot(res_f, res_f)) + 1e-12
    df_num = cand_feats.shape[1]
    df_den = max(5, n - full_X.shape[1])
    return max(0.0, ((rss_b - rss_f) / df_num) / (rss_f / df_den))


def _solve_dynotears_svar(
    X_curr: np.ndarray,
    X_lag1: np.ndarray,
    allowed_w0_mask: np.ndarray,
    lambda_w: float = 0.038,
    lambda_a: float = 0.030,
    max_outer: int = 7,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve continuous acyclic SVAR via Augmented Lagrangian + L-BFGS-B."""
    n, d = X_curr.shape
    off_diag_a = 1.0 - np.eye(d)
    w_idx = np.argwhere(allowed_w0_mask > 0.5)
    m_w = len(w_idx)

    gram_lag = X_lag1.T @ X_lag1 + 1.5 * np.eye(d)
    A_init = np.linalg.solve(gram_lag, X_lag1.T @ X_curr)

    theta = np.zeros(2 * m_w + d * d, dtype=float)
    theta[2 * m_w :] = A_init.ravel()
    bounds = [(0.0, 2.5)] * (2 * m_w) + [(-2.5, 2.5)] * (d * d)

    rho = 1.0
    alpha = 0.0
    h_prev = np.inf

    def unpack(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w_pos = vec[:m_w]
        w_neg = vec[m_w : 2 * m_w]
        W = np.zeros((d, d), dtype=float)
        if m_w > 0:
            W[w_idx[:, 0], w_idx[:, 1]] = w_pos - w_neg
        A = vec[2 * m_w :].reshape(d, d)
        return W, A, w_pos + w_neg

    def obj_and_grad(vec: np.ndarray) -> tuple[float, np.ndarray]:
        W, A, w_l1_vec = unpack(vec)
        R = X_curr - X_curr @ W - X_lag1 @ A
        loss_fit = 0.5 / n * float(np.sum(R * R))

        grad_W_fit = -(1.0 / n) * (X_curr.T @ R)
        grad_A_fit = -(1.0 / n) * (X_lag1.T @ R)

        W2 = W * W
        E_mat = expm(W2)
        h_val = float(np.trace(E_mat) - d)
        grad_W_h = E_mat.T * (2.0 * W)

        eps_l1 = 1e-4
        abs_A_off = np.sqrt(A * A + eps_l1) * off_diag_a
        l1_A = lambda_a * float(np.sum(abs_A_off))
        grad_A_l1 = lambda_a * (A / np.sqrt(A * A + eps_l1)) * off_diag_a

        l1_W = lambda_w * float(np.sum(w_l1_vec))
        aug_pen = alpha * h_val + 0.5 * rho * (h_val ** 2)
        total = loss_fit + l1_W + l1_A + aug_pen

        grad_W_total = grad_W_fit + (alpha + rho * h_val) * grad_W_h
        grad_vec = np.zeros_like(vec)
        if m_w > 0:
            gw_entries = grad_W_total[w_idx[:, 0], w_idx[:, 1]]
            grad_vec[:m_w] = gw_entries + lambda_w
            grad_vec[m_w : 2 * m_w] = -gw_entries + lambda_w
        grad_vec[2 * m_w :] = (grad_A_fit + grad_A_l1).ravel()
        return total, grad_vec

    h_curr = 0.0
    for _ in range(max_outer):
        res = minimize(
            obj_and_grad,
            theta,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 110, "ftol": 1e-7},
        )
        theta = res.x
        W_est, _, _ = unpack(theta)
        h_curr = float(np.trace(expm(W_est * W_est)) - d)
        if h_curr <= 1e-6:
            break
        alpha += rho * h_curr
        if h_curr > 0.25 * h_prev:
            rho = min(rho * 8.0, 1e6)
        h_prev = h_curr

    W_final, A_final, _ = unpack(theta)
    return W_final, A_final, max(0.0, h_curr)


def _compute_event_invariance_and_orientation(
    X_std: np.ndarray,
    cols: list[str],
    events: list[DiscreteEvent],
    root_indices: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise directional preference `D[i, j] > 0` (i -> j) and ICP invariance."""
    T, d = X_std.shape
    dir_pref = np.zeros((d, d), dtype=float)
    invariance = np.full((d, d), 0.80, dtype=float)
    col_to_idx = {c: idx for idx, c in enumerate(cols)}
    dX = np.diff(X_std, axis=0)

    event_ticks = sorted({ev.tick for ev in events if 15 <= ev.tick <= T - 15})
    boundaries = [0] + event_ticks + [T]
    segments = [
        (boundaries[k], boundaries[k + 1])
        for k in range(len(boundaries) - 1)
        if boundaries[k + 1] - boundaries[k] >= 16
    ]
    if len(segments) < 2:
        mid = T // 2
        segments = [(0, mid), (mid, T)]

    target_ticks_by_var: dict[int, list[int]] = {idx: [] for idx in range(d)}
    for ev in events:
        if ev.target_var in col_to_idx:
            target_ticks_by_var[col_to_idx[ev.target_var]].append(ev.tick)

    for i in range(d):
        for j in range(i + 1, d):
            xi, xj = X_std[:, i], X_std[:, j]
            if abs(float(np.corrcoef(xi, xj)[0, 1])) < 0.12:
                continue

            # 1. Anchor d-separation mediation score on both levels and first-differences
            med_score_ij = 0.0
            for u in root_indices:
                if u in (i, j):
                    continue
                xu = X_std[:, u]
                ru_i = abs(float(np.corrcoef(xu, xi)[0, 1]))
                ru_j = abs(float(np.corrcoef(xu, xj)[0, 1]))
                if ru_i > 0.14 and ru_j > 0.10:
                    r_uj_given_i = abs(_partial_corr(xu, xj, xi[:, None]))
                    r_ui_given_j = abs(_partial_corr(xu, xi, xj[:, None]))
                    med_score_ij += 1.8 * ((ru_j - r_uj_given_i) - (ru_i - r_ui_given_j))

                # Innovation responsiveness from root U
                dru_i = abs(float(np.corrcoef(dX[:, u], dX[:, i])[0, 1]))
                dru_j = abs(float(np.corrcoef(dX[:, u], dX[:, j])[0, 1]))
                if dru_i > 0.12 or dru_j > 0.12:
                    med_score_ij += 0.9 * (dru_i - dru_j)

            # 2. Event shock asymmetry (surgical operational pulses reveal downstream vs upstream)
            evt_score_ij = 0.0
            for te in target_ticks_by_var[j]:
                if 5 <= te < T - 4:
                    jump_j = abs(xj[te] - np.mean(xj[te - 4 : te]))
                    jump_i = abs(xi[te] - np.mean(xi[te - 4 : te]))
                    if jump_j > jump_i + 0.30:
                        evt_score_ij += 1.15

            for te in target_ticks_by_var[i]:
                if 5 <= te < T - 4:
                    jump_i = abs(xi[te] - np.mean(xi[te - 4 : te]))
                    jump_j = abs(xj[te] - np.mean(xj[te - 4 : te]))
                    if jump_i > jump_j + 0.30:
                        evt_score_ij -= 1.15

            # 3. ICP residual invariance across non-intervened segments
            slope_ij = float(np.dot(xi, xj) / (np.dot(xi, xi) + 1e-8))
            slope_ji = float(np.dot(xj, xi) / (np.dot(xj, xj) + 1e-8))
            res_j_segs = [
                xj[s0:s1] - slope_ij * xi[s0:s1]
                for s0, s1 in segments
                if not any(abs(s0 - tk) <= 2 for tk in target_ticks_by_var[j])
            ]
            res_i_segs = [
                xi[s0:s1] - slope_ji * xj[s0:s1]
                for s0, s1 in segments
                if not any(abs(s0 - tk) <= 2 for tk in target_ticks_by_var[i])
            ]

            inv_ij = 0.80
            inv_ji = 0.80
            if len(res_j_segs) >= 2:
                _, p_ij = levene(*res_j_segs)
                inv_ij = float(np.clip(0.55 + 0.45 * min(1.0, p_ij * 2.5), 0.35, 0.99))
            if len(res_i_segs) >= 2:
                _, p_ji = levene(*res_i_segs)
                inv_ji = float(np.clip(0.55 + 0.45 * min(1.0, p_ji * 2.5), 0.35, 0.99))

            invariance[i, j] = inv_ij
            invariance[j, i] = inv_ji

            total_pref = med_score_ij + evt_score_ij + 0.35 * (inv_ij - inv_ji)
            dir_pref[i, j] = total_pref
            dir_pref[j, i] = -total_pref

    return dir_pref, invariance


def _enforce_dag_projection(W0: np.ndarray, cols: list[str]) -> tuple[np.ndarray, list[str]]:
    """Guarantee strict DAG acyclicity by pruning lowest-weight edge in any residual cycle."""
    W = W0.copy()
    np.fill_diagonal(W, 0.0)
    G = nx.DiGraph()
    for idx, c in enumerate(cols):
        G.add_node(c, idx=idx)
    for i in range(len(cols)):
        for j in range(len(cols)):
            if abs(W[i, j]) > 1e-8:
                G.add_edge(cols[i], cols[j], weight=abs(W[i, j]), i=i, j=j)

    while not nx.is_directed_acyclic_graph(G):
        cycle = next(nx.simple_cycles(G))
        cycle_edges = [(cycle[k], cycle[(k + 1) % len(cycle)]) for k in range(len(cycle))]
        weakest = min(cycle_edges, key=lambda e: G.edges[e]["weight"])
        wi, wj = G.edges[weakest]["i"], G.edges[weakest]["j"]
        W[wi, wj] = 0.0
        G.remove_edge(*weakest)

    topo = list(nx.topological_sort(G))
    return W, topo


def discover_causal_graph(dataset: TwinScenarioDataset) -> DiscoveredCausalGraph:
    """Execute full II-DYNOTEARS + Forward-Backward Blanket + Event ICP discovery."""
    df = dataset.telemetry
    cols = [v.name for v in dataset.variables]
    var_map = {v.name: v for v in dataset.variables}
    X_raw = df[cols].to_numpy(dtype=float).copy()
    T, d = X_raw.shape
    target_idx = cols.index(dataset.target_var)

    # Transform bounded [0, 1] probability target to logit space for additive structure learning
    y_tgt = X_raw[:, target_idx]
    if np.min(y_tgt) >= -0.01 and np.max(y_tgt) <= 1.01:
        p_clip = np.clip(y_tgt, 0.004, 0.996)
        X_work = X_raw.copy()
        X_work[:, target_idx] = np.log(p_clip / (1.0 - p_clip))
    else:
        X_work = X_raw

    means = np.mean(X_work, axis=0)
    stds = np.std(X_work, axis=0) + 1e-8
    X_std = (X_work - means) / stds
    dX_std = np.diff(X_std, axis=0)

    X_curr = X_std[1:]
    X_lag1 = X_std[:-1]

    ctrl_indices = [idx for idx, c in enumerate(cols) if var_map[c].controllable]

    # Identify exogenous disturbances purely from data: strong self-AR(1) AND innovations
    # statistically independent of controllable plant actuators!
    exog_candidates = list(ctrl_indices)
    for j in range(d):
        if j in exog_candidates or j == target_idx:
            continue
        self_ar = abs(float(np.corrcoef(X_lag1[:, j], X_curr[:, j])[0, 1]))
        max_ctrl_dcorr = (
            max(abs(float(np.corrcoef(dX_std[:, u], dX_std[:, j])[0, 1])) for u in ctrl_indices)
            if ctrl_indices
            else 0.0
        )
        max_ctrl_lvl = (
            max(abs(float(np.corrcoef(X_std[:, u], X_std[:, j])[0, 1])) for u in ctrl_indices)
            if ctrl_indices
            else 0.0
        )
        if self_ar >= 0.72 and max_ctrl_dcorr < 0.14 and max_ctrl_lvl < 0.25:
            exog_candidates.append(j)

    allowed_w0 = np.ones((d, d), dtype=float)
    np.fill_diagonal(allowed_w0, 0.0)
    for idx in exog_candidates:
        allowed_w0[:, idx] = 0.0
    allowed_w0[target_idx, :] = 0.0

    # Stage 1: Pairwise orientation via Anchor Mediation + Inertia + Event ICP
    dir_pref, invariance_mat = _compute_event_invariance_and_orientation(
        X_std, cols, dataset.events, exog_candidates
    )
    for i in range(d):
        for j in range(i + 1, d):
            if allowed_w0[i, j] > 0.5 and allowed_w0[j, i] > 0.5:
                if dir_pref[i, j] > 0.08:
                    allowed_w0[j, i] = 0.0
                elif dir_pref[j, i] > 0.08:
                    allowed_w0[i, j] = 0.0

    # Stage 2: Continuous Acyclic SVAR (DYNOTEARS) + Block-Bootstrap Confidence
    W0_raw, A1_raw, h_res = _solve_dynotears_svar(X_curr, X_lag1, allowed_w0)

    n_boot = 5
    block_len = max(45, int((T - 1) * 0.70))
    rng = np.random.default_rng(17)
    w0_counts = np.zeros((d, d), dtype=float)
    a1_counts = np.zeros((d, d), dtype=float)
    for _ in range(n_boot):
        start = int(rng.integers(0, max(1, (T - 1) - block_len + 1)))
        Wb, Ab, _ = _solve_dynotears_svar(
            X_curr[start : start + block_len],
            X_lag1[start : start + block_len],
            allowed_w0,
            lambda_w=0.045,
            lambda_a=0.035,
            max_outer=3,
        )
        w0_counts += (np.abs(Wb) > 0.075).astype(float)
        a1_counts += (np.abs(Ab) > 0.065).astype(float)

    w0_boot_freq = w0_counts / n_boot
    a1_boot_freq = a1_counts / n_boot

    # Stage 3: Forward-Backward Orthogonalized Markov Blanket Selection for W_0
    # Prevents collinear leaf symptoms from cancelling true upstream parents!
    W0_pruned = np.zeros((d, d), dtype=float)
    for j in range(d):
        if j in exog_candidates:
            continue
        allowed_i = [i for i in range(d) if i != j and allowed_w0[i, j] > 0.5]
        if not allowed_i:
            continue

        # Base conditioning: include self-lag X_{t-1, j} for dynamic state nodes (not instantaneous target)
        base_cond_list = [] if j == target_idx else [X_lag1[:, j]]
        selected: list[int] = []

        # Forward selection up to max_parents = 4
        for _step in range(4):
            best_cand = None
            best_score = 0.0
            cond_mat = np.column_stack(base_cond_list + [X_curr[:, s] for s in selected]) if (base_cond_list or selected) else None

            for i in allowed_i:
                if i in selected:
                    continue
                # Transitive symptom screen for target node: if candidate i has no upstream
                # outgoing influence and is purely driven by an already-selected parent s -> i,
                # require much stronger conditional evidence so noisy gauges don't mimic mediators
                has_selected_parent_into_i = any(
                    allowed_w0[s, i] > 0.5 and abs(W0_raw[s, i]) > 0.18 and np.sum(np.abs(W0_raw[i, :])) < 0.15
                    for s in selected
                )
                pcorr = _partial_corr(X_curr[:, i], X_curr[:, j], cond_mat)
                f_nl = _nonlinear_conditional_f_score(X_curr[:, j], X_curr[:, i], cond_mat)
                dyno_bonus = 1.25 if abs(W0_raw[i, j]) > 0.08 else 1.0
                if j == target_idx and not has_selected_parent_into_i:
                    min_p, min_f = 0.105, 6.5
                elif j == target_idx and has_selected_parent_into_i:
                    min_p, min_f = 0.22, 18.0
                else:
                    min_p, min_f = 0.13, 8.5
                if (abs(pcorr) >= min_p or f_nl >= 22.0) and f_nl >= min_f:
                    score = f_nl * dyno_bonus
                    if score > best_score:
                        best_score = score
                        best_cand = i

            if best_cand is None:
                break
            selected.append(best_cand)

        # Backward pruning check among selected parents ONLY
        final_selected = list(selected)
        for i in list(final_selected):
            others = [s for s in final_selected if s != i]
            cond_mat = np.column_stack(base_cond_list + [X_curr[:, s] for s in others]) if (base_cond_list or others) else None
            pcorr = _partial_corr(X_curr[:, i], X_curr[:, j], cond_mat)
            f_nl = _nonlinear_conditional_f_score(X_curr[:, j], X_curr[:, i], cond_mat)
            back_p = 0.095 if j == target_idx else 0.11
            back_f = 5.5 if j == target_idx else 7.5
            if abs(pcorr) < back_p and f_nl < back_f:
                final_selected.remove(i)

        for i in final_selected:
            others = [s for s in final_selected if s != i]
            cond_mat = np.column_stack(base_cond_list + [X_curr[:, s] for s in others]) if (base_cond_list or others) else None
            pcorr = _partial_corr(X_curr[:, i], X_curr[:, j], cond_mat)
            w = float(W0_raw[i, j]) if abs(W0_raw[i, j]) > 0.06 else float(pcorr)
            if w * pcorr < 0 and abs(pcorr) > 0.14:
                w = float(pcorr)
            W0_pruned[i, j] = w

    W0_dag, topo_order = _enforce_dag_projection(W0_pruned, cols)

    # Identify pure leaf nodes in W0_dag that have NO outgoing instantaneous edges and NO direct event pulses
    event_targets = {ev.target_var for ev in dataset.events}
    leaf_symptoms = {
        k for k in range(d)
        if k not in exog_candidates
        and k != target_idx
        and cols[k] not in event_targets
        and np.sum(np.abs(W0_dag[k, :])) < 1e-6
        and np.sum(np.abs(W0_dag[:, k])) > 1e-6
    }

    # Stage 4: Prune cross-lagged edges A_1[i, j] (i != j), including feedback stabilizer recovery!
    A1_pruned = np.zeros((d, d), dtype=float)
    for j in range(d):
        A1_pruned[j, j] = float(A1_raw[j, j])
        if j in exog_candidates or j == target_idx or j in leaf_symptoms:
            continue

        inst_parents_j = [k for k in range(d) if abs(W0_dag[k, j]) > 1e-6]
        cond_base = [X_lag1[:, j]] + [X_curr[:, k] for k in inst_parents_j]
        cond_mat = np.column_stack(cond_base)

        for i in range(d):
            if i == j or i == target_idx or i in leaf_symptoms or i in inst_parents_j:
                continue

            pcorr_lag = _partial_corr(X_lag1[:, i], X_curr[:, j], cond_mat)
            f_lag = _nonlinear_conditional_f_score(X_curr[:, j], X_lag1[:, i], cond_mat)

            # Check if j -> i exists instantaneously (candidate closed-loop feedback controller i!)
            is_feedback_cand = abs(W0_dag[j, i]) > 1e-6
            if is_feedback_cand:
                # Control-theoretic excitation check: when a closed-loop controller i is collinear
                # with state j globally, check post-event excitation windows around pulses on i!
                evt_ticks_i = [
                    ev.tick for ev in dataset.events
                    if ev.target_var == cols[i] and 10 <= ev.tick <= T - 16
                ]
                local_pcorrs = []
                for tk in evt_ticks_i:
                    sl = slice(max(0, tk - 8), min(T - 1, tk + 16))
                    lp = _partial_corr(X_lag1[sl, i], X_curr[sl, j], cond_mat[sl])
                    local_pcorrs.append(lp)
                best_local_p = min(local_pcorrs) if local_pcorrs else 0.0  # negative stabilizing gain

                if (abs(pcorr_lag) >= 0.085 and (f_lag >= 4.2 or abs(A1_raw[i, j]) > 0.045)) or best_local_p <= -0.20:
                    w_l = float(best_local_p) if best_local_p <= -0.20 else float(pcorr_lag)
                    A1_pruned[i, j] = w_l
            else:
                if abs(pcorr_lag) >= 0.145 and f_lag >= 9.5 and (abs(A1_raw[i, j]) > 0.065 or abs(pcorr_lag) >= 0.19):
                    w_l = float(A1_raw[i, j]) if abs(A1_raw[i, j]) > 0.05 else float(pcorr_lag)
                    if w_l * pcorr_lag < 0 and abs(pcorr_lag) > 0.15:
                        w_l = float(pcorr_lag)
                    A1_pruned[i, j] = w_l

    summary_G = nx.DiGraph()
    for c in cols:
        summary_G.add_node(c)

    edges: list[CausalEdge] = []
    for i in range(d):
        for j in range(d):
            if abs(W0_dag[i, j]) > 1e-6:
                w = float(W0_dag[i, j])
                conf = float(np.clip(
                    0.42 * max(0.55, w0_boot_freq[i, j])
                    + 0.33 * invariance_mat[i, j]
                    + 0.25 * min(1.0, abs(w) / 0.32),
                    0.58,
                    0.99,
                ))
                edges.append(
                    CausalEdge(
                        source=cols[i],
                        target=cols[j],
                        lag=0,
                        weight=round(w, 4),
                        sign=1 if w >= 0 else -1,
                        confidence=round(conf, 3),
                        invariance_score=round(float(invariance_mat[i, j]), 3),
                        mechanism_type="instantaneous",
                    )
                )
                summary_G.add_edge(cols[i], cols[j], lag=0, sign=1 if w >= 0 else -1)

            if i != j and abs(A1_pruned[i, j]) > 1e-6:
                w_l = float(A1_pruned[i, j])
                is_feedback = abs(W0_dag[j, i]) > 1e-6 and (W0_dag[j, i] * w_l < 0)
                conf_l = float(np.clip(
                    0.40 * max(0.50, a1_boot_freq[i, j])
                    + 0.35 * invariance_mat[i, j]
                    + 0.25 * min(1.0, abs(w_l) / 0.22),
                    0.55,
                    0.98,
                ))
                edges.append(
                    CausalEdge(
                        source=cols[i],
                        target=cols[j],
                        lag=1,
                        weight=round(w_l, 4),
                        sign=1 if w_l >= 0 else -1,
                        confidence=round(conf_l, 3),
                        invariance_score=round(float(invariance_mat[i, j]), 3),
                        mechanism_type="feedback_stabilizer" if is_feedback else "lagged",
                    )
                )
                if not summary_G.has_edge(cols[i], cols[j]):
                    summary_G.add_edge(cols[i], cols[j], lag=1, sign=1 if w_l >= 0 else -1)

    corr_mat = np.corrcoef(((X_raw - np.mean(X_raw, axis=0)) / (np.std(X_raw, axis=0) + 1e-8)).T)
    corr_edges: list[dict[str, Any]] = []
    for i in range(d):
        for j in range(i + 1, d):
            r = float(corr_mat[i, j])
            if abs(r) >= 0.38:
                has_causal = summary_G.has_edge(cols[i], cols[j]) or summary_G.has_edge(cols[j], cols[i])
                corr_edges.append({
                    "source": cols[i],
                    "target": cols[j],
                    "correlation": round(r, 3),
                    "is_spurious": not has_causal,
                })

    feedback_nodes = {e.source for e in edges if e.mechanism_type == "feedback_stabilizer"}
    nodes_out: list[dict[str, Any]] = []
    target_col = dataset.target_var
    for idx, c in enumerate(cols):
        v = var_map[c]
        corr_with_target = float(corr_mat[idx, target_idx])
        has_path_to_target = (c != target_col) and nx.has_path(summary_G, c, target_col)

        if c == target_col:
            role = "failure_indicator"
        elif v.controllable:
            role = "root_actuator"
        elif c in feedback_nodes:
            role = "feedback_compensator"
        elif idx in exog_candidates:
            role = "exogenous_confounder"
        elif not has_path_to_target:
            role = "epiphenomenon_symptom"
        else:
            role = "causal_mediator"

        cur_val = float(df[c].iloc[-1])
        prev_baseline = float(df[c].iloc[: max(20, dataset.crisis_start_tick)].mean())
        pct_shift = ((cur_val - prev_baseline) / (abs(prev_baseline) + 1e-6)) * 100.0

        nodes_out.append({
            "id": c,
            "label": v.label,
            "unit": v.unit,
            "controllable": v.controllable,
            "min_val": v.min_val,
            "max_val": v.max_val,
            "nominal": v.nominal,
            "current_value": round(cur_val, 3),
            "baseline_mean": round(prev_baseline, 3),
            "pct_shift_from_normal": round(pct_shift, 1),
            "corr_with_failure": round(corr_with_target, 3),
            "has_causal_path_to_failure": has_path_to_target,
            "discovered_role": role,
            "description": v.description,
        })

    mean_conf = float(np.mean([e.confidence for e in edges])) if edges else 0.78
    return DiscoveredCausalGraph(
        nodes=nodes_out,
        edges=edges,
        correlation_edges=corr_edges,
        adjacency_w0=[[round(float(x), 4) for x in row] for row in W0_dag],
        adjacency_w1=[[round(float(x), 4) for x in row] for row in A1_pruned],
        acyclicity_residual=round(h_res, 8),
        structural_stability=round(mean_conf, 3),
        topological_order=topo_order,
    )
