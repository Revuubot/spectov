# PITCH DOCUMENT — CausalTwin (`SNH-AI-01`)

## 1. Project Name & Tagline
**CausalTwin** — *Counterfactual Structural Digital Twin & Minimum-Intervention AI Engine*
> *"Conventional AI predicts that a system will fail ($P(Y \mid X)$). CausalTwin discovers **why**—and computes the smallest safe action that prevents it ($P(Y \mid \text{do}(X := x))$)."*

---

## 2. Problem & Motivation
Across semiconductor fabs, cloud payment infrastructure, utility-scale battery grids, and precision robotics, telemetry systems stream dozens of tightly coupled metrics during emerging incidents. Operators rarely struggle to detect *that* risk is elevated—modern anomaly detectors already raise alarms. The multi-million-dollar failure point happens next: **deciding which knob to turn under time pressure**.

When 10 variables move simultaneously:
- Downstream gauges (**epiphenomenal symptoms**, like outer casing IR or PagerDuty alert counts) spike alongside failure (`r > +0.85`), yet recalibrating or suppressing them changes physical failure risk by **0.0%**.
- Closed-loop **safety compensators** (emergency cooling blowers, Kubernetes HPA autoscalers, BMS intake louvers, active piezo dampers) ramp up *because* stress is rising—creating a strong positive correlation (`r > +0.75`) with failure! Suppressing them based on naive correlation **accelerates catastrophic failure**.

---

## 3. Why Existing Approaches Are Insufficient
1. **Predictive ML + Feature Attribution (`XGBoost` / `GBDT` + `SHAP`):** Estimates observational conditional probability $P(\text{Failure} \mid X)$. Because internal physical states ($M$, e.g., Chuck Core Temperature) d-separate upstream controllable actuators ($U$, e.g., Coolant Valve) from failure ($Y$), associative models assign near-zero importance to upstream root causes while ranking non-actuated mediators, symptoms, and safety compensators at the top.
2. **Linear Granger Causality (`VAR`):** Captures lagged regressions ($X_{t-1} \to X_t$) while ignoring instantaneous physical couplings ($W_0$) faster than the sampling clock and linearizing sharp hazard thresholds.
3. **Static Observational `PC` / `NOTEARS`:** Ignores autoregressive state inertia and leaves Markov-equivalent edges unoriented, leading to high edge reversal and 16.7% intervention backfire rates.

---

## 4. Proposed Technical Innovation
CausalTwin introduces a unified three-stage causal intelligence architecture (**`II-DYNOTEARS + ANM-SCM + MinDo`**):

1. **`II-DYNOTEARS` (Interventional-Invariant Dynamic Continuous Structure Discovery):**
   - Jointly learns instantaneous acyclic structural weights $W_0$ (`tr(exp(W_0 ∘ W_0)) - d = 0` via analytical-gradient Augmented Lagrangian `L-BFGS-B`) and lagged transitions $A_1$ with unpenalized diagonal state inertia.
   - Applies **Forward-Backward Orthogonalized Markov Blanket Selection** so collinear leaf gauges never cancel out true upstream causal parents.
   - Exploits **Discrete Operational Event Logs** (setpoint trims, canary rollouts, safety diagnostic pulses) via **Invariant Causal Prediction (ICP)** and **Control-Theoretic Excitation Windows** to orient instantaneous links and uncover negative-feedback stabilizers.
2. **Abductive Additive Nonlinear Structural Causal Model (`ANM-SCM`):**
   - Fits a 15-member bootstrap ensemble of Generalized Additive Nonlinear Structural Equations (`[x, x^2, hinge+, hinge-]` + `RidgeCV`, with `logit` hazard coupling) strictly restricted to discovered causal parents.
   - Executes Pearl's **3-Step Counterfactual Calculus** (*Abduction* of live exogenous residuals $\hat{u}_t$ → *Action* via surgical graph mutilation $G_{\overline{\mathcal{I}}}$ → *Prediction* with paired Common Random Numbers and 10th–90th percentile epistemic confidence bands) in `<15 ms` using compiled NumPy kernels.
3. **`MinDo` Sparse Constrained Counterfactual Optimizer & Trap Detector:**
   - Solves an $\ell_1 + \ell_0$ chance-constrained optimization over controllable actuators to recommend the **smallest single- or dual-actuator adjustment** bringing failure hazard safely below target SLA, while explicitly testing and flagging **0% Symptom Traps** and **Feedback Compensator Backfire Traps**.

---

## 5. System Architecture
- **Data & Digital Twin Layer (`backend/scenarios/twins.py`):** Four nonlinear dynamical systems (Semiconductor RF Plasma Etch, FinTech K8s Payment Cluster, 100MWh Grid BESS, 5-Axis Aerospace CNC) + custom CSV/event ingestion.
- **Core Causal AI Engine (`backend/engine/`):** Modular Python implementation (`discovery.py`, `scm.py`, `optimizer.py`, `baselines.py`, `streaming.py`, `explainer.py`, `pipeline.py`).
- **Persistence & Backend (`backend/main.py`, `database.py`):** Async FastAPI REST service + SQLAlchemy SQLite audit ledger (`data/causaltwin.db`).
- **Interactive Frontend (`frontend/src/`):** React 18 + TypeScript + Tailwind CSS + Recharts interactive Causal Digital Twin workspace featuring live SVG `do()` edge-severing animation, counterfactual CI fan charts, 1-click trap verification, live tick streaming, and custom CSV twin creation.

---

## 6. Technical Implementation, Algorithms & Models
- **Optimization & Numerical Kernels:** `SciPy` (`linalg.expm`, `optimize.minimize` L-BFGS-B / Nelder-Mead / Brent, `stats.levene`, `stats.f`), `NumPy 2.3` compiled 1D rollout kernels.
- **Statistical & ML Estimators:** `scikit-learn` (`RidgeCV`, `StandardScaler`, `GradientBoostingRegressor` baseline), `NetworkX` (`topological_sort`, `simple_cycles`, directed path tracing).
- **Explanation Layer:** Deterministic mathematical path & counterfactual compiler with optional `Groq` (`llama-3.3-70b-versatile`) executive narrative synthesis and instant zero-dependency offline fallback.

---

## 7. Evaluation Methodology
Every built-in scenario encapsulates a **hidden Ground-Truth Differential/Difference Physics Oracle** (`oracle_simulate_do`) strictly isolated from the AI engine. Across **4 domains × 3 random seeds = 12 crisis episodes** (360 ticks/episode, counterfactual horizon $H=20$), each method's discovered graph and top recommended intervention are evaluated directly inside the true physics simulator on:
- Directed Edge Precision, Edge Recall, **Structural F1**, and **Structural Hamming Distance (SHD)**
- **Average Causal Effect MAE (`ACE-MAE`)** across $+1\sigma$ single-variable `do()` shocks
- **True Physics Oracle Post-Intervention Failure Risk**, **Crisis Stabilization Success Rate (`≤ 20%` risk)**, and **Catastrophic Backfire Rate**

---

## 8. Actual Reproducible Benchmark Results

Generated via `python scripts/run_benchmark.py` (full report in [`BENCHMARK_REPORT.md`](file:///c:/Users/91966/spectov/BENCHMARK_REPORT.md) and [`data/benchmark_results.json`](file:///c:/Users/91966/spectov/data/benchmark_results.json)):

| Method | Edge Precision ↑ | Edge Recall ↑ | Structural F1 ↑ | SHD ↓ | ACE-MAE ↓ | Pre-Risk | True Oracle Post-Risk ↓ | Crisis Stabilized (≤20%) ↑ | Backfire Rate ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CausalTwin (`II-DYNOTEARS + MinDo`)** | **0.912** | **0.890** | **0.894** | **2.50** | **0.0505** | 83.7% | **14.8%** | **91.7%** | **0.0%** |
| **GBDT-SHAP (Associative ML)** | 0.298 | 0.163 | 0.211 | 15.00 | 0.0845 | 83.7% | 83.8% | 0.0% | 0.0% |
| **GBDT-SHAP (Actuators-Only)** | 0.298 | 0.163 | 0.211 | 15.00 | 0.0845 | 83.7% | 47.6% | 8.3% | 0.0% |
| **VAR-Granger (Lag-Only Linear)** | 0.544 | 0.618 | 0.564 | 11.00 | 0.1221 | 83.7% | 54.3% | 33.3% | 16.7% |
| **PC-Obs (Static Observational DAG)** | 0.371 | 0.383 | 0.374 | 12.58 | 0.0889 | 83.7% | 50.2% | 41.7% | 16.7% |

**Key Findings:**
- **4.2× higher Structural F1** (`0.894` vs `0.211`) and **6× lower SHD** (`2.50` vs `15.00`) than associative GBDT-SHAP.
- Cuts true physical failure hazard by **−68.9 percentage points** (`83.7% → 14.8%`), stabilizing **91.7% (11/12)** of multi-domain crises vs **8.3%** for actuator-constrained GBDT-SHAP and **33.3%** for VAR-Granger.
- **0.0% Backfire Rate**, completely avoiding the 16.7% feedback-loop backfires suffered by `VAR-Granger` and `PC-Obs`.

---

## 9. Real-World Applications
- **Semiconductor & Advanced Manufacturing:** Preventing wafer scrap and chamber excursion faults via minimal recipe/cooling trims.
- **Cloud SRE & Microservices Reliability:** Separating retry storms and connection-pool saturation from HPA autoscaler reactions and downstream alert storms.
- **Clean Energy & Grid Storage (BESS):** Mitigating cell thermal runaway precursors without unnecessary full-plant grid disconnects.
- **Industrial Robotics & CNC Machining:** Suppressing regenerative spindle chatter while preserving throughput.

---

## 10. Honest Limitations
1. **Unobserved Internal Confounders:** While logged exogenous drivers are modeled, unmeasured latent confounders between two non-actuated internal states violate strict causal sufficiency (requiring FCI/PAG extensions).
2. **Matrix Exponential Scaling:** Exact `expm(W_0 ∘ W_0)` scales as $O(d^3)$, making direct single-block discovery best suited for 5–35 subsystem variables rather than 1,000 raw plant tags without hierarchical block partitioning.
3. **Excitation Requirement on Pure Observational Uploads:** Custom CSV datasets lacking operational step/event diversity have wider orientation uncertainty on instantaneous Markov-equivalent pairs.

---

## 11. Future Scope
- **SVAR-FCI Partial Ancestral Graphs** to explicitly flag latent confounders via bidirected edges ($\leftrightarrow$).
- **Safe Active Micro-Dithering (`Bandit-MinDo`)** to resolve ambiguous edges proactively during normal operations.
- **OPC-UA / Prometheus / OpenTelemetry Native Connectors** for drop-in industrial PLC and Kubernetes mesh deployment.
