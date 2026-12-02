# SYSTEM ARCHITECTURE — CausalTwin (`SNH-AI-01`)

**CausalTwin** is an autonomous **Counterfactual Structural Digital Twin & Minimum-Intervention Discovery Engine** that ingests heterogeneous multivariate time-series telemetry alongside discrete operational event streams, continuously discovers and updates a directed dynamic Structural Causal Model (SCM), executes Pearlian `do()`-calculus counterfactual simulations via graph mutilation, and solves a constrained sparse optimization problem (`MinDo`) to recommend the smallest safe intervention that prevents system failure.

---

## 1. High-Level System Architecture

```mermaid
flowchart TB
    subgraph DataLayer["1. Heterogeneous Telemetry & Twin Layer"]
        Sim["Multi-Domain Ground-Truth Physics Twins\n(Plasma Etch | Cloud Payment | Grid BESS | CNC Spindle)"]
        Upload["Custom CSV / JSON Ingestion\n(Time-Series + Operational Event Logs)"]
        Stream["Streaming Sliding-Window Buffer\n& CUSUM Structural Drift Detector"]
    end

    subgraph CoreEngine["2. CausalTwin Mathematical AI Engine (Python / SciPy / Sklearn / NetworkX)"]
        Discovery["II-DYNOTEARS Hybrid Discovery\n• Continuous Acyclic SVAR (tr(exp(W∘W)) - d = 0)\n• Nonlinear Basis Conditional Independence Pruning\n• Event-Anchored Regime Invariance (ICP) Orientation"]
        Roles["Structural Role Classifier\n• Root Actuator vs Exogenous Confounder\n• Causal Mediator vs Feedback Compensator\n• Epiphenomenal Symptom Detector"]
        SCM["Abductive Nonlinear SCM (ANM-SCM)\n• Bootstrap Ensemble (B=15) Spline/Poly + Ridge/GBDT\n• Residual Abduction u_hat(t) = X(t) - f(PA(t))\n• Graph Mutilation do(X_k := x) Rollout + 90% CI"]
        MinDo["MinDo Counterfactual Optimizer\n• Sparse Constrained Actuator Search (L1 + L0)\n• Safety Bounds & Target Hazard Constraint\n• Correlation-Trap & Backfire Detector"]
        Baselines["Benchmark Baselines\n• GBDT + SHAP / Correlation Attribution\n• Multi-Lag VAR Granger Causality\n• Observational PC Partial-Correlation"]
        Explainer["Confidence & Explanation Layer\n• Deterministic Path Attribution & CIs\n• Optional Groq LLM Executive Briefing (Graceful Fallback)"]
    end

    subgraph Persistence["3. Persistence & Audit Store (SQLite / SQLAlchemy)"]
        DB[("causaltwin.db\n• Twin Snapshots & Discovered Graphs\n• Counterfactual Simulation Runs\n• Benchmark Reports")]
    end

    subgraph API["4. FastAPI Async Backend (/api/v1)"]
        Endpoints["REST Endpoints\n/scenarios | /ingest | /discover | /simulate-do\n/recommend | /stream-tick | /benchmarks | /audit-history"]
    end

    subgraph UI["5. Enterprise React + TypeScript Frontend"]
        Command["Digital Twin Command Center\n• Live Telemetry & Event Timeline\n• Interactive Directed Causal Graph vs Correlation Trap\n• Real-Time Graph Mutilation do() Simulator\n• MinDo Pareto Recommendation & Baseline Benchmark Suite"]
    end

    Sim --> Stream
    Upload --> Stream
    Stream --> Discovery
    Discovery --> Roles
    Roles --> SCM
    SCM --> MinDo
    SCM --> Explainer
    MinDo --> Explainer
    Baselines --> Endpoints
    Explainer --> Endpoints
    Endpoints <--> DB
    Endpoints <--> Command
```

---

## 2. Core Mathematical & Algorithmic Components

### 2.1 Hybrid Dynamic Structure Discovery (`II-DYNOTEARS` — `backend/engine/discovery.py`)
Conventional time-series discovery either ignores instantaneous couplings (Granger/VAR) or leaves unlagged edges stuck in Markov Equivalence classes and gets inverted by proportional feedback controllers (PC/NOTEARS). **CausalTwin** combines three complementary signals:

1. **Continuous Acyclic SVAR Optimization (DYNOTEARS Backbone):**
   Given standardized telemetry $X \in \mathbb{R}^{T \times d}$ and lag order $p$, we jointly estimate the instantaneous structural matrix $W_0 \in \mathbb{R}^{d \times d}$ ($\text{diag}(W_0)=0$) and lagged transition matrices $A_1, \dots, A_p \in \mathbb{R}^{d \times d}$:
   $$\min_{W_0, A_{1:p}} \frac{1}{2 n} \left\| X_t - X_t W_0 - \sum_{k=1}^{p} X_{t-k} A_k \right\|_F^2 + \lambda_W \|W_0\|_1 + \lambda_A \sum_{k=1}^{p} \|A_k\|_1$$
   subject to the smooth exact acyclicity constraint:
   $$h(W_0) = \text{tr}\!\left(e^{W_0 \circ W_0}\right) - d = 0, \qquad \nabla_{W_0} h(W_0) = \left(e^{W_0 \circ W_0}\right)^\top \circ (2 W_0)$$
   Solved via an Augmented Lagrangian outer loop and analytical-gradient `L-BFGS-B` inner solver.

2. **Nonlinear Conditional Dependence Refinement:**
   Because physical failure modes often involve quadratic/threshold terms (e.g., $P_{\text{RF}}^2 \to T_{\text{chuck}}$), candidate parents are verified and rescued/pruned via degree-2 polynomial + hinge basis conditional F-tests conditioning on the Markov blanket.

3. **Event-Anchored Interventional Regime Invariance (`ICP` Orientation):**
   Discrete operational events $\mathcal{E} = \{(t_m, \text{target}_m, \text{type}_m, \Delta_m)\}$ partition telemetry into interventional regimes.
   - When an event explicitly intervenes on node $k$, incoming observational links into $k$ decouple at $t_m$ while causal children of $k$ exhibit immediate post-event response.
   - Across regimes where node $j$ is *not* directly intervened upon, the true causal mechanism $X_j = f_j(PA_j) + \varepsilon_j$ maintains invariant residual distribution (tested via Levene/Brown-Forsythe residual stability across regimes), whereas reversed anti-causal fits $X_i = g(X_j) + \tilde{\varepsilon}_i$ exhibit significant residual shift. This breaks Markov Equivalence and detects **Feedback Compensators** ($M \xrightarrow{+} C$ fast control reaction paired with $C \xrightarrow{-} M$ lagged stabilization).

4. **Moving-Block Bootstrap Edge Confidence:**
   Edge stability $c_{ij} \in [0, 1]$ is quantified across overlapping temporal block resamples plus regime-invariance agreement.

---

### 2.2 Abductive Nonlinear Structural Causal Model (`ANM-SCM` — `backend/engine/scm.py`)
Once the dynamic DAG $\hat{G} = (V, \hat{E}_0, \hat{E}_{1:p})$ is established (with $\hat{E}_0$ guaranteed acyclic), each variable $X_i$ is modeled strictly as a function of its discovered causal parents:
$$X_i(t) = f_i\!\left(X_{PA_i^0}(t),\, X_{PA_i^{1:p}}(t-1:t-p)\right) + u_i(t)$$
using a $B=15$ bootstrap ensemble of regularized nonlinear basis estimators (`PolynomialSplineFeatures + RidgeCV`).

To answer **"What would happen if we intervene `do(X_k := x_k + Δ)` right now?"**, CausalTwin executes Pearl's **3-Step Counterfactual Calculus**:
1. **Abduction:** Infer the current exogenous disturbance vector $\hat{u}_i(t) = X_i(t) - \hat{f}_i(PA_i(t))$ over the trailing observation window to anchor counterfactuals in the exact live operating regime.
2. **Action (Surgical Graph Mutilation):** Form $\hat{G}_{\overline{\mathcal{I}}}$ by severing all incoming edges $(j \to k)$ for every intervened variable $k \in \mathcal{I}$.
3. **Prediction:** Roll forward over horizon $h = 1, \dots, H$ across all $B$ bootstrap ensemble members in topological order of $\hat{G}_0$, clamping $X_k(t+h) := \tilde{x}_k(t+h)$ for $k \in \mathcal{I}$ and propagating abducted disturbances $\rho^h \hat{u}_i(t)$ for non-intervened nodes. Outputs mean counterfactual trajectories, 10th–90th percentile uncertainty bands, and counterfactual failure hazard $P(\text{Failure}_{t:t+H} \mid \text{do}(\mathcal{I}))$.

---

### 2.3 Constrained Minimum-Intervention Optimizer (`MinDo` — `backend/engine/optimizer.py`)
Given controllable actuators $\mathcal{U} \subseteq V$ with physical bounds $[u_k^{\min}, u_k^{\max}]$ and normalized actuation weights $w_k$, `MinDo` solves:
$$\Delta u^* = \arg\min_{\Delta u} \sum_{k \in \mathcal{U}} w_k \frac{|\Delta u_k|}{u_k^{\max} - u_k^{\min}} + \gamma \|\Delta u\|_0 + \mu \cdot \max\!\left(0,\, \hat{P}_{\text{fail}}\big(\text{do}(u + \Delta u)\big) - \tau_{\text{safe}}\right)^2$$
- Searches all single-actuator interventions ($|\mathcal{I}|=1$) via bounded scalar optimization (`scipy.optimize.minimize_scalar`) and top 2-actuator synergistic combinations ($|\mathcal{I}|=2$) via bounded `L-BFGS-B` / Powell search.
- Constructs the **Intervention Pareto Frontier** (Intervention Effort `%` vs. Failure Risk Reduction).
- Explicitly identifies **Correlation Traps**:
  - **Epiphenomenal Symptom Trap:** High observational correlation $|r(X_z, Y)| > 0.50$ with negligible causal effect $|\Delta P_{\text{fail}}(\text{do}(X_z))| < 0.02$.
  - **Feedback Compensator Backfire Trap:** Positive observational correlation $r(X_c, Y) > 0.45$ (because the safety controller ramps up *during* emergencies), where reducing $X_c$ actually *increases* failure risk ($\Delta P_{\text{fail}} > +0.05$).

---

## 3. Module Responsibilities & Directory Structure

```text
spectov/
├── backend/
│   ├── __init__.py
│   ├── config.py                  # Pydantic settings, env loading, safe defaults
│   ├── database.py                # SQLite / SQLAlchemy persistence models & session management
│   ├── schemas.py                 # Strict Pydantic v2 request/response contracts
│   ├── main.py                    # FastAPI app, CORS, health, REST API endpoints
│   ├── scenarios/
│   │   ├── __init__.py
│   │   └── twins.py               # 4 ground-truth nonlinear dynamical physics twins + CSV parser
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── discovery.py           # II-DYNOTEARS + Conditional Basis + Event ICP discovery
│   │   ├── scm.py                 # Abductive ANM-SCM + Pearlian do() graph mutilation simulator
│   │   ├── optimizer.py           # MinDo sparse minimum-intervention solver & trap detector
│   │   ├── baselines.py           # GBDT-SHAP, VAR-Granger, and PC-Observational baselines
│   │   ├── streaming.py           # Online sliding-window ingestion & CUSUM structural drift update
│   │   ├── explainer.py           # Deterministic mathematical trace + optional Groq narrative
│   │   └── pipeline.py            # Orchestrates full CausalTwin analysis & live state management
│   └── evaluation/
│       ├── __init__.py
│       └── benchmark.py           # Reproducible multi-domain benchmark vs 3 baselines + JSON/MD report
├── tests/
│   ├── test_engine.py             # Unit & property tests for discovery, do()-calculus, MinDo
│   └── test_api.py                # End-to-end FastAPI endpoint, upload, streaming, & DB tests
├── frontend/                      # Vite + React 18 + TypeScript + Tailwind + Recharts + Lucide
│   ├── src/
│   │   ├── api/client.ts          # Typed API client with error & offline-safe handling
│   │   ├── types/causaltwin.ts    # Full TypeScript interfaces matching backend schemas
│   │   ├── components/
│   │   │   ├── CausalGraphCanvas.tsx      # Interactive SVG DAG + Correlation toggle + do() edge severing
│   │   │   ├── WhatIfSimulator.tsx        # Multi-variable do() sliders + trajectory CI fan charts
│   │   │   ├── InterventionAdvisor.tsx    # MinDo recommendation + Pareto curve + Correlation Traps
│   │   │   ├── TelemetryStreamPanel.tsx   # Live streaming telemetry + discrete event log + drift monitor
│   │   │   ├── BenchmarkSuiteView.tsx     # Reproducible evaluation metrics vs 3 baselines + export
│   │   │   ├── ArchitectureModal.tsx      # Interactive pipeline & mathematical walkthrough
│   │   │   └── CustomDatasetModal.tsx     # CSV/JSON upload & live custom causal twin builder
│   │   └── App.tsx                # Unified enterprise Causal Digital Twin workspace
├── scripts/
│   └── run_benchmark.py           # CLI reproducible benchmark runner saving benchmark_results.json
├── data/
│   └── sample_custom_twin.csv     # Ready-to-upload custom multivariate telemetry sample
├── .env.example
├── requirements.txt
├── PROJECT_SELECTION.md
├── ARCHITECTURE.md
├── IMPLEMENTATION_PLAN.md
├── PITCH.md
├── DEMO_SCRIPT.md
├── JUDGE_QA.md
└── README.md
```

---

## 4. API Interface Contracts (`/api/v1`)

| Method & Path | Responsibility |
|---|---|
| `GET /api/v1/health` | Engine readiness, active twins, database status, optional LLM availability |
| `GET /api/v1/scenarios` | List built-in digital twin scenarios with metadata, domain, variables, and active alerts |
| `POST /api/v1/analyze/{scenario_id}` | Run full CausalTwin pipeline (discovery, SCM fitting, MinDo optimization, baseline comparison, explanation) and persist audit snapshot |
| `POST /api/v1/simulate-do` | Execute custom counterfactual `do(X_k := value)` intervention(s) on active twin, returning severed edges, trajectories + 90% CIs, and risk delta |
| `POST /api/v1/stream-step/{scenario_id}` | Advance live twin telemetry by $N$ ticks (with optional injected fault or intervention), run CUSUM drift detection, and incrementally update causal graph if needed |
| `POST /api/v1/ingest-custom` | Ingest custom JSON/CSV time-series + optional event log, discover causal graph, fit SCM, and compute optimal interventions |
| `GET /api/v1/benchmarks` | Retrieve (or compute on demand) reproducible multi-domain benchmark report comparing CausalTwin against `GBDT-SHAP`, `VAR-Granger`, and `PC-Obs` |
| `GET /api/v1/audit-history` | Retrieve persisted twin analyses and counterfactual experiments from SQLite |

---

## 5. Evaluation Methodology

Every built-in Digital Twin defines an **exact Ground-Truth Structural Causal Physics Oracle** $\mathcal{M}^*$ (kept completely hidden from CausalTwin and all baselines during training/discovery!). We evaluate across 4 domains $\times$ multiple random seeds on four orthogonal axes:

1. **Causal Structure Discovery Accuracy:**
   - Directed Edge Precision, Edge Recall, **Structural F1**, and **Structural Hamming Distance (SHD)** against ground-truth collapsed summary graph $G^*$.
2. **Interventional Effect Estimation Fidelity:**
   - **Average Causal Effect MAE (`ACE-MAE`)**: Mean absolute error between model-predicted $\Delta \hat{P}_{\text{fail}}(\text{do}(X_k = x_k \pm 1\sigma))$ and true physics oracle $\Delta P^*_{\text{fail}}(\text{do}(X_k = x_k \pm 1\sigma))$ across all variables (including symptoms and feedback controllers!).
3. **Counterfactual Remediation Effectiveness (Tested in True Physics Oracle!):**
   - Take each method's top recommended intervention $\Delta u_{\text{method}}$ and execute it inside the **Ground-Truth Physics Oracle** $\mathcal{M}^*$:
     - **Oracle Post-Intervention Failure Risk** (lower is better).
     - **Failure Prevention Success Rate** (`%` of crisis episodes brought below $\tau_{\text{safe}} = 0.20$).
     - **Catastrophic Backfire Rate** (`%` of recommendations that *increase* true failure risk due to feedback-compensator confusion).
     - **Normalized Intervention Cost** (effort required to achieve stabilization).

---

## 6. Failure Scenarios & Graceful Fallback Mechanisms

1. **External LLM API Unavailable / Missing Key (`GROQ_API_KEY` unset, rate-limited, or offline):**
   - Core causal discovery, `do()` simulation, and `MinDo` optimization never depend on an LLM. Narrative synthesis automatically falls back to our deterministic causal-path mathematical compiler with zero degradation in speed or accuracy.
2. **Collinear or Short Custom Uploaded Time-Series:**
   - Automatic variance/collinearity pre-check, adaptive ridge regularization (`RidgeCV`), fallback lag order adjustment ($p = \min(p, \lfloor T/15 \rfloor)$), and informative user diagnostics.
3. **Non-Convergent Acyclicity Penalty on Extreme Noise:**
   - Post-optimization cycle-breaking safety projection ( iteratively removing the weakest edge on any residual cycle via `networkx.simple_cycles`) guarantees 100% valid topological DAG execution for `ANM-SCM` under every possible input.
4. **Infeasible Target Risk Constraint:**
   - If physical actuator bounds prevent reaching $\tau_{\text{safe}}$ (e.g., severe multi-component hardware failure), `MinDo` gracefully returns the **maximum achievable risk mitigation** within physical limits and flags `partial_mitigation_only = True` with exact residual risk bounds.
