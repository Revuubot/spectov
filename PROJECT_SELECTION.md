# PROJECT SELECTION — SNH-AI-01: CausalTwin

## Executive Decision

After evaluating all five hackathon problem statements against a weighted technical, operational, and competitive rubric, our engineering team selected:

> **SNH-AI-01 — CausalTwin: AI That Discovers Why a System Is Failing**
> *Product Name:* **CausalTwin** — *Counterfactual Structural Digital Twin & Minimum-Intervention Engine*

---

## 1. Mandatory Weighted Comparison Matrix

Each problem statement was scored independently out of 100 across the seven competition criteria and weighted as specified:

| Evaluation Criterion | Weight | SNH-AI-01 CausalTwin | SNH-AI-02 NeuroRoute | SNH-AI-03 MemoryMesh | SNH-AI-04 SenseFusion | SNH-AI-05 TrustChain |
|---|---:|---:|---:|---:|---:|---:|
| **Technical innovation** | 20% | **95** (19.00) | 80 (16.00) | 84 (16.80) | 85 (17.00) | 81 (16.20) |
| **Functional implementation feasibility** | 20% | **94** (18.80) | 68 (13.60) | 84 (16.80) | 70 (14.00) | 83 (16.60) |
| **Differentiation & originality** | 15% | **95** (14.25) | 70 (10.50) | 82 (12.30) | 83 (12.45) | 76 (11.40) |
| **Demonstration impact** | 15% | **94** (14.10) | 78 (11.70) | 76 (11.40) | 79 (11.85) | 77 (11.55) |
| **Measurable performance & evaluation** | 15% | **96** (14.40) | 82 (12.30) | 85 (12.75) | 84 (12.60) | 82 (12.30) |
| **Technical depth & scalability** | 10% | **90** (9.00) | 78 (7.80) | 83 (8.30) | 82 (8.20) | 80 (8.00) |
| **Available tools & resources** | 5% | **99** (4.95) | 55 (2.75) | 82 (4.10) | 72 (3.60) | 82 (4.10) |
| **TOTAL WEIGHTED SCORE** | **100%** | **94.50 / 100** | **74.65 / 100** | **82.45 / 100** | **79.70 / 100** | **80.15 / 100** |

### Hardware & Environment Grounding
Our local execution environment features **Python 3.12 (12 CPU cores)** with native `numpy 2.3`, `scipy 1.15`, `scikit-learn 1.6`, `networkx 3.4`, `fastapi`, `SQLAlchemy`, and **Node.js v24.13**, with **no local CUDA GPU** and **no pre-seeded paid LLM API keys**. This makes self-contained mathematical/algorithmic engines with deterministic sub-second execution vastly more reliable and defensible than architectures requiring multi-LLM local GPU serving or paid external API calls.

---

## 2. Critical Analysis of All Five Candidates

### 01. SNH-AI-01 — CausalTwin: AI That Discovers Why a System Is Failing *(SELECTED — 94.50)*
1. **What judges are actually expecting:** A genuine causal inference system spanning Pearl's Ladder of Causation—Structure Discovery, Interventional `do()` Calculus, and Counterfactual Optimization—not an anomaly detector with SHAP charts or an LLM reading log files.
2. **What a typical competing team might build:** An XGBoost/LSTM failure predictor paired with SHAP feature importance or Pearson correlations wrapped in an LLM chat prompt, falsely equating predictive feature attribution with interventional causality.
3. **What makes our solution substantially better:** **II-DYNOTEARS + Abductive ANM-SCM + MinDo**—we fuse continuous acyclic dynamic structure optimization (`tr(e^{W∘W}) - d = 0`) with **Event-Anchored Interventional Regime Invariance (ICP)** from operational event logs to orient instantaneous edges and defeat feedback-controller confounding. We then perform Pearl's 3-step Abduction-Action-Prediction (`do()` graph mutilation) with bootstrap conformal uncertainty bands and solve a sparse constrained counterfactual optimization (`MinDo`) to find the smallest safe actuator change while explicitly flagging **Epiphenomenal Symptom Traps** and **Feedback Compensator Traps**.
4. **Biggest technical risks:** Unlagged Markov equivalence ambiguity and feedback control loops looking anti-causal in observational data—directly solved by incorporating discrete operational event regimes and multi-lag SVAR conditioning.
5. **Convincing working demonstration:** Live interactive Digital Twin across four high-stakes domains (Semiconductor Plasma Etch, Kubernetes FinTech Payment Cluster, Grid BESS Thermal Storage, Aerospace CNC Spindle). Judges drag `do()` sliders, watch incoming causal edges sever on the live graph, see why changing a correlated symptom gives `0%` improvement and fighting an emergency feedback fan *increases* failure risk to `>95%`, while CausalTwin's minimal actuator intervention drops failure risk from `>83%` to `<6%`.
6. **Measurable evidence:** Ground-truth differential/difference physics simulators let us measure exact **Structural F1 / SHD**, **Average Causal Effect MAE (`ACE-MAE`)**, **Post-Intervention True Oracle Failure Rate**, and **Catastrophic Backfire Rate** against 3 baselines (`GBDT-SHAP`, `VAR-Granger`, `Observational PC`).

---

### 02. SNH-AI-02 — NeuroRoute: Self-Optimizing AI Inference Architecture *(REJECTED — 74.65)*
1. **What judges expect:** Real latency/accuracy Pareto gains across distinct small/medium/large models, retrieval, tools, and verification.
2. **Typical competing build:** Regex/heuristic prompt classifier calling 2–3 Groq/OpenAI endpoints.
3. **What would make ours better:** Learned calibrated risk-aware DAG router using conformal abstention.
4. **Why rejected (Technical & Environment Risk):** On a CPU-only machine without pre-configured external LLM API keys, running 3+ genuine generative LLMs locally destroys the millisecond latency narrative (`120 ms` vs `2.5 s`), whereas relying on external cloud APIs violates our strict offline-first demo reliability constraint. Furthermore, "LLM router" is one of the most saturated hackathon categories.

---

### 03. SNH-AI-03 — MemoryMesh: Conflict-Aware Long-Term AI Memory *(REJECTED — 82.45)*
1. **What judges expect:** Bi-temporal fact resolution (`valid_from`, `valid_to`), contradiction detection, source trust weighting, and dependency cascading.
2. **Typical competing build:** ChromaDB vector search + an LLM prompt asking "does X contradict Y?".
3. **What would make ours better:** Bi-temporal belief-propagation hypergraph with NLI + provenance truth-maintenance.
4. **Why rejected:** Extracting structured relational triples and subtle contextual scopes from free-form text without an external LLM requires brittle local NLP pipelines on CPU when judges test adversarial phrasing live. Visually, text-card memory updates have less visceral 3-minute stage impact than watching counterfactual physics trajectories diverge under live `do()` interventions.

---

### 04. SNH-AI-04 — SenseFusion: AI for Missing-Sensor Intelligence *(REJECTED — 79.70)*
1. **What judges expect:** Live multimodal fusion across 3+ distinct sensor modalities (e.g., vision, audio, vibration) with calibrated epistemic uncertainty and observed-vs-inferred separation.
2. **Typical competing build:** Tabular column imputation pretending columns are "sensors."
3. **What would make ours better:** Cross-modal masked latent Kalman/variational state-space fusion with conformal intervals.
4. **Why rejected:** Without physical camera/microphone/accelerometer hardware rigs on stage or a GPU for real-time video/audio encoders, browser demos rely on pre-recorded waveforms where judges inevitably question whether true high-dimensional cross-modal perception is occurring.

---

### 05. SNH-AI-05 — TrustChain AI: Self-Auditing AI Decision Engine *(REJECTED — 80.15)*
1. **What judges expect:** Machine-readable decision traces, conflict detection, policy verification, and post-outcome Bayesian confidence recalibration.
2. **Typical competing build:** Loan/insurance approval rule dashboard with static JSON logs.
3. **What would make ours better:** Counterfactual error attribution + online isotonic/beta calibration across evidence sources.
4. **Why rejected:** Overlaps heavily with enterprise workflow/rule-engine UIs and feels less algorithmically surprising in a 3-minute live demo than discovering hidden causal physics from raw telemetry and preventing catastrophic system failure via mathematical graph mutilation.

---

## 3. Strategic Conclusion

**CausalTwin (`SNH-AI-01`)** maximizes our probability of winning because:
1. It tackles one of the deepest foundational problems in modern AI (**Correlation vs. Interventional Causality**, Pearl's Ladder Rungs 1–3).
2. Every visualization in the UI—directed lag/instantaneous edges, severed `do()` links, uncertainty bands, counterfactual Pareto frontiers, and correlation-trap warnings—is backed 100% by real matrix optimization and structural equation math executing locally in `<250 ms`.
3. Its benchmark evaluation against conventional ML (`GBDT + SHAP`) exposes dramatic, undeniable failure modes (such as 0% effect on symptom interventions and catastrophic backfire on feedback compensators) that judges can verify interactively in real time.
