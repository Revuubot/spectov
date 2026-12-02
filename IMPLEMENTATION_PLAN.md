# IMPLEMENTATION PLAN — CausalTwin (`SNH-AI-01`)

## Phase Checklist

- [x] **Phase 1: Workspace Inspection & Competitive Selection**
  - [x] Audit local Python 3.12, Node.js v24.13, scientific stack (`numpy`, `scipy`, `scikit-learn`, `networkx`, `fastapi`, `SQLAlchemy`), and CPU/API constraints.
  - [x] Score all 5 hackathon problem statements using the mandatory weighted matrix (`PROJECT_SELECTION.md`).
  - [x] Design complete modular system architecture (`ARCHITECTURE.md`).

- [x] **Phase 2: Ground-Truth Dynamical Digital Twins & Datasets (`backend/scenarios/`)**
  - [x] Implement 4 realistic nonlinear discrete-time dynamical systems with hidden ground-truth SCM equations, controllable actuators, exogenous confounders, automatic feedback compensators, epiphenomenal symptom traps, and discrete operational event streams:
    1. `plasma-etch-chamber` (Semiconductor RF Plasma Etch Thermal-Fluid System)
    2. `cloud-payment-cluster` (Kubernetes FinTech Payment Microservices Cluster)
    3. `grid-bess-thermal` (100MWh Grid Battery Energy Storage System)
    4. `cnc-spindle-cell` (Aerospace Ultra-Precision CNC Spindle Cell)
  - [x] Implement custom CSV/JSON dataset validation & ingestion + generate `data/sample_custom_twin.csv`.

- [x] **Phase 3: Core Causal AI Engine (`backend/engine/`)**
  - [x] `discovery.py`: Implement `II-DYNOTEARS` (Augmented Lagrangian continuous acyclic SVAR + Forward-Backward Orthogonalized Markov Blanket + Event-Anchored Interventional Regime Invariance + Control-Theoretic Feedback Excitation + block-bootstrap confidence + structural role classification).
  - [x] `scm.py`: Implement `ANM-SCM` (bootstrap ensemble Generalized Additive Nonlinear structural mechanisms + residual abduction + surgical `do()` graph mutilation + compiled NumPy topological rollout with 10th–90th percentile CIs).
  - [x] `optimizer.py`: Implement `MinDo` constrained sparse counterfactual optimizer, Pareto frontier generator, and paired Correlation Trap / Backfire detector.
  - [x] `baselines.py`: Implement `GBDT-SHAP`, `VAR-Granger`, and `PC-Observational` baselines.
  - [x] `streaming.py` & `explainer.py` & `pipeline.py`: Implement sliding-window telemetry streaming + CUSUM drift updates + deterministic causal trace & optional Groq LLM narrative synthesis.

- [x] **Phase 4: Reproducible Evaluation & Benchmark Framework (`backend/evaluation/` & `scripts/`)**
  - [x] Implement multi-domain ground-truth physics oracle benchmark (`benchmark.py` & `scripts/run_benchmark.py`).
  - [x] Run head-to-head evaluation against all 3 baselines; verify metrics (0.894 Structural F1, 91.7% crisis stabilization, 0.0% backfire) and export `data/benchmark_results.json` & `BENCHMARK_REPORT.md`.

- [x] **Phase 5: FastAPI Backend & Persistence (`backend/` & `tests/`)**
  - [x] Implement SQLite persistence (`database.py`), Pydantic schemas (`schemas.py`), and FastAPI server (`main.py`).
  - [x] Write and execute comprehensive `pytest` suite (`tests/test_engine.py`, `tests/test_api.py` — 5/5 passed).

- [x] **Phase 6: Enterprise React + TypeScript Frontend (`frontend/`)**
  - [x] Scaffold Vite + React + TypeScript + Tailwind CSS + Recharts + Lucide UI (`npm run build` verified).
  - [x] Build Interactive Causal DAG vs. Correlation Web visualizer with live `do()` edge-severing animation (`CausalGraphCanvas.tsx`).
  - [x] Build Real-Time What-If Counterfactual Simulator with 90% uncertainty bands (`WhatIfSimulator.tsx`).
  - [x] Build `MinDo` Intervention Advisor, Correlation Trap Inspector, Live Telemetry Streamer, Architecture View, Audit Ledger, Custom Upload Modal, and Benchmark Dashboard.

- [x] **Phase 7: End-to-End Verification & Competition Deliverables**
  - [x] Build & run backend (`127.0.0.1:8000`) + frontend (`localhost:5173`) servers and verify all proxied user flows end-to-end.
  - [x] Author `.env.example`, `requirements.txt`, `README.md`, `PITCH.md`, `DEMO_SCRIPT.md`, and `JUDGE_QA.md` (32 expert Q&As).
