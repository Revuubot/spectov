# CausalTwin — Counterfactual Structural Digital Twin

**CausalTwin** discovers *why* a dynamic system is failing and computes the smallest safe intervention that prevents it. Rather than stopping at associative failure prediction ($P(\text{Failure} \mid X)$), CausalTwin learns directed dynamic causal structure from multivariate telemetry and operational event logs (`II-DYNOTEARS`), runs Pearlian `do()`-calculus counterfactual rollouts (`ANM-SCM`), and solves a sparse constrained optimization (`MinDo`) surfaced through **The Investigation Board** UI.

---

## Architecture Overview

- **`backend/engine/`**
  - `discovery.py` (`II-DYNOTEARS`): Continuous acyclic SVAR ($\text{tr}(e^{W_0 \circ W_0}) - d = 0$) + forward-backward Markov blanket refinement + event-anchored regime invariance (`ICP`) & control-theoretic excitation windows.
  - `scm.py` (`ANM-SCM`): 15-member bootstrap ensemble of Generalized Additive Nonlinear Ridge structural equations (`<15 ms` compiled NumPy `do()` rollouts with 90% confidence intervals).
  - `optimizer.py` (`MinDo`): Sparse ($\ell_1 + \ell_0$) chance-constrained actuator search + symptom decoy and feedback-backfire trap detection.
  - `baselines.py`: Head-to-head `GBDT-SHAP`, `VAR-Granger`, and `PC-Observational` baselines.
- **`backend/scenarios/twins.py`**: Four nonlinear dynamical Digital Twins (*300mm RF Plasma Etch*, *FinTech K8s Payment Cluster*, *100MWh Grid BESS*, *5-Axis Aerospace CNC*) + custom CSV ingestion.
- **`backend/main.py` & `database.py`**: Async FastAPI REST API (`/api/v1`) + SQLite audit persistence.
- **`frontend/`**: React 18 + TypeScript + Vite + `@xyflow/react` + Framer Motion + Zustand + TanStack Query across three Investigation Board workspaces:
  1. **`[1] THE FLOOR`** — Dynamic SVG plant schematic, signal gauges, Failure Probability Dial, rotary detent knobs, and Sensor Sabotage Bench.
  2. **`[2] THE BOARD`** — Pinned index-card causal corkboard, 3D-flipping confounder card, lag-ordered `/whatif` ripple (`p50 = 107 ms`), regime scrubber, and ground-truth peel-back overlay.
  3. **`[3] SCOREBOARD`** — Replayable `"Pick Your Fix"` 3-way true-simulator challenge, hatched SVG benchmark charts (`0.894` F1, `91.7%` stabilization, `0.0%` backfire), and report downloads.

---

## Quickstart

### Install Dependencies
```powershell
Copy-Item .env.example .env -ErrorAction SilentlyContinue
pip install -r requirements.txt
cd frontend
npm install
cd ..
```

### Run Dev Stack (One Command)
```powershell
.\start-dev.ps1
```
- **UI:** `http://localhost:5173`
- **API & Docs:** `http://127.0.0.1:8000/docs`

### Tests & Production Build
```powershell
# Backend & engine tests + reproducible benchmark
python -m pytest tests/ -v
python scripts/run_benchmark.py

# Frontend checks, unit tests, production build & Playwright E2E
cd frontend
npm run typecheck
npm run lint
npm test
npm run build
npm run test:e2e
```
