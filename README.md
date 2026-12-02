# CausalTwin — AI That Discovers Why a System Is Failing (`SNH-AI-01`)

**CausalTwin** is an end-to-end **Counterfactual Structural Digital Twin & Minimum-Intervention AI System** featuring **"THE INVESTIGATION BOARD"**—a tactile detective's case-board and analog plant control-desk interface. Rather than stopping at associative failure prediction ($P(\text{Failure} \mid X)$), CausalTwin continuously discovers directed dynamic causal structure from heterogeneous telemetry and event logs (`II-DYNOTEARS`), executes Judea Pearl's `do()`-calculus counterfactual simulations (`ANM-SCM`), and solves a sparse constrained optimization (`MinDo`) to recommend the **smallest safe intervention** that prevents failure.

---

## One-Command Dev Start (Backend + Frontend)

### Prerequisites
- **Python 3.11+** (tested on Python 3.12)
- **Node.js 18+** and **npm** (tested on Node v24.13)

### Install Once
```powershell
Copy-Item .env.example .env -ErrorAction SilentlyContinue
pip install -r requirements.txt
cd frontend
npm install
cd ..
```

### Launch Everything with One Command
```powershell
.\start-dev.ps1
```
- **Investigation Board UI:** `http://localhost:5173`
- **FastAPI Backend & Docs:** `http://127.0.0.1:8000/docs`

*(Or start in two separate terminals: `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000` and `cd frontend && npm run dev`.)*

---

## Production Build & Automated Testing

```powershell
# Backend unit, mathematical property & FastAPI integration tests
python -m pytest tests/ -v

# Frontend TypeScript check, ESLint, Vitest unit tests & production bundle
cd frontend
npm run typecheck
npm run lint
npm test
npm run build
npm run preview   # Serves production build on http://localhost:4173

# End-to-end Playwright suite (with backend & frontend running)
npm run test:e2e
```

---

## Three Investigation Screens

1. **`[1] THE FLOOR`:** Dynamic SVG plant piping schematic built from backend nodes, live signal gauges with play/pause/scrub transport, spring-physics Failure Probability Dial (hatched arc = 90% CI; `"CAN'T TELL"` on abstain), physical rotary detent knobs, and a **Sensor Sabotage Bench** (`KILL` / `+NOISE`) that re-runs backend discovery to show before/after confidence shifts.
2. **`[2] THE BOARD`:** Corkboard of pinned index-card nodes (`@xyflow/react`) connected by solid cobalt (`CAUSAL`), dashed brick (`CORRELATED ONLY`), and dash-dot mustard (`UNRESOLVED`) strings; 3D-flipping `"???"` hidden confounder card; lag-ordered **Grab-a-Knob Ripple** (`p50 = 107 ms` `/whatif` RTT); bottom **Regime Time Scrubber**; **`Peel Back to Truth [T]`** overlay; Investigator Recommendation sticky note; and Dossier Side Drawer.
3. **`[3] SCOREBOARD`:** Replayable **"Pick Your Fix"** 3-way true-simulator challenge (User vs. `GBDT-SHAP` Baseline vs. `CausalTwin`), hand-rolled hatched SVG benchmark & robustness charts across 12 crisis episodes (`0.894` Structural F1, `91.7%` crisis stabilization, `0.0%` backfire), and JSON/Markdown report downloads.

---

## Key Documentation
- [`FRONTEND_NOTES.md`](file:///c:/Users/91966/spectov/FRONTEND_NOTES.md) — UI architecture, token system, measured `/whatif` latency, and limitations.
- [`DEMO_SCRIPT.md`](file:///c:/Users/91966/spectov/DEMO_SCRIPT.md) — 3-minute live walkthrough matching The Investigation Board UI.
- [`ARCHITECTURE.md`](file:///c:/Users/91966/spectov/ARCHITECTURE.md) — Mathematical & backend system architecture.
- [`BENCHMARK_REPORT.md`](file:///c:/Users/91966/spectov/BENCHMARK_REPORT.md) — Reproducible 12-episode oracle evaluation report.
- [`PROJECT_SELECTION.md`](file:///c:/Users/91966/spectov/PROJECT_SELECTION.md) · [`PITCH.md`](file:///c:/Users/91966/spectov/PITCH.md) · [`JUDGE_QA.md`](file:///c:/Users/91966/spectov/JUDGE_QA.md).
