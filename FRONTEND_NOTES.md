# FRONTEND ENGINEERING NOTES — "THE INVESTIGATION BOARD"

## 1. Backend Changes Made
**None (`0` files modified in `/backend` or `/tests`).**
Per the explicit constraint (`"make changes the UI only"`), the existing FastAPI backend, causal engine (`II-DYNOTEARS + ANM-SCM + MinDo`), evaluation pipeline, and database schema were left completely untouched. Every Investigation Board capability is powered strictly by the real `/api/v1` endpoints:

| Investigation Board Feature | Real Backend Endpoint Called |
|---|---|
| Case boot, nodes, roles, lags, `crisis_start_tick`, telemetry, traps, MinDo recommendation | `POST /api/v1/analyze/{scenario_id}` |
| Detent knobs, corkboard sliders, lag-ordered ripple & Failure Dial CI swing | `POST /api/v1/simulate-do` (debounced `65ms` + `AbortController` cancellation) |
| Live telemetry stream advance & realized intervention rollout ("Pick Your Fix" & Demo Mode) | `POST /api/v1/stream-step/{scenario_id}` (steps `_step_physics_equations` in the true simulator) |
| Sensor Sabotage (`KILL` flatline / `+NOISE` injection) & Regime Scrubber windowed rewiring | `POST /api/v1/ingest-custom` (runs live `II-DYNOTEARS` discovery & confidence estimation on the modified/windowed telemetry slice) |
| Scoreboard metrics, robustness sweeps & report downloads | `GET /api/v1/benchmarks` & `GET /api/v1/benchmarks/report.md` |
| System readiness & optional Groq availability check | `GET /api/v1/health` & `GET /api/v1/scenarios` |

---

## 2. Design Token Architecture & Visual Rules
- All palette hex codes (`#F2EBDD`, `#FBF7EE`, `#16130F`, `#FF5A1F`, `#1F4FFF`, `#E8B923`, `#C8321E`) live exclusively in [`frontend/src/styles/tokens.js`](file:///c:/Users/91966/spectov/frontend/src/styles/tokens.js) (+ TypeScript declarations in [`tokens.d.ts`](file:///c:/Users/91966/spectov/frontend/src/styles/tokens.d.ts)).
- [`tailwind.config.js`](file:///c:/Users/91966/spectov/frontend/tailwind.config.js) overrides Tailwind's default palette (`colors: TOKENS.colors`, `boxShadow: TOKENS.shadows`), making forbidden purple/violet/indigo/green/teal classes impossible to use.
- Zero gradients, zero glassmorphism/blur, zero soft shadows (`4px 4px 0 #16130F` hard offset shadows and `2px` ink borders throughout), inline SVG `<feTurbulence>` paper grain, deterministic FNV-1a hash card tilts (`deterministicTilt`), `Bricolage Grotesque` headings, and `IBM Plex Mono` readouts.

---

## 3. Measured `/whatif` (`POST /api/v1/simulate-do`) Round-Trip Latency
To eliminate Vite's ~130ms Node dev-proxy hop on Windows, [`client.ts`](file:///c:/Users/91966/spectov/frontend/src/api/client.ts) connects directly to `http://127.0.0.1:8000/api/v1` on local loopback (honoring `VITE_API_BASE` when set). Every call logs `[CausalTwin /whatif] ... rtt=XX.Xms` to the console and displays live in the Case File header.

Measured end-to-end HTTP round-trip latency against the live FastAPI + SQLite backend (`horizon=20`, 15-member bootstrap GAM-SCM rollout + SQLite experiment commit):
- **Min RTT:** `100.1 ms`
- **Median (`p50`) RTT:** **`107.1 ms`** *(target: `< 150 ms` — met)*
- **Mean RTT:** `113.4 ms`
- **95th Percentile (`p95`) RTT:** **`120.1 ms`**
- **Playwright Headless Edge First-Interaction RTT:** **`138.7 ms`**
*(Note: Pure Python NumPy SCM compute takes `<15 ms`; the remaining ~90 ms is SQLite transactional disk `fsync` in `save_counterfactual_experiment` when persisting non-empty `do()` experiments.)*

---

## 4. Known Limitations
1. **Peel-Back-to-Truth Scope:** Built-in synthetic twins (`is_synthetic === true`) compare backend-discovered edges against the canonical simulator edge list mirrored from `backend/scenarios/twins.py` ([`scenarioTruthCatalog.ts`](file:///c:/Users/91966/spectov/frontend/src/data/scenarioTruthCatalog.ts)). On sabotaged or user-uploaded telemetry (`is_synthetic === false`), no oracle exists, so the Truth Overlay displays `"CAN'T TELL — UPLOADED OR SABOTAGED TELEMETRY HAS NO ORACLE GROUND TRUTH"`.
2. **Windowed Regime Scrubber Minimum Sample Size:** Because `POST /api/v1/ingest-custom` enforces `≥ 30` rows for statistical discovery stability, the bottom Regime Time Scrubber bounds its minimum window at `35%` of the 96-tick telemetry window (`≥ 34` rows).
3. **Physical Actuation Parity in "Pick Your Fix":** Matching `benchmark.py`'s `enforce_physical_actuation=True`, non-actuated internal states (`causal_mediator`, `exogenous_confounder`) cannot be clamped by operator software during `Pick Your Fix` rounds; picking a read-only internal state leaves physical actuators unchanged (`~0 pp` realized drop).
