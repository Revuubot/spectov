# THREE-MINUTE LIVE DEMO SCRIPT — CausalTwin ("THE INVESTIGATION BOARD")

> **Target Duration:** 3 minutes (180 seconds)
> **Mode:** 100% Offline-Safe Local Execution (`http://localhost:5173` + `http://127.0.0.1:8000`)
> **Primary Case File:** `CASE FILE No. PLASMA-T360` — *300mm RF Plasma Etch Chamber*

---

## [0:00 – 0:40] 1. THE FLOOR — Plant Schematic, Failure Dial & Sensor Sabotage

**On-Screen Action:**
- Open **`http://localhost:5173`** on Manila Folder Tab **`[1] THE FLOOR`** (press `SKIP TOUR` or walk through the 4-card Field Briefing).
- Point to the **`CASE ACTIVE`** brick-red stamp in the Case File header and the **85.4% Failure Probability Dial** (hatched orange arc = 90% confidence interval).

**Speaker:**
> "Look at Case File `PLASMA-T360` on **THE FLOOR**. Our 300mm wafer plasma etch chamber is at **85.4% failure probability**. Six plant gauges are moving at once: **Chuck Core Temp**, **Outer Casing IR**, and the **Auto Aux Blower** all correlate above `+0.80` with failure.
>
> Conventional ML can tell you an alarm is ringing—it cannot tell which knob prevents the failure. Watch what happens on our **Sensor Sabotage Bench** when we `KILL` a live sensor: CausalTwin re-runs `II-DYNOTEARS` discovery on the backend and quantifies the exact drop in structural confidence rather than inventing numbers."

**On-Screen Action:**
- Click **`KILL`** next to `Chuck Core Temp` → show the mustard **Before/After Confidence & Stability** strip update, then click **`RESTORE CLEAN SENSOR`**.

---

## [0:40 – 1:45] 2. THE BOARD — Pinned Strings, 3D Confounder Flip, Ripple & Truth Peel-Back

**On-Screen Action:**
- Press **`2`** (or click Manila Folder Tab **`[2] THE BOARD`**).
- Click the mustard **`???` (`SUSPECT CONFOUNDER`)** card on the left → watch it **3D-flip** to reveal `Fab Chiller Load` and its exogenous confounding evidence!

**Speaker:**
> "Welcome to **THE INVESTIGATION BOARD**. Every variable is a pinned index card connected by yarn strings:
> - **Solid cobalt strings** stamped `CAUSAL` are proven interventional mechanisms.
> - **Dashed brick-red strings** stamped `CORRELATED ONLY` expose spurious symptoms like `Outer Casing IR`.
> - **Dotted mustard strings** mark unresolved or feedback loops.
>
> Watch the **Grab-a-Knob Ripple**: when we drag the `Coolant Valve Opening` slider right on its card, `/simulate-do` executes in **under 35 milliseconds**—the causal pulse ripples across `Coolant Flow` → `Chuck Core Temp` → `Wafer Failure Hazard` in lag order, swinging the Failure Dial down via spring physics while non-causal decoy cards **do not move**!"

**On-Screen Action:**
1. Drag the slider on **`Coolant Valve Opening`** or click **`STAMP & SIMULATE MINDO DO()`** on the Investigator Recommendation sticky note (`87.7% → 6.6%`, 90% CI `[5.5%, 7.4%]`).
2. Press **`T`** (**`PEEL BACK TO TRUTH`**) to overlay ground-truth verification stamps (`✓ HIT`, `✗ MISS`, `✗ FALSE`).
3. Drag the bottom **Regime Time Scrubber** left across `REGIME SHIFT (TICK #280)` to show the graph dynamically rewiring between the pre-fault nominal window and active crisis window.
4. Click any node or string to open the **Dossier Inspector Drawer** showing the GAM structural equation, bootstrap stability, and ICP invariance score.

---

## [1:45 – 2:35] 3. SCOREBOARD — "Pick Your Fix" vs. GBDT-SHAP in the True Simulator

**On-Screen Action:**
- Press **`3`** (or click Manila Folder Tab **`[3] SCOREBOARD`**).
- In **"PICK YOUR FIX"**, select a decoy sensor (e.g., `Outer Casing IR`) or an actuator, and click **`TEST ALL 3 IN SIMULATOR`**.

**Speaker:**
> "Don't take our model's word for it—test it in the **true physics simulator**.
>
> Look at the three realized outcomes side-by-side:
> 1. **GBDT-SHAP Baseline** picks `Chuck Core Temp`—an unactuated internal state (`CORRELATED ONLY`), yielding **zero actionable failure reduction** (`~85%` realized risk).
> 2. **CausalTwin (`MinDo`)** opens the **Coolant Valve (+74.5%)** and trims **RF Bias Power (−10.3%)**, slashing realized simulator failure risk down into the safe zone!"

---

## [2:35 – 3:00] 4. Official 12-Episode Evaluation Dossier & Automated Demo Mode

**On-Screen Action:**
- Point to the hatched hand-rolled SVG charts (**FIG A** & **FIG B**) and click **`DOWNLOAD MARKDOWN`**.

**Speaker:**
> "Across 4 domains and 12 seeded crisis episodes, CausalTwin achieves **0.894 Structural F1** (vs **0.211** for GBDT-SHAP), **91.7% true-oracle crisis stabilization**, and a **0.0% backfire rate**—100% offline, reproducible, and ready for the plant floor."
