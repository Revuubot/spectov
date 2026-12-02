"""Multi-domain Ground-Truth Dynamical Digital Twins & Custom Ingestion.

IMPORTANT ARCHITECTURAL BOUNDARY:
- `generate_twin_dataset` exposes ONLY observable time-series (`telemetry`),
  discrete operational event logs (`events`), variable metadata (units, actuator
  controllability, physical min/max bounds), and target variable name to the AI engine.
- `get_ground_truth_graph` and `oracle_simulate_do` are strictly reserved for the
  evaluation benchmark (`backend/evaluation/benchmark.py`) to compute objective
  ground-truth accuracy and post-intervention true physics outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import io
from typing import Any

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@dataclass(frozen=True)
class VariableSpec:
    name: str
    label: str
    unit: str
    controllable: bool
    min_val: float
    max_val: float
    nominal: float
    cost_weight: float = 1.0
    description: str = ""
    true_role: str = "mediator"  # Used ONLY by evaluation oracle


@dataclass(frozen=True)
class DiscreteEvent:
    tick: int
    timestamp: str
    event_type: str
    target_var: str
    magnitude: float
    source: str
    description: str


@dataclass
class TwinScenarioDataset:
    scenario_id: str
    name: str
    domain: str
    subtitle: str
    description: str
    target_var: str
    is_synthetic: bool
    variables: list[VariableSpec]
    telemetry: pd.DataFrame
    events: list[DiscreteEvent]
    timestamps: list[str]
    crisis_start_tick: int
    ground_truth_edges: list[dict[str, Any]] = field(default_factory=list)


SCENARIO_CATALOG: dict[str, dict[str, Any]] = {
    "plasma-etch-chamber": {
        "name": "300mm RF Plasma Etch Chamber",
        "domain": "Semiconductor Manufacturing",
        "subtitle": "Electrostatic chuck thermal runaway, feedback fan confounding & IR symptom trap",
        "description": (
            "A sub-5nm wafer plasma etch chamber experiencing escalating wafer fracture & arc hazard "
            "(>82% failure probability). Features fab chilled-water header confounding, an automatic "
            "emergency cooling fan feedback loop (positively correlated with failure), and an outer "
            "casing IR gauge (epiphenomenal symptom with 0% interventional impact)."
        ),
        "target_var": "failure_risk",
        "variables": [
            VariableSpec(
                "ambient_fab_load", "Fab Chiller Load", "%", False, 20.0, 95.0, 52.0, 1.0,
                "Facility-wide chilled-water demand affecting supply header pressure", "exogenous_confounder"
            ),
            VariableSpec(
                "coolant_valve_pct", "Coolant Valve Opening", "%", True, 25.0, 100.0, 74.0, 0.85,
                "Proportional chiller flow control valve (controllable actuator)", "root_actuator"
            ),
            VariableSpec(
                "rf_bias_power_kw", "RF Bias Power", "kW", True, 2.0, 5.8, 3.8, 1.25,
                "Wafer chuck RF plasma bias power setpoint (controllable actuator)", "root_actuator"
            ),
            VariableSpec(
                "chamber_pressure_mtorr", "Chamber Pressure", "mTorr", True, 18.0, 80.0, 42.0, 0.95,
                "Throttle exhaust pressure setpoint (controllable actuator)", "root_actuator"
            ),
            VariableSpec(
                "coolant_flow_lpm", "Chuck Coolant Flow", "L/min", False, 3.0, 26.0, 17.5, 1.0,
                "Actual helium/liquid heat-transfer flow through electrostatic chuck", "causal_mediator"
            ),
            VariableSpec(
                "chuck_temp_c", "Chuck Core Temp", "°C", False, 42.0, 112.0, 62.0, 1.0,
                "Electrostatic chuck internal temperature driving wafer thermal stress", "causal_mediator"
            ),
            VariableSpec(
                "emergency_fan_rpm", "Auto Aux Blower", "RPM", False, 1100.0, 4600.0, 1450.0, 1.1,
                "Proportional thermal safety blower that ramps up when Chuck Temp rises", "feedback_compensator"
            ),
            VariableSpec(
                "plasma_impedance_ohm", "Plasma Impedance", "Ω", False, 35.0, 96.0, 56.0, 1.0,
                "Sheath RF impedance sensitive to chamber pressure, RF power, and temperature", "causal_mediator"
            ),
            VariableSpec(
                "casing_ir_index", "Outer Casing IR", "AU", False, 15.0, 105.0, 48.0, 1.0,
                "External infrared housing radiometer (pure downstream symptom indicator)", "epiphenomenon_symptom"
            ),
            VariableSpec(
                "failure_risk", "Wafer Failure Hazard", "prob", False, 0.0, 1.0, 0.06, 1.0,
                "Instantaneous probability of wafer thermal micro-crack or plasma arc fault", "failure_indicator"
            ),
        ],
        "ground_truth_edges": [
            {"source": "coolant_valve_pct", "target": "coolant_flow_lpm", "lag": 0, "sign": 1},
            {"source": "ambient_fab_load", "target": "coolant_flow_lpm", "lag": 0, "sign": -1},
            {"source": "coolant_flow_lpm", "target": "chuck_temp_c", "lag": 0, "sign": -1},
            {"source": "rf_bias_power_kw", "target": "chuck_temp_c", "lag": 0, "sign": 1},
            {"source": "emergency_fan_rpm", "target": "chuck_temp_c", "lag": 1, "sign": -1},
            {"source": "chuck_temp_c", "target": "emergency_fan_rpm", "lag": 0, "sign": 1},
            {"source": "chamber_pressure_mtorr", "target": "plasma_impedance_ohm", "lag": 0, "sign": 1},
            {"source": "rf_bias_power_kw", "target": "plasma_impedance_ohm", "lag": 0, "sign": 1},
            {"source": "chuck_temp_c", "target": "plasma_impedance_ohm", "lag": 1, "sign": 1},
            {"source": "chuck_temp_c", "target": "casing_ir_index", "lag": 0, "sign": 1},
            {"source": "ambient_fab_load", "target": "casing_ir_index", "lag": 0, "sign": 1},
            {"source": "chuck_temp_c", "target": "failure_risk", "lag": 0, "sign": 1},
            {"source": "plasma_impedance_ohm", "target": "failure_risk", "lag": 0, "sign": 1},
        ],
    },
    "cloud-payment-cluster": {
        "name": "FinTech Kubernetes Payment Cluster",
        "domain": "Cloud Infrastructure & SRE",
        "subtitle": "Retry storm amplification, DB connection contention & HPA autoscaler confounding",
        "description": (
            "A high-throughput payment authorization cluster suffering checkout SLO collapse (~85% outage risk). "
            "Tight client retry backoff and throttled DB connection pools trigger a nonlinear retry storm, while "
            "HPA pod autoscaling correlates strongly with outage alerts despite mitigating load."
        ),
        "target_var": "failure_risk",
        "variables": [
            VariableSpec(
                "traffic_surge_rps", "Ingress Checkout RPS", "req/s", False, 400.0, 2400.0, 1050.0, 1.0,
                "External merchant payment traffic demand", "exogenous_confounder"
            ),
            VariableSpec(
                "db_pool_limit", "DB Max Connections", "conns", True, 60.0, 320.0, 210.0, 0.80,
                "PostgreSQL connection pool ceiling per shard (controllable config)", "root_actuator"
            ),
            VariableSpec(
                "retry_backoff_ms", "Client Retry Backoff", "ms", True, 40.0, 800.0, 380.0, 0.70,
                "Gateway exponential backoff base interval (controllable config)", "root_actuator"
            ),
            VariableSpec(
                "cache_ttl_sec", "Auth Token Cache TTL", "s", True, 15.0, 300.0, 140.0, 0.65,
                "Distributed Redis session validation TTL (controllable config)", "root_actuator"
            ),
            VariableSpec(
                "db_lock_wait_ms", "DB Lock Contention", "ms", False, 2.0, 220.0, 18.0, 1.0,
                "Database row/pool wait latency under ingress + retry load", "causal_mediator"
            ),
            VariableSpec(
                "retry_storm_qps", "Retry Amplification QPS", "req/s", False, 10.0, 1800.0, 95.0, 1.0,
                "Secondary internal retry traffic triggered by slow DB responses & short backoff", "causal_mediator"
            ),
            VariableSpec(
                "hpa_active_pods", "HPA Worker Replicas", "pods", False, 8.0, 64.0, 18.0, 1.1,
                "Kubernetes Horizontal Pod Autoscaler count reacting to latency spikes", "feedback_compensator"
            ),
            VariableSpec(
                "pager_alert_rate", "Observability Alert Rate", "alerts/m", False, 0.0, 95.0, 4.0, 1.0,
                "Downstream PagerDuty/Prometheus symptom counter (zero upstream effect)", "epiphenomenon_symptom"
            ),
            VariableSpec(
                "failure_risk", "SLO Breach Probability", "prob", False, 0.0, 1.0, 0.05, 1.0,
                "Probability of p99 > 2000ms payment gateway cascading failure", "failure_indicator"
            ),
        ],
        "ground_truth_edges": [
            {"source": "traffic_surge_rps", "target": "db_lock_wait_ms", "lag": 0, "sign": 1},
            {"source": "db_pool_limit", "target": "db_lock_wait_ms", "lag": 0, "sign": -1},
            {"source": "cache_ttl_sec", "target": "db_lock_wait_ms", "lag": 0, "sign": -1},
            {"source": "retry_storm_qps", "target": "db_lock_wait_ms", "lag": 1, "sign": 1},
            {"source": "hpa_active_pods", "target": "db_lock_wait_ms", "lag": 1, "sign": -1},
            {"source": "db_lock_wait_ms", "target": "retry_storm_qps", "lag": 0, "sign": 1},
            {"source": "retry_backoff_ms", "target": "retry_storm_qps", "lag": 0, "sign": -1},
            {"source": "db_lock_wait_ms", "target": "hpa_active_pods", "lag": 0, "sign": 1},
            {"source": "db_lock_wait_ms", "target": "pager_alert_rate", "lag": 0, "sign": 1},
            {"source": "retry_storm_qps", "target": "pager_alert_rate", "lag": 0, "sign": 1},
            {"source": "db_lock_wait_ms", "target": "failure_risk", "lag": 0, "sign": 1},
            {"source": "retry_storm_qps", "target": "failure_risk", "lag": 0, "sign": 1},
        ],
    },
    "grid-bess-thermal": {
        "name": "100MWh Grid Battery Storage (BESS)",
        "domain": "Clean Energy & Smart Grid",
        "subtitle": "Lithium-iron-phosphate cell thermal precursor, BMS louver loop & off-gas sensor",
        "description": (
            "Utility-scale battery storage rack facing thermal protection trip & cell venting risk (~81%). "
            "High peak-shaving dispatch combined with glycol pump throttling elevates cell core temperature; "
            "automated BMS cooling louvers correlate with alarm risk while cabinet skin akustics act as a pure symptom."
        ),
        "target_var": "failure_risk",
        "variables": [
            VariableSpec(
                "ambient_solar_c", "Enclosure Solar Temp", "°C", False, 15.0, 48.0, 28.0, 1.0,
                "External desert solar thermal load on inverter/battery container", "exogenous_confounder"
            ),
            VariableSpec(
                "grid_dispatch_mw", "Active Dispatch Power", "MW", True, 10.0, 95.0, 48.0, 1.2,
                "Grid inverter discharge/charge power command (controllable actuator)", "root_actuator"
            ),
            VariableSpec(
                "glycol_pump_hz", "Chiller Glycol Pump", "Hz", True, 22.0, 60.0, 48.0, 0.75,
                "Variable-frequency drive speed for liquid cold-plate loop (controllable actuator)", "root_actuator"
            ),
            VariableSpec(
                "balancing_current_a", "Active Cell Balancing", "A", True, 0.5, 12.0, 3.0, 0.85,
                "BMS resistive/inductive cell equalization current setpoint (controllable actuator)", "root_actuator"
            ),
            VariableSpec(
                "cell_core_temp_c", "Rack Cell Core Temp", "°C", False, 22.0, 68.0, 34.0, 1.0,
                "Internal jelly-roll temperature estimated across peak LFP modules", "causal_mediator"
            ),
            VariableSpec(
                "voltage_spread_mv", "Cell Delta-V Spread", "mV", False, 8.0, 145.0, 28.0, 1.0,
                "Inter-cell voltage imbalance driving localized over-discharge stress", "causal_mediator"
            ),
            VariableSpec(
                "bms_louver_pct", "Auto Emergency Louvers", "%", False, 10.0, 100.0, 22.0, 1.0,
                "BMS forced-air intake dampers triggered by high cell temperature", "feedback_compensator"
            ),
            VariableSpec(
                "cabinet_ir_glow", "Cabinet Thermal Camera", "AU", False, 10.0, 98.0, 32.0, 1.0,
                "Container wall thermal camera index (downstream symptom only)", "epiphenomenon_symptom"
            ),
            VariableSpec(
                "failure_risk", "Thermal Trip Hazard", "prob", False, 0.0, 1.0, 0.05, 1.0,
                "Probability of rack contactor trip or thermal runaway cascade", "failure_indicator"
            ),
        ],
        "ground_truth_edges": [
            {"source": "ambient_solar_c", "target": "cell_core_temp_c", "lag": 0, "sign": 1},
            {"source": "grid_dispatch_mw", "target": "cell_core_temp_c", "lag": 0, "sign": 1},
            {"source": "glycol_pump_hz", "target": "cell_core_temp_c", "lag": 0, "sign": -1},
            {"source": "bms_louver_pct", "target": "cell_core_temp_c", "lag": 1, "sign": -1},
            {"source": "cell_core_temp_c", "target": "bms_louver_pct", "lag": 0, "sign": 1},
            {"source": "grid_dispatch_mw", "target": "voltage_spread_mv", "lag": 0, "sign": 1},
            {"source": "balancing_current_a", "target": "voltage_spread_mv", "lag": 0, "sign": -1},
            {"source": "cell_core_temp_c", "target": "voltage_spread_mv", "lag": 1, "sign": 1},
            {"source": "cell_core_temp_c", "target": "cabinet_ir_glow", "lag": 0, "sign": 1},
            {"source": "ambient_solar_c", "target": "cabinet_ir_glow", "lag": 0, "sign": 1},
            {"source": "cell_core_temp_c", "target": "failure_risk", "lag": 0, "sign": 1},
            {"source": "voltage_spread_mv", "target": "failure_risk", "lag": 0, "sign": 1},
        ],
    },
    "cnc-spindle-cell": {
        "name": "5-Axis Aerospace Titanium CNC Cell",
        "domain": "Precision Industrial Robotics",
        "subtitle": "Bearing seizure & chatter risk with active piezo-damper feedback & acoustic mic trap",
        "description": (
            "High-speed titanium milling spindle exhibiting micro-chatter and bearing seizure risk (~80%). "
            "Insufficient minimum-quantity lubrication (MQL) pressure and aggressive feed rate raise bearing friction, "
            "while active piezo damping and enclosure decibel levels create classic correlation traps."
        ),
        "target_var": "failure_risk",
        "variables": [
            VariableSpec(
                "alloy_hardness_hrc", "Stock Hardness", "HRC", False, 30.0, 46.0, 36.0, 1.0,
                "Incoming titanium billet hardness variation", "exogenous_confounder"
            ),
            VariableSpec(
                "feed_rate_mms", "Axis Feed Rate", "mm/s", True, 25.0, 140.0, 75.0, 1.15,
                "Linear toolpath feed velocity command (controllable actuator)", "root_actuator"
            ),
            VariableSpec(
                "lube_pressure_bar", "MQL Oil-Mist Pressure", "bar", True, 2.0, 8.5, 6.2, 0.75,
                "Spindle bearing & cutting zone lubrication pressure (controllable actuator)", "root_actuator"
            ),
            VariableSpec(
                "spindle_krpm", "Spindle Speed", "kRPM", True, 8.0, 24.0, 15.0, 1.0,
                "High-frequency spindle rotational velocity (controllable actuator)", "root_actuator"
            ),
            VariableSpec(
                "bearing_torque_nm", "Bearing Friction Torque", "N·m", False, 1.5, 22.0, 6.5, 1.0,
                "Ceramic hybrid spindle bearing drag & thermal preload torque", "causal_mediator"
            ),
            VariableSpec(
                "chatter_rms_g", "Tool Tip Chatter", "g", False, 0.2, 9.5, 1.6, 1.0,
                "Regenerative vibration acceleration at spindle nose", "causal_mediator"
            ),
            VariableSpec(
                "piezo_damper_ma", "Active Piezo Damper", "mA", False, 20.0, 450.0, 85.0, 1.0,
                "Closed-loop active vibration suppression actuator current", "feedback_compensator"
            ),
            VariableSpec(
                "booth_acoustic_db", "Enclosure Sound Level", "dBA", False, 58.0, 108.0, 72.0, 1.0,
                "External operator booth microphone reading (pure acoustic symptom)", "epiphenomenon_symptom"
            ),
            VariableSpec(
                "failure_risk", "Tool/Spindle Fracture Risk", "prob", False, 0.0, 1.0, 0.05, 1.0,
                "Probability of carbide insert shatter or spindle bearing seizure", "failure_indicator"
            ),
        ],
        "ground_truth_edges": [
            {"source": "alloy_hardness_hrc", "target": "bearing_torque_nm", "lag": 0, "sign": 1},
            {"source": "feed_rate_mms", "target": "bearing_torque_nm", "lag": 0, "sign": 1},
            {"source": "lube_pressure_bar", "target": "bearing_torque_nm", "lag": 0, "sign": -1},
            {"source": "spindle_krpm", "target": "chatter_rms_g", "lag": 0, "sign": 1},
            {"source": "feed_rate_mms", "target": "chatter_rms_g", "lag": 0, "sign": 1},
            {"source": "bearing_torque_nm", "target": "chatter_rms_g", "lag": 1, "sign": 1},
            {"source": "piezo_damper_ma", "target": "chatter_rms_g", "lag": 1, "sign": -1},
            {"source": "chatter_rms_g", "target": "piezo_damper_ma", "lag": 0, "sign": 1},
            {"source": "chatter_rms_g", "target": "booth_acoustic_db", "lag": 0, "sign": 1},
            {"source": "bearing_torque_nm", "target": "booth_acoustic_db", "lag": 0, "sign": 1},
            {"source": "bearing_torque_nm", "target": "failure_risk", "lag": 0, "sign": 1},
            {"source": "chatter_rms_g", "target": "failure_risk", "lag": 0, "sign": 1},
        ],
    },
}


def _step_physics_equations(
    scenario_id: str,
    prev_row: dict[str, float],
    exog_and_actuators: dict[str, float],
    clamped_do: dict[str, float] | None,
    rng: np.random.Generator,
    noise_scale: float = 1.0,
) -> dict[str, float]:
    """Advance one discrete timestep of the ground-truth nonlinear SCM."""
    do_map = clamped_do or {}
    out: dict[str, float] = {}

    def val_or_do(var_name: str, computed: float, lo: float, hi: float) -> float:
        if var_name in do_map:
            return float(np.clip(do_map[var_name], lo, hi))
        return float(np.clip(computed, lo, hi))

    if scenario_id == "plasma-etch-chamber":
        amb = val_or_do("ambient_fab_load", exog_and_actuators["ambient_fab_load"], 20.0, 95.0)
        valve = val_or_do("coolant_valve_pct", exog_and_actuators["coolant_valve_pct"], 25.0, 100.0)
        rf = val_or_do("rf_bias_power_kw", exog_and_actuators["rf_bias_power_kw"], 2.0, 5.8)
        press = val_or_do("chamber_pressure_mtorr", exog_and_actuators["chamber_pressure_mtorr"], 18.0, 80.0)

        flow_raw = (
            0.30 * prev_row["coolant_flow_lpm"]
            + 0.70 * (0.245 * valve - 0.075 * amb + 3.4)
            + noise_scale * rng.normal(0.0, 0.32)
        )
        flow = val_or_do("coolant_flow_lpm", flow_raw, 3.0, 26.0)

        fan_cooling_lag = 0.0038 * (prev_row["emergency_fan_rpm"] - 1450.0)
        temp_equil = (
            48.5
            + 2.35 * (rf ** 1.55)
            - 1.52 * flow
            - fan_cooling_lag
        )
        temp_raw = (
            0.42 * prev_row["chuck_temp_c"]
            + 0.58 * temp_equil
            + noise_scale * rng.normal(0.0, 0.55)
        )
        temp = val_or_do("chuck_temp_c", temp_raw, 42.0, 112.0)

        fan_boost = exog_and_actuators.get("_fan_pulse", 0.0)
        fan_raw = (
            1250.0
            + 78.0 * max(0.0, temp - 60.0)
            + 22.0 * (temp - 55.0)
            + fan_boost
            + noise_scale * rng.normal(0.0, 48.0)
        )
        fan = val_or_do("emergency_fan_rpm", fan_raw, 1100.0, 4600.0)

        imp_raw = (
            21.0
            + 0.42 * press
            + 3.9 * rf
            + 0.24 * prev_row["chuck_temp_c"]
            + noise_scale * rng.normal(0.0, 0.75)
        )
        imp = val_or_do("plasma_impedance_ohm", imp_raw, 35.0, 96.0)

        ir_raw = (
            0.86 * temp
            + 0.16 * amb
            - 11.5
            + noise_scale * rng.normal(0.0, 2.75)
        )
        ir = val_or_do("casing_ir_index", ir_raw, 15.0, 105.0)

        hazard_logit = 0.28 * (temp - 64.5) + 0.13 * (imp - 61.5)
        risk_raw = float(_sigmoid(hazard_logit)) + noise_scale * rng.normal(0.0, 0.010)
        risk = val_or_do("failure_risk", risk_raw, 0.005, 0.995)

        out.update({
            "ambient_fab_load": amb,
            "coolant_valve_pct": valve,
            "rf_bias_power_kw": rf,
            "chamber_pressure_mtorr": press,
            "coolant_flow_lpm": flow,
            "chuck_temp_c": temp,
            "emergency_fan_rpm": fan,
            "plasma_impedance_ohm": imp,
            "casing_ir_index": ir,
            "failure_risk": risk,
        })
        return out

    if scenario_id == "cloud-payment-cluster":
        rps = val_or_do("traffic_surge_rps", exog_and_actuators["traffic_surge_rps"], 400.0, 2400.0)
        pool = val_or_do("db_pool_limit", exog_and_actuators["db_pool_limit"], 60.0, 320.0)
        backoff = val_or_do("retry_backoff_ms", exog_and_actuators["retry_backoff_ms"], 40.0, 800.0)
        ttl = val_or_do("cache_ttl_sec", exog_and_actuators["cache_ttl_sec"], 15.0, 300.0)

        pod_relief = 1.15 * (prev_row["hpa_active_pods"] - 18.0)
        lock_equil = (
            14.0
            + 0.048 * rps
            - 0.28 * pool
            - 0.095 * ttl
            + 0.052 * prev_row["retry_storm_qps"]
            - pod_relief
        )
        lock_raw = (
            0.32 * prev_row["db_lock_wait_ms"]
            + 0.68 * max(3.0, lock_equil)
            + noise_scale * rng.normal(0.0, 1.8)
        )
        lock = val_or_do("db_lock_wait_ms", lock_raw, 2.0, 220.0)

        retry_raw = (
            25.0
            + 6.8 * max(0.0, lock - 24.0)
            + 18500.0 / (backoff + 35.0)
            + 0.42 * max(0.0, lock - 40.0) * (350.0 / (backoff + 40.0))
            + noise_scale * rng.normal(0.0, 14.0)
        )
        retry = val_or_do("retry_storm_qps", retry_raw, 10.0, 1800.0)

        hpa_pulse = exog_and_actuators.get("_hpa_pulse", 0.0)
        pods_raw = (
            12.0
            + 0.44 * lock
            + hpa_pulse
            + noise_scale * rng.normal(0.0, 1.1)
        )
        pods = val_or_do("hpa_active_pods", pods_raw, 8.0, 64.0)

        alerts_raw = (
            0.46 * lock
            + 0.032 * retry
            - 3.5
            + noise_scale * rng.normal(0.0, 4.4)
        )
        alerts = val_or_do("pager_alert_rate", alerts_raw, 0.0, 95.0)

        logit = 0.13 * (lock - 30.5) + 0.0085 * (retry - 235.0)
        risk_raw = float(_sigmoid(logit)) + noise_scale * rng.normal(0.0, 0.010)
        risk = val_or_do("failure_risk", risk_raw, 0.005, 0.995)

        out.update({
            "traffic_surge_rps": rps,
            "db_pool_limit": pool,
            "retry_backoff_ms": backoff,
            "cache_ttl_sec": ttl,
            "db_lock_wait_ms": lock,
            "retry_storm_qps": retry,
            "hpa_active_pods": pods,
            "pager_alert_rate": alerts,
            "failure_risk": risk,
        })
        return out

    if scenario_id == "grid-bess-thermal":
        solar = val_or_do("ambient_solar_c", exog_and_actuators["ambient_solar_c"], 15.0, 48.0)
        mw = val_or_do("grid_dispatch_mw", exog_and_actuators["grid_dispatch_mw"], 10.0, 95.0)
        pump = val_or_do("glycol_pump_hz", exog_and_actuators["glycol_pump_hz"], 22.0, 60.0)
        bal = val_or_do("balancing_current_a", exog_and_actuators["balancing_current_a"], 0.5, 12.0)

        louver_cool = 0.095 * (prev_row["bms_louver_pct"] - 22.0)
        temp_equil = (
            26.5
            + 0.42 * solar
            + 0.0054 * (mw ** 1.75)
            - 0.48 * pump
            - louver_cool
            + 11.0
        )
        temp_raw = (
            0.44 * prev_row["cell_core_temp_c"]
            + 0.56 * temp_equil
            + noise_scale * rng.normal(0.0, 0.42)
        )
        temp = val_or_do("cell_core_temp_c", temp_raw, 22.0, 68.0)

        louver_pulse = exog_and_actuators.get("_louver_pulse", 0.0)
        louver_raw = (
            14.0
            + 2.45 * max(0.0, temp - 33.0)
            + louver_pulse
            + noise_scale * rng.normal(0.0, 2.0)
        )
        louver = val_or_do("bms_louver_pct", louver_raw, 10.0, 100.0)

        vspread_raw = (
            18.0
            + 0.72 * mw
            - 4.6 * bal
            + 0.85 * max(0.0, prev_row["cell_core_temp_c"] - 34.0)
            + noise_scale * rng.normal(0.0, 1.6)
        )
        vspread = val_or_do("voltage_spread_mv", vspread_raw, 8.0, 145.0)

        glow_raw = (
            1.35 * temp
            + 0.45 * solar
            - 24.0
            + noise_scale * rng.normal(0.0, 2.4)
        )
        glow = val_or_do("cabinet_ir_glow", glow_raw, 10.0, 98.0)

        logit = 0.28 * (temp - 47.0) + 0.062 * (vspread - 68.0)
        risk_raw = float(_sigmoid(logit)) + noise_scale * rng.normal(0.0, 0.012)
        risk = val_or_do("failure_risk", risk_raw, 0.005, 0.995)

        out.update({
            "ambient_solar_c": solar,
            "grid_dispatch_mw": mw,
            "glycol_pump_hz": pump,
            "balancing_current_a": bal,
            "cell_core_temp_c": temp,
            "voltage_spread_mv": vspread,
            "bms_louver_pct": louver,
            "cabinet_ir_glow": glow,
            "failure_risk": risk,
        })
        return out

    if scenario_id == "cnc-spindle-cell":
        hard = val_or_do("alloy_hardness_hrc", exog_and_actuators["alloy_hardness_hrc"], 30.0, 46.0)
        feed = val_or_do("feed_rate_mms", exog_and_actuators["feed_rate_mms"], 25.0, 140.0)
        lube = val_or_do("lube_pressure_bar", exog_and_actuators["lube_pressure_bar"], 2.0, 8.5)
        rpm = val_or_do("spindle_krpm", exog_and_actuators["spindle_krpm"], 8.0, 24.0)

        torque_equil = (
            4.2
            + 0.34 * (hard - 32.0)
            + 0.095 * feed
            - 1.68 * lube
            + 6.2
        )
        torque_raw = (
            0.35 * prev_row["bearing_torque_nm"]
            + 0.65 * torque_equil
            + noise_scale * rng.normal(0.0, 0.28)
        )
        torque = val_or_do("bearing_torque_nm", torque_raw, 1.5, 22.0)

        damper_relief = 0.0068 * (prev_row["piezo_damper_ma"] - 85.0)
        chatter_raw = (
            0.30 * prev_row["chatter_rms_g"]
            + 0.70 * (
                -1.6
                + 0.16 * rpm
                + 0.034 * feed
                + 0.32 * prev_row["bearing_torque_nm"]
                - damper_relief
            )
            + noise_scale * rng.normal(0.0, 0.16)
        )
        chatter = val_or_do("chatter_rms_g", chatter_raw, 0.2, 9.5)

        damper_pulse = exog_and_actuators.get("_damper_pulse", 0.0)
        damper_raw = (
            45.0
            + 56.0 * chatter
            + damper_pulse
            + noise_scale * rng.normal(0.0, 6.0)
        )
        damper = val_or_do("piezo_damper_ma", damper_raw, 20.0, 450.0)

        acoustic_raw = (
            58.0
            + 4.4 * chatter
            + 0.95 * torque
            + noise_scale * rng.normal(0.0, 3.2)
        )
        acoustic = val_or_do("booth_acoustic_db", acoustic_raw, 58.0, 108.0)

        logit = 0.34 * (torque - 14.3) + 0.62 * (chatter - 5.4)
        risk_raw = float(_sigmoid(logit)) + noise_scale * rng.normal(0.0, 0.012)
        risk = val_or_do("failure_risk", risk_raw, 0.005, 0.995)

        out.update({
            "alloy_hardness_hrc": hard,
            "feed_rate_mms": feed,
            "lube_pressure_bar": lube,
            "spindle_krpm": rpm,
            "bearing_torque_nm": torque,
            "chatter_rms_g": chatter,
            "piezo_damper_ma": damper,
            "booth_acoustic_db": acoustic,
            "failure_risk": risk,
        })
        return out

    raise ValueError(f"Unknown scenario_id: {scenario_id}")


def generate_twin_dataset(
    scenario_id: str,
    n_steps: int = 360,
    seed: int = 42,
    crisis_mode: bool = True,
) -> TwinScenarioDataset:
    """Generate multivariate time-series telemetry and discrete operational event logs."""
    if scenario_id not in SCENARIO_CATALOG:
        raise KeyError(f"Unknown scenario '{scenario_id}'. Available: {list(SCENARIO_CATALOG)}")

    meta = SCENARIO_CATALOG[scenario_id]
    rng = np.random.default_rng(seed)
    variables: list[VariableSpec] = meta["variables"]
    crisis_start = int(n_steps * 0.78)

    base_time = datetime(2026, 12, 2, 6, 0, 0, tzinfo=timezone.utc)
    timestamps = [(base_time + timedelta(seconds=10 * t)).isoformat() for t in range(n_steps)]

    events: list[DiscreteEvent] = []
    rows: list[dict[str, float]] = []
    prev_row = {v.name: v.nominal for v in variables}

    # Generate realistic piece-wise operational regimes & logged events
    exog_state: dict[str, float] = {v.name: v.nominal for v in variables}

    for t in range(n_steps):
        pulse_extras: dict[str, float] = {}

        if scenario_id == "plasma-etch-chamber":
            exog_state["ambient_fab_load"] = float(np.clip(
                0.88 * exog_state["ambient_fab_load"] + 0.12 * 52.0 + rng.normal(0.0, 2.8), 22.0, 92.0
            ))
            exog_state["coolant_valve_pct"] = float(np.clip(
                0.92 * exog_state["coolant_valve_pct"] + 0.08 * 74.0 + rng.normal(0.0, 1.4), 28.0, 98.0
            ))
            exog_state["rf_bias_power_kw"] = float(np.clip(
                0.90 * exog_state["rf_bias_power_kw"] + 0.10 * 3.8 + rng.normal(0.0, 0.12), 2.1, 5.6
            ))
            exog_state["chamber_pressure_mtorr"] = float(np.clip(
                0.90 * exog_state["chamber_pressure_mtorr"] + 0.10 * 42.0 + rng.normal(0.0, 1.2), 20.0, 76.0
            ))

            # Scheduled operational interventions (essential natural experiments!)
            if t == 45:
                exog_state["coolant_valve_pct"] = 88.0
                events.append(DiscreteEvent(t, timestamps[t], "ACTUATOR_STEP", "coolant_valve_pct", 14.0, "MES-Controller", "Chiller valve high-flow calibration step (+14%)"))
            elif t == 95:
                exog_state["rf_bias_power_kw"] = 4.85
                events.append(DiscreteEvent(t, timestamps[t], "RECIPE_CHANGE", "rf_bias_power_kw", 1.05, "Etch-Sequencer", "High-aspect-ratio trench etch RF power step"))
            elif t == 140:
                exog_state["chamber_pressure_mtorr"] = 62.0
                events.append(DiscreteEvent(t, timestamps[t], "SETPOINT_TRIM", "chamber_pressure_mtorr", 20.0, "Throttle-PLC", "Exhaust throttle pressure trim to 62 mTorr"))
            elif t == 185:
                pulse_extras["_fan_pulse"] = 950.0
                events.append(DiscreteEvent(t, timestamps[t], "SAFETY_TEST", "emergency_fan_rpm", 950.0, "Safety-PLC", "Scheduled auxiliary blower diagnostic boost"))
            elif 186 <= t <= 198:
                pulse_extras["_fan_pulse"] = 850.0
            elif t == 225:
                exog_state["coolant_valve_pct"] = 56.0
                events.append(DiscreteEvent(t, timestamps[t], "ACTUATOR_STEP", "coolant_valve_pct", -18.0, "Chiller-PLC", "Economy coolant valve throttle test (-18%)"))

            if crisis_mode and t >= crisis_start:
                progress = min(1.0, (t - crisis_start) / max(1.0, (n_steps - crisis_start) * 0.60))
                exog_state["coolant_valve_pct"] = float(np.clip(72.0 - 34.0 * progress + rng.normal(0.0, 1.1), 26.0, 98.0))
                if t >= crisis_start + 10:
                    p2 = min(1.0, (t - (crisis_start + 10)) / max(1.0, (n_steps - crisis_start) * 0.50))
                    exog_state["rf_bias_power_kw"] = float(np.clip(3.95 + 1.35 * p2 + rng.normal(0.0, 0.09), 2.1, 5.7))
                if t == crisis_start:
                    events.append(DiscreteEvent(t, timestamps[t], "DEGRADATION_ONSET", "coolant_valve_pct", -34.0, "Valve-Telemetry", "Proportional coolant valve actuator drift & high-RF recipe overlap"))
                if t == crisis_start + 25:
                    events.append(DiscreteEvent(t, timestamps[t], "AUTO_COMPENSATION", "emergency_fan_rpm", 1600.0, "Thermal-Guard", "Auto auxiliary blower ramped >3600 RPM in response to chuck heating"))

        elif scenario_id == "cloud-payment-cluster":
            exog_state["traffic_surge_rps"] = float(np.clip(
                0.86 * exog_state["traffic_surge_rps"] + 0.14 * 1050.0 + rng.normal(0.0, 55.0), 450.0, 2350.0
            ))
            exog_state["db_pool_limit"] = float(np.clip(
                0.92 * exog_state["db_pool_limit"] + 0.08 * 210.0 + rng.normal(0.0, 4.0), 65.0, 310.0
            ))
            exog_state["retry_backoff_ms"] = float(np.clip(
                0.92 * exog_state["retry_backoff_ms"] + 0.08 * 380.0 + rng.normal(0.0, 12.0), 45.0, 780.0
            ))
            exog_state["cache_ttl_sec"] = float(np.clip(
                0.92 * exog_state["cache_ttl_sec"] + 0.08 * 140.0 + rng.normal(0.0, 5.0), 20.0, 290.0
            ))

            if t == 50:
                exog_state["db_pool_limit"] = 275.0
                events.append(DiscreteEvent(t, timestamps[t], "CONFIG_UPDATE", "db_pool_limit", 65.0, "ArgoCD", "Increased PgBouncer shard pool ceiling to 275"))
            elif t == 105:
                exog_state["retry_backoff_ms"] = 110.0
                events.append(DiscreteEvent(t, timestamps[t], "CANARY_DEPLOY", "retry_backoff_ms", -270.0, "Envoy-Mesh", "Canary client retry backoff tightened to 110ms"))
            elif t == 155:
                exog_state["cache_ttl_sec"] = 240.0
                events.append(DiscreteEvent(t, timestamps[t], "CONFIG_UPDATE", "cache_ttl_sec", 100.0, "Redis-Ops", "Extended merchant token cache TTL to 240s"))
            elif 195 <= t <= 210:
                pulse_extras["_hpa_pulse"] = 14.0
                if t == 195:
                    events.append(DiscreteEvent(t, timestamps[t], "SCALE_TEST", "hpa_active_pods", 14.0, "K8s-HPA", "Pre-warmed +14 worker pods for load drill"))

            if crisis_mode and t >= crisis_start:
                progress = min(1.0, (t - crisis_start) / max(1.0, (n_steps - crisis_start) * 0.58))
                exog_state["retry_backoff_ms"] = float(np.clip(340.0 - 285.0 * progress + rng.normal(0.0, 8.0), 42.0, 780.0))
                if t >= crisis_start + 8:
                    p2 = min(1.0, (t - (crisis_start + 8)) / max(1.0, (n_steps - crisis_start) * 0.50))
                    exog_state["db_pool_limit"] = float(np.clip(205.0 - 115.0 * p2 + rng.normal(0.0, 4.0), 62.0, 310.0))
                if t == crisis_start:
                    events.append(DiscreteEvent(t, timestamps[t], "CONFIG_ROLLOUT", "retry_backoff_ms", -285.0, "CI-Pipeline", "SDK rollout reduced retry backoff to 55ms alongside DB pool cap"))

        elif scenario_id == "grid-bess-thermal":
            exog_state["ambient_solar_c"] = float(np.clip(
                0.90 * exog_state["ambient_solar_c"] + 0.10 * 28.0 + rng.normal(0.0, 1.1), 16.0, 46.0
            ))
            exog_state["grid_dispatch_mw"] = float(np.clip(
                0.88 * exog_state["grid_dispatch_mw"] + 0.12 * 48.0 + rng.normal(0.0, 2.5), 12.0, 92.0
            ))
            exog_state["glycol_pump_hz"] = float(np.clip(
                0.92 * exog_state["glycol_pump_hz"] + 0.08 * 48.0 + rng.normal(0.0, 1.0), 24.0, 59.0
            ))
            exog_state["balancing_current_a"] = float(np.clip(
                0.90 * exog_state["balancing_current_a"] + 0.10 * 4.5 + rng.normal(0.0, 0.35), 0.8, 11.5
            ))

            if t == 55:
                exog_state["glycol_pump_hz"] = 57.0
                events.append(DiscreteEvent(t, timestamps[t], "PUMP_BOOST", "glycol_pump_hz", 9.0, "TMS-PLC", "Liquid glycol chiller VFD stepped to 57 Hz"))
            elif t == 115:
                exog_state["grid_dispatch_mw"] = 78.0
                events.append(DiscreteEvent(t, timestamps[t], "ISO_DISPATCH", "grid_dispatch_mw", 30.0, "SCADA-ISO", "Evening peak frequency-response dispatch 78 MW"))
            elif t == 170:
                exog_state["balancing_current_a"] = 9.2
                events.append(DiscreteEvent(t, timestamps[t], "BMS_EQUALIZE", "balancing_current_a", 4.7, "Rack-BMS", "Active cell balancing current raised to 9.2 A"))
            elif 210 <= t <= 222:
                pulse_extras["_louver_pulse"] = 35.0
                if t == 210:
                    events.append(DiscreteEvent(t, timestamps[t], "DAMPER_PURGE", "bms_louver_pct", 35.0, "HVAC-BMS", "Scheduled container intake damper purge"))

            if crisis_mode and t >= crisis_start:
                progress = min(1.0, (t - crisis_start) / max(1.0, (n_steps - crisis_start) * 0.60))
                exog_state["glycol_pump_hz"] = float(np.clip(47.0 - 21.0 * progress + rng.normal(0.0, 0.9), 23.0, 59.0))
                if t >= crisis_start + 8:
                    p2 = min(1.0, (t - (crisis_start + 8)) / max(1.0, (n_steps - crisis_start) * 0.50))
                    exog_state["grid_dispatch_mw"] = float(np.clip(54.0 + 32.0 * p2 + rng.normal(0.0, 2.0), 12.0, 92.0))
                    exog_state["balancing_current_a"] = float(np.clip(4.4 - 2.8 * p2 + rng.normal(0.0, 0.25), 0.8, 11.5))
                if t == crisis_start:
                    events.append(DiscreteEvent(t, timestamps[t], "DERATE_FAULT", "glycol_pump_hz", -21.0, "Chiller-VFD", "Secondary glycol loop VFD current-limit derating during peak MW dispatch"))

        elif scenario_id == "cnc-spindle-cell":
            exog_state["alloy_hardness_hrc"] = float(np.clip(
                0.90 * exog_state["alloy_hardness_hrc"] + 0.10 * 36.0 + rng.normal(0.0, 0.6), 31.0, 45.0
            ))
            exog_state["feed_rate_mms"] = float(np.clip(
                0.90 * exog_state["feed_rate_mms"] + 0.10 * 75.0 + rng.normal(0.0, 3.0), 28.0, 136.0
            ))
            exog_state["lube_pressure_bar"] = float(np.clip(
                0.92 * exog_state["lube_pressure_bar"] + 0.08 * 6.2 + rng.normal(0.0, 0.2), 2.2, 8.3
            ))
            exog_state["spindle_krpm"] = float(np.clip(
                0.90 * exog_state["spindle_krpm"] + 0.10 * 15.0 + rng.normal(0.0, 0.45), 8.5, 23.5
            ))

            if t == 60:
                exog_state["lube_pressure_bar"] = 7.8
                events.append(DiscreteEvent(t, timestamps[t], "MQL_FLUSH", "lube_pressure_bar", 1.6, "CNC-PLC", "High-pressure MQL spindle mist purge (7.8 bar)"))
            elif t == 120:
                exog_state["feed_rate_mms"] = 112.0
                events.append(DiscreteEvent(t, timestamps[t], "GCODE_ROUGHING", "feed_rate_mms", 37.0, "Sinumerik-NC", "Roughing pass high-feed segment (112 mm/s)"))
            elif 175 <= t <= 188:
                pulse_extras["_damper_pulse"] = 130.0
                if t == 175:
                    events.append(DiscreteEvent(t, timestamps[t], "PIEZO_CAL", "piezo_damper_ma", 130.0, "Vibro-Ctrl", "Active piezo spindle damper gain calibration"))

            if crisis_mode and t >= crisis_start:
                progress = min(1.0, (t - crisis_start) / max(1.0, (n_steps - crisis_start) * 0.65))
                exog_state["lube_pressure_bar"] = 6.0 - 3.2 * progress + rng.normal(0.0, 0.1)
                exog_state["feed_rate_mms"] = 78.0 + 44.0 * progress + rng.normal(0.0, 1.5)
                exog_state["spindle_krpm"] = 15.5 + 4.8 * progress + rng.normal(0.0, 0.25)
                if t == crisis_start:
                    events.append(DiscreteEvent(t, timestamps[t], "NOZZLE_CLOG", "lube_pressure_bar", -3.2, "MQL-Sensor", "MQL mist line pressure drop during high-feed finishing"))

        step_inputs = {**exog_state, **pulse_extras}
        cur_row = _step_physics_equations(scenario_id, prev_row, step_inputs, None, rng)
        rows.append(cur_row)
        prev_row = cur_row

    df = pd.DataFrame(rows)
    return TwinScenarioDataset(
        scenario_id=scenario_id,
        name=meta["name"],
        domain=meta["domain"],
        subtitle=meta["subtitle"],
        description=meta["description"],
        target_var=meta["target_var"],
        is_synthetic=True,
        variables=variables,
        telemetry=df,
        events=events,
        timestamps=timestamps,
        crisis_start_tick=crisis_start,
        ground_truth_edges=meta["ground_truth_edges"],
    )


def oracle_simulate_do(
    scenario_id: str,
    history_df: pd.DataFrame,
    interventions: dict[str, float],
    horizon: int = 20,
    n_mc: int = 50,
    seed: int = 999,
    enforce_physical_actuation: bool = False,
) -> dict[str, Any]:
    """TRUE PHYSICS ORACLE — strictly for evaluation benchmarking (`benchmark.py`).

    Executes Pearl's `do(X_k := v_k)` directly inside the hidden structural
    physics equations to measure exact true post-intervention failure probability.
    When `enforce_physical_actuation=True` (remediation deployment test), non-actuated
    internal physical states (`causal_mediator`, `exogenous_confounder`) cannot be
    clamped by operator software, whereas actuators, overrideable safety controllers,
    and sensor gauges can be commanded.
    """
    rng = np.random.default_rng(seed)
    last_row = history_df.iloc[-1].to_dict()

    effective_do = dict(interventions)
    if enforce_physical_actuation:
        role_map = {v.name: v.true_role for v in SCENARIO_CATALOG[scenario_id]["variables"]}
        effective_do = {
            k: v
            for k, v in interventions.items()
            if role_map.get(k) in ("root_actuator", "feedback_compensator", "epiphenomenon_symptom")
        }

    # Hold non-intervened exogenous/actuators near their recent trailing regime
    tail = history_df.iloc[-6:]
    exog_hold = {col: float(tail[col].mean()) for col in history_df.columns}

    cols = list(history_df.columns)
    col_idx = {c: i for i, c in enumerate(cols)}
    d = len(cols)
    base_arr = np.zeros((n_mc, horizon, d), dtype=float)
    int_arr = np.zeros((n_mc, horizon, d), dtype=float)

    for m in range(n_mc):
        prev_b = dict(last_row)
        prev_i = dict(last_row)
        for h in range(horizon):
            nxt_b = _step_physics_equations(scenario_id, prev_b, exog_hold, None, rng, noise_scale=0.8)
            nxt_i = _step_physics_equations(scenario_id, prev_i, exog_hold, effective_do, rng, noise_scale=0.8)
            for c_name, idx in col_idx.items():
                base_arr[m, h, idx] = nxt_b[c_name]
                int_arr[m, h, idx] = nxt_i[c_name]
            prev_b = nxt_b
            prev_i = nxt_i

    target = SCENARIO_CATALOG[scenario_id]["target_var"]
    t_idx = col_idx[target]
    base_end_risk = float(np.mean(base_arr[:, -5:, t_idx]))
    int_end_risk = float(np.mean(int_arr[:, -5:, t_idx]))

    mean_base = np.mean(base_arr, axis=0)
    mean_int = np.mean(int_arr, axis=0)

    return {
        "oracle_baseline_risk": base_end_risk,
        "oracle_intervened_risk": int_end_risk,
        "oracle_risk_delta": int_end_risk - base_end_risk,
        "oracle_baseline_mean": {c: mean_base[:, i].tolist() for c, i in col_idx.items()},
        "oracle_intervened_mean": {c: mean_int[:, i].tolist() for c, i in col_idx.items()},
    }


def step_live_telemetry(
    dataset: TwinScenarioDataset,
    n_ticks: int = 3,
    active_interventions: dict[str, float] | None = None,
    seed: int | None = None,
) -> TwinScenarioDataset:
    """Append live ticks to an existing built-in scenario for real-time streaming."""
    if dataset.scenario_id not in SCENARIO_CATALOG:
        return dataset

    rng = np.random.default_rng(seed)
    df = dataset.telemetry.copy()
    timestamps = list(dataset.timestamps)
    events = list(dataset.events)

    last_dt = datetime.fromisoformat(timestamps[-1])
    tail = df.iloc[-5:]
    exog_hold = {col: float(tail[col].mean()) for col in df.columns}
    prev_row = df.iloc[-1].to_dict()

    new_rows = []
    for step_idx in range(n_ticks):
        tick_idx = len(df) + step_idx
        ts = (last_dt + timedelta(seconds=10 * (step_idx + 1))).isoformat()
        timestamps.append(ts)
        # Mild stochastic drift on exogenous inputs
        jittered = {
            k: v + float(rng.normal(0.0, max(0.02, abs(v) * 0.008)))
            for k, v in exog_hold.items()
        }
        nxt = _step_physics_equations(
            dataset.scenario_id, prev_row, jittered, active_interventions, rng, noise_scale=0.9
        )
        new_rows.append(nxt)
        prev_row = nxt

    if active_interventions:
        for k, v in active_interventions.items():
            events.append(
                DiscreteEvent(
                    tick=len(df),
                    timestamp=timestamps[-n_ticks],
                    event_type="OPERATOR_DO_INTERVENTION",
                    target_var=k,
                    magnitude=float(v - df[k].iloc[-1]),
                    source="CausalTwin-Operator",
                    description=f"Applied counterfactual intervention do({k} := {v:.2f})",
                )
            )

    updated_df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    if len(updated_df) > 480:
        trim = len(updated_df) - 480
        updated_df = updated_df.iloc[trim:].reset_index(drop=True)
        timestamps = timestamps[trim:]

    return TwinScenarioDataset(
        scenario_id=dataset.scenario_id,
        name=dataset.name,
        domain=dataset.domain,
        subtitle=dataset.subtitle,
        description=dataset.description,
        target_var=dataset.target_var,
        is_synthetic=dataset.is_synthetic,
        variables=dataset.variables,
        telemetry=updated_df,
        events=events,
        timestamps=timestamps,
        crisis_start_tick=dataset.crisis_start_tick,
        ground_truth_edges=dataset.ground_truth_edges,
    )


def build_custom_scenario_from_csv(
    csv_text: str,
    name: str = "Custom Uploaded System Twin",
    domain: str = "User Telemetry Dataset",
    target_var: str | None = None,
    controllable_vars: list[str] | None = None,
    events_raw: list[dict[str, Any]] | None = None,
) -> TwinScenarioDataset:
    """Validate and construct a CausalTwin dataset from user-uploaded CSV telemetry."""
    df = pd.read_csv(io.StringIO(csv_text))
    if df.shape[0] < 30:
        raise ValueError("Custom dataset requires at least 30 time-series rows for reliable causal discovery.")

    # Extract optional timestamp column
    timestamps: list[str]
    time_cols = [c for c in df.columns if c.lower() in ("timestamp", "time", "date", "datetime")]
    if time_cols:
        timestamps = [str(x) for x in df[time_cols[0]].tolist()]
        df = df.drop(columns=time_cols)
    else:
        base_time = datetime(2026, 12, 2, 8, 0, 0, tzinfo=timezone.utc)
        timestamps = [(base_time + timedelta(seconds=10 * i)).isoformat() for i in range(len(df))]

    numeric_df = df.select_dtypes(include=[np.number]).dropna(axis=1, how="all").ffill().bfill()
    if numeric_df.shape[1] < 3:
        raise ValueError("Custom dataset must contain at least 3 numeric telemetry columns.")
    if numeric_df.shape[1] > 20:
        numeric_df = numeric_df.iloc[:, :20]

    cols = list(numeric_df.columns)
    chosen_target = target_var if (target_var and target_var in cols) else cols[-1]
    ctrl_set = set(controllable_vars) if controllable_vars else set(cols[: max(1, (len(cols) - 1) // 2)])
    ctrl_set.discard(chosen_target)

    # Normalize target to [0, 1] probability scale if outside [0, 1]
    tgt_series = numeric_df[chosen_target].to_numpy(dtype=float)
    if tgt_series.min() < -0.05 or tgt_series.max() > 1.05:
        z = (tgt_series - np.median(tgt_series)) / (np.std(tgt_series) + 1e-6)
        numeric_df[chosen_target] = np.clip(_sigmoid(1.25 * (z - 0.5)), 0.01, 0.99)

    var_specs: list[VariableSpec] = []
    for col in cols:
        vals = numeric_df[col].to_numpy(dtype=float)
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        span = max(1e-3, vmax - vmin)
        is_ctrl = col in ctrl_set
        var_specs.append(
            VariableSpec(
                name=col,
                label=col.replace("_", " ").title(),
                unit="prob" if col == chosen_target else "val",
                controllable=is_ctrl,
                min_val=0.0 if col == chosen_target else round(vmin - 0.15 * span, 3),
                max_val=1.0 if col == chosen_target else round(vmax + 0.15 * span, 3),
                nominal=float(np.median(vals[: max(10, len(vals) // 2)])),
                cost_weight=1.0,
                description="Controllable input parameter" if is_ctrl else "Observed system telemetry variable",
                true_role="unknown",
            )
        )

    parsed_events: list[DiscreteEvent] = []
    if events_raw:
        for ev in events_raw:
            tick = int(np.clip(int(ev.get("tick", 0)), 0, len(numeric_df) - 1))
            parsed_events.append(
                DiscreteEvent(
                    tick=tick,
                    timestamp=timestamps[tick],
                    event_type=str(ev.get("event_type", "CUSTOM_EVENT")),
                    target_var=str(ev.get("target_var", cols[0])),
                    magnitude=float(ev.get("magnitude", 0.0)),
                    source=str(ev.get("source", "User-Log")),
                    description=str(ev.get("description", "Logged operational event")),
                )
            )

    return TwinScenarioDataset(
        scenario_id="custom-uploaded-twin",
        name=name,
        domain=domain,
        subtitle=f"User-supplied dataset ({len(numeric_df)} ticks, {len(cols)} variables)",
        description="Real/custom telemetry dataset analyzed dynamically via II-DYNOTEARS + ANM-SCM + MinDo.",
        target_var=chosen_target,
        is_synthetic=False,
        variables=var_specs,
        telemetry=numeric_df.reset_index(drop=True),
        events=parsed_events,
        timestamps=timestamps,
        crisis_start_tick=int(len(numeric_df) * 0.75),
        ground_truth_edges=[],
    )
