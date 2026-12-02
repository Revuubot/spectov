import type { GroundTruthEdgeSpec } from '../types/causaltwin';

/**
 * Exact read-only mirror of SCENARIO_CATALOG[*]["ground_truth_edges"] from
 * backend/scenarios/twins.py for the "Peel back to truth" verification overlay
 * on built-in synthetic simulators ONLY. Returns null for custom/live data.
 */
const BUILTIN_GROUND_TRUTH: Record<string, GroundTruthEdgeSpec[]> = {
  'plasma-etch-chamber': [
    { source: 'coolant_valve_pct', target: 'coolant_flow_lpm', lag: 0, sign: 1 },
    { source: 'ambient_fab_load', target: 'coolant_flow_lpm', lag: 0, sign: -1 },
    { source: 'coolant_flow_lpm', target: 'chuck_temp_c', lag: 0, sign: -1 },
    { source: 'rf_bias_power_kw', target: 'chuck_temp_c', lag: 0, sign: 1 },
    { source: 'emergency_fan_rpm', target: 'chuck_temp_c', lag: 1, sign: -1 },
    { source: 'chuck_temp_c', target: 'emergency_fan_rpm', lag: 0, sign: 1 },
    { source: 'chamber_pressure_mtorr', target: 'plasma_impedance_ohm', lag: 0, sign: 1 },
    { source: 'rf_bias_power_kw', target: 'plasma_impedance_ohm', lag: 0, sign: 1 },
    { source: 'chuck_temp_c', target: 'plasma_impedance_ohm', lag: 1, sign: 1 },
    { source: 'chuck_temp_c', target: 'casing_ir_index', lag: 0, sign: 1 },
    { source: 'ambient_fab_load', target: 'casing_ir_index', lag: 0, sign: 1 },
    { source: 'chuck_temp_c', target: 'failure_risk', lag: 0, sign: 1 },
    { source: 'plasma_impedance_ohm', target: 'failure_risk', lag: 0, sign: 1 },
  ],
  'cloud-payment-cluster': [
    { source: 'traffic_surge_rps', target: 'db_lock_wait_ms', lag: 0, sign: 1 },
    { source: 'db_pool_limit', target: 'db_lock_wait_ms', lag: 0, sign: -1 },
    { source: 'cache_ttl_sec', target: 'db_lock_wait_ms', lag: 0, sign: -1 },
    { source: 'retry_storm_qps', target: 'db_lock_wait_ms', lag: 1, sign: 1 },
    { source: 'hpa_active_pods', target: 'db_lock_wait_ms', lag: 1, sign: -1 },
    { source: 'db_lock_wait_ms', target: 'retry_storm_qps', lag: 0, sign: 1 },
    { source: 'retry_backoff_ms', target: 'retry_storm_qps', lag: 0, sign: -1 },
    { source: 'db_lock_wait_ms', target: 'hpa_active_pods', lag: 0, sign: 1 },
    { source: 'db_lock_wait_ms', target: 'pager_alert_rate', lag: 0, sign: 1 },
    { source: 'retry_storm_qps', target: 'pager_alert_rate', lag: 0, sign: 1 },
    { source: 'db_lock_wait_ms', target: 'failure_risk', lag: 0, sign: 1 },
    { source: 'retry_storm_qps', target: 'failure_risk', lag: 0, sign: 1 },
  ],
  'grid-bess-thermal': [
    { source: 'ambient_solar_c', target: 'cell_core_temp_c', lag: 0, sign: 1 },
    { source: 'grid_dispatch_mw', target: 'cell_core_temp_c', lag: 0, sign: 1 },
    { source: 'glycol_pump_hz', target: 'cell_core_temp_c', lag: 0, sign: -1 },
    { source: 'bms_louver_pct', target: 'cell_core_temp_c', lag: 1, sign: -1 },
    { source: 'cell_core_temp_c', target: 'bms_louver_pct', lag: 0, sign: 1 },
    { source: 'grid_dispatch_mw', target: 'voltage_spread_mv', lag: 0, sign: 1 },
    { source: 'balancing_current_a', target: 'voltage_spread_mv', lag: 0, sign: -1 },
    { source: 'cell_core_temp_c', target: 'voltage_spread_mv', lag: 1, sign: 1 },
    { source: 'cell_core_temp_c', target: 'cabinet_ir_glow', lag: 0, sign: 1 },
    { source: 'ambient_solar_c', target: 'cabinet_ir_glow', lag: 0, sign: 1 },
    { source: 'cell_core_temp_c', target: 'failure_risk', lag: 0, sign: 1 },
    { source: 'voltage_spread_mv', target: 'failure_risk', lag: 0, sign: 1 },
  ],
  'cnc-spindle-cell': [
    { source: 'alloy_hardness_hrc', target: 'bearing_torque_nm', lag: 0, sign: 1 },
    { source: 'feed_rate_mms', target: 'bearing_torque_nm', lag: 0, sign: 1 },
    { source: 'lube_pressure_bar', target: 'bearing_torque_nm', lag: 0, sign: -1 },
    { source: 'spindle_krpm', target: 'chatter_rms_g', lag: 0, sign: 1 },
    { source: 'feed_rate_mms', target: 'chatter_rms_g', lag: 0, sign: 1 },
    { source: 'bearing_torque_nm', target: 'chatter_rms_g', lag: 1, sign: 1 },
    { source: 'piezo_damper_ma', target: 'chatter_rms_g', lag: 1, sign: -1 },
    { source: 'chatter_rms_g', target: 'piezo_damper_ma', lag: 0, sign: 1 },
    { source: 'chatter_rms_g', target: 'booth_acoustic_db', lag: 0, sign: 1 },
    { source: 'bearing_torque_nm', target: 'booth_acoustic_db', lag: 0, sign: 1 },
    { source: 'bearing_torque_nm', target: 'failure_risk', lag: 0, sign: 1 },
    { source: 'chatter_rms_g', target: 'failure_risk', lag: 0, sign: 1 },
  ],
};

export function getGroundTruthEdges(
  scenarioId: string,
  isSynthetic: boolean
): GroundTruthEdgeSpec[] | null {
  if (!isSynthetic) return null;
  return BUILTIN_GROUND_TRUTH[scenarioId] || null;
}
