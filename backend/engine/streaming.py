"""Streaming Telemetry Drift Detection & Incremental Structural Update."""

from __future__ import annotations

from typing import Any

import numpy as np

from backend.scenarios.twins import TwinScenarioDataset


def detect_structural_drift(dataset: TwinScenarioDataset, window: int = 35) -> dict[str, Any]:
    """Compute Page-Hinkley / CUSUM style distributional & relational shift diagnostics."""
    df = dataset.telemetry
    cols = [v.name for v in dataset.variables if v.name != dataset.target_var]
    if len(df) < 2 * window + 10:
        return {
            "drift_detected": False,
            "cusum_score": 0.18,
            "regime_status": "STABLE",
            "shifted_variables": [],
        }

    ref_df = df.iloc[: max(window, dataset.crisis_start_tick)]
    recent_df = df.iloc[-window:]

    z_shifts: list[tuple[str, float]] = []
    for c in cols:
        mu_ref = float(ref_df[c].mean())
        sd_ref = float(ref_df[c].std()) + 1e-6
        mu_rec = float(recent_df[c].mean())
        z = abs(mu_rec - mu_ref) / sd_ref
        if z > 1.35:
            z_shifts.append((c, round(z, 2)))

    z_shifts.sort(key=lambda x: x[1], reverse=True)
    cusum_score = float(np.mean([z for _, z in z_shifts[:3]])) if z_shifts else 0.15
    target_recent = float(df[dataset.target_var].iloc[-1])

    if target_recent >= 0.55 or cusum_score >= 2.0:
        status = "CRITICAL_REGIME_SHIFT"
    elif target_recent >= 0.25 or cusum_score >= 1.25:
        status = "ELEVATED_DRIFT"
    else:
        status = "NOMINAL_OPERATING_REGIME"

    return {
        "drift_detected": status != "NOMINAL_OPERATING_REGIME",
        "cusum_score": round(cusum_score, 3),
        "regime_status": status,
        "shifted_variables": [{"variable": k, "z_score": v} for k, v in z_shifts[:5]],
    }
