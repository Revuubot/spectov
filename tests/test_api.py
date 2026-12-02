"""End-to-End FastAPI Integration & Persistence Tests for CausalTwin."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import ROOT_DIR
from backend.main import app


def test_api_end_to_end_flows():
    with TestClient(app) as client:
        # 1. Health check
        r_health = client.get("/api/v1/health")
        assert r_health.status_code == 200
        h_data = r_health.json()
        assert h_data["status"] == "healthy"

        # 2. List scenarios
        r_scen = client.get("/api/v1/scenarios")
        assert r_scen.status_code == 200
        scenarios = r_scen.json()
        assert len(scenarios) >= 4

        # 3. Analyze scenario
        r_an = client.post("/api/v1/analyze/plasma-etch-chamber", json={"force_reset": False})
        assert r_an.status_code == 200
        an_data = r_an.json()
        assert an_data["scenario_id"] == "plasma-etch-chamber"
        assert len(an_data["causal_graph"]["edges"]) >= 6
        assert an_data["optimization"]["recommended_intervention"] is not None

        # 4. Simulate custom do() intervention
        r_do = client.post(
            "/api/v1/simulate-do",
            json={
                "scenario_id": "plasma-etch-chamber",
                "interventions": {"coolant_valve_pct": 85.0, "rf_bias_power_kw": 3.4},
                "horizon": 18,
            },
        )
        assert r_do.status_code == 200
        do_data = r_do.json()
        assert do_data["counterfactual_risk"] < do_data["baseline_forecast_risk"]

        # 5. Live stream tick advancement
        r_stream = client.post(
            "/api/v1/stream-step/plasma-etch-chamber",
            json={"n_ticks": 3, "apply_interventions": {"coolant_valve_pct": 82.0}},
        )
        assert r_stream.status_code == 200
        assert r_stream.json()["total_ticks"] >= 363

        # 6. Custom CSV upload & discovery
        csv_path = Path(ROOT_DIR) / "data" / "sample_custom_twin.csv"
        csv_text = csv_path.read_text(encoding="utf-8")
        r_csv = client.post(
            "/api/v1/ingest-custom",
            json={
                "csv_text": csv_text,
                "name": "Steam Turbine Custom Twin",
                "domain": "Power Generation",
                "target_var": "failure_hazard",
                "controllable_vars": ["steam_valve_pct", "lube_oil_bar"],
            },
        )
        assert r_csv.status_code == 200
        csv_res = r_csv.json()
        assert csv_res["scenario_id"] == "custom-uploaded-twin"
        assert csv_res["is_synthetic"] is False

        # 7. Validation rejection on tiny invalid CSV
        r_bad = client.post(
            "/api/v1/ingest-custom",
            json={"csv_text": "a,b,c\n1,2,3\n4,5,6\n=========================================="},
        )
        assert r_bad.status_code == 422

        # 8. SQLite Audit persistence verification
        r_hist = client.get("/api/v1/audit-history")
        assert r_hist.status_code == 200
        hist = r_hist.json()
        assert len(hist["analyses"]) >= 1
        assert len(hist["experiments"]) >= 1
