"""SQLite / SQLAlchemy Persistence Layer for CausalTwin Audit Snapshots & Simulations."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.config import ROOT_DIR, settings

db_dir = ROOT_DIR / "data"
db_dir.mkdir(parents=True, exist_ok=True)

engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False} if settings.database_url.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


class AuditAnalysisRecord(Base):
    __tablename__ = "audit_analysis_records"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    scenario_id = Column(String(120), index=True, nullable=False)
    scenario_name = Column(String(200), nullable=False)
    domain = Column(String(160), nullable=False)
    current_failure_risk = Column(Float, nullable=False)
    baseline_forecast_risk = Column(Float, nullable=False)
    recommended_post_risk = Column(Float, nullable=True)
    headline = Column(Text, nullable=False)
    recommended_json = Column(Text, nullable=True)
    graph_summary_json = Column(Text, nullable=False)
    compute_latency_ms = Column(Float, nullable=False)


class CounterfactualExperimentRecord(Base):
    __tablename__ = "counterfactual_experiments"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    scenario_id = Column(String(120), index=True, nullable=False)
    interventions_json = Column(Text, nullable=False)
    horizon = Column(Integer, nullable=False)
    baseline_risk = Column(Float, nullable=False)
    counterfactual_risk = Column(Float, nullable=False)
    relative_reduction_pct = Column(Float, nullable=False)
    severed_edges_count = Column(Integer, nullable=False)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def save_analysis_snapshot(payload: dict[str, Any]) -> int:
    init_db()
    opt = payload.get("optimization", {})
    rec = opt.get("recommended_intervention")
    cg = payload.get("causal_graph", {})

    with Session(engine) as session:
        record = AuditAnalysisRecord(
            scenario_id=payload["scenario_id"],
            scenario_name=payload["name"],
            domain=payload["domain"],
            current_failure_risk=float(payload["current_failure_risk"]),
            baseline_forecast_risk=float(opt.get("baseline_forecast_risk", 0.0)),
            recommended_post_risk=float(rec["post_intervention_risk"]) if rec else None,
            headline=payload.get("explanation", {}).get("headline", ""),
            recommended_json=json.dumps(rec) if rec else None,
            graph_summary_json=json.dumps({
                "edge_count": len(cg.get("edges", [])),
                "stability": cg.get("structural_stability"),
                "acyclicity_residual": cg.get("acyclicity_residual"),
            }),
            compute_latency_ms=float(payload.get("compute_latency_ms", 0.0)),
        )
        session.add(record)
        session.commit()
        session.refresh(record)
        return int(record.id)


def save_counterfactual_experiment(scenario_id: str, sim_result: dict[str, Any]) -> int:
    init_db()
    with Session(engine) as session:
        exp = CounterfactualExperimentRecord(
            scenario_id=scenario_id,
            interventions_json=json.dumps(sim_result.get("interventions", {})),
            horizon=int(sim_result.get("horizon", 20)),
            baseline_risk=float(sim_result.get("baseline_forecast_risk", 0.0)),
            counterfactual_risk=float(sim_result.get("counterfactual_risk", 0.0)),
            relative_reduction_pct=float(sim_result.get("relative_risk_reduction_pct", 0.0)),
            severed_edges_count=len(sim_result.get("severed_edges", [])),
        )
        session.add(exp)
        session.commit()
        session.refresh(exp)
        return int(exp.id)


def list_audit_history(limit: int = 25) -> dict[str, Any]:
    init_db()
    with Session(engine) as session:
        analyses = (
            session.query(AuditAnalysisRecord)
            .order_by(AuditAnalysisRecord.id.desc())
            .limit(limit)
            .all()
        )
        experiments = (
            session.query(CounterfactualExperimentRecord)
            .order_by(CounterfactualExperimentRecord.id.desc())
            .limit(limit)
            .all()
        )
        return {
            "analyses": [
                {
                    "id": a.id,
                    "created_at": a.created_at.isoformat(),
                    "scenario_id": a.scenario_id,
                    "scenario_name": a.scenario_name,
                    "domain": a.domain,
                    "current_failure_risk": a.current_failure_risk,
                    "baseline_forecast_risk": a.baseline_forecast_risk,
                    "recommended_post_risk": a.recommended_post_risk,
                    "headline": a.headline,
                    "compute_latency_ms": a.compute_latency_ms,
                }
                for a in analyses
            ],
            "experiments": [
                {
                    "id": e.id,
                    "created_at": e.created_at.isoformat(),
                    "scenario_id": e.scenario_id,
                    "interventions": json.loads(e.interventions_json),
                    "horizon": e.horizon,
                    "baseline_risk": e.baseline_risk,
                    "counterfactual_risk": e.counterfactual_risk,
                    "relative_reduction_pct": e.relative_reduction_pct,
                    "severed_edges_count": e.severed_edges_count,
                }
                for e in experiments
            ],
        }
