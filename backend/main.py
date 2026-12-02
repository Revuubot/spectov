"""FastAPI Application Entrypoint for CausalTwin (`SNH-AI-01`)."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from backend.config import settings
from backend.database import (
    init_db,
    list_audit_history,
    save_analysis_snapshot,
    save_counterfactual_experiment,
)
from backend.engine.pipeline import session_manager
from backend.evaluation.benchmark import (
    BENCHMARK_JSON_PATH,
    BENCHMARK_MD_PATH,
    load_or_run_benchmark,
    run_full_benchmark,
)
from backend.scenarios.twins import SCENARIO_CATALOG
from backend.schemas import (
    AnalyzeRequest,
    CustomCsvIngestRequest,
    HealthResponse,
    ScenarioSummaryItem,
    SimulateDoRequest,
    StreamStepRequest,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("causaltwin.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    # Warm-cache primary hero twin on startup for instant initial dashboard load
    try:
        ds = session_manager.ensure_scenario("plasma-etch-chamber")
        payload = session_manager.analyze_dataset(ds)
        save_analysis_snapshot(payload)
        logger.info(
            "Warm-started CausalTwin hero scenario 'plasma-etch-chamber' in %.1f ms",
            payload["compute_latency_ms"],
        )
    except Exception as exc:
        logger.exception("Startup warm-cache encountered an error: %s", exc)
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "CausalTwin: Counterfactual Structural Digital Twin & Minimum-Intervention Engine. "
        "Discovers dynamic causal graphs (II-DYNOTEARS), simulates Pearlian do() interventions "
        "(ANM-SCM), and optimizes minimal safe actuator changes (MinDo)."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get(f"{settings.api_prefix}/health", response_model=HealthResponse)
async def get_health() -> HealthResponse:
    return HealthResponse(
        status="healthy",
        service=settings.app_name,
        version=settings.app_version,
        active_twins=list(session_manager.scms.keys()),
        llm_enrichment_configured=bool(settings.groq_api_key),
        benchmark_cached=BENCHMARK_JSON_PATH.exists(),
        meta={
            "engine": "II-DYNOTEARS + Abductive ANM-SCM + MinDo",
            "offline_capable": True,
        },
    )


@app.get(f"{settings.api_prefix}/scenarios", response_model=list[ScenarioSummaryItem])
async def list_scenarios() -> list[ScenarioSummaryItem]:
    items: list[ScenarioSummaryItem] = []
    for sid, meta in SCENARIO_CATALOG.items():
        vars_list = meta["variables"]
        items.append(
            ScenarioSummaryItem(
                scenario_id=sid,
                name=meta["name"],
                domain=meta["domain"],
                subtitle=meta["subtitle"],
                description=meta["description"],
                variable_count=len(vars_list),
                controllable_count=sum(1 for v in vars_list if v.controllable),
                target_var=meta["target_var"],
                is_synthetic=True,
            )
        )
    if "custom-uploaded-twin" in session_manager.datasets:
        cds = session_manager.datasets["custom-uploaded-twin"]
        items.append(
            ScenarioSummaryItem(
                scenario_id=cds.scenario_id,
                name=cds.name,
                domain=cds.domain,
                subtitle=cds.subtitle,
                description=cds.description,
                variable_count=len(cds.variables),
                controllable_count=sum(1 for v in cds.variables if v.controllable),
                target_var=cds.target_var,
                is_synthetic=False,
            )
        )
    return items


@app.post(f"{settings.api_prefix}/analyze/{{scenario_id}}")
async def analyze_scenario(
    scenario_id: str,
    req: AnalyzeRequest | None = None,
) -> dict[str, Any]:
    body = req or AnalyzeRequest()
    try:
        if scenario_id == "custom-uploaded-twin" and scenario_id in session_manager.datasets and not body.force_reset:
            ds = session_manager.datasets[scenario_id]
        else:
            ds = session_manager.ensure_scenario(scenario_id, force_reset=body.force_reset)

        # Return cached result when default settings requested and not resetting
        if (
            not body.force_reset
            and scenario_id in session_manager.latest_payloads
            and abs(body.target_risk - settings.safe_risk_threshold) < 0.025
            and body.horizon == settings.default_horizon
        ):
            return session_manager.latest_payloads[scenario_id]

        payload = session_manager.analyze_dataset(
            ds, target_risk=body.target_risk, horizon=body.horizon
        )
        save_analysis_snapshot(payload)
        return payload
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Analysis failed for %s", scenario_id)
        raise HTTPException(status_code=500, detail=f"Causal analysis failed: {exc}") from exc


@app.post(f"{settings.api_prefix}/simulate-do")
async def simulate_do_endpoint(req: SimulateDoRequest) -> dict[str, Any]:
    try:
        result = session_manager.simulate_custom_do(
            scenario_id=req.scenario_id,
            interventions=req.interventions,
            horizon=req.horizon,
        )
        if req.interventions:
            save_counterfactual_experiment(req.scenario_id, result)
        return result
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Counterfactual do() simulation failed")
        raise HTTPException(status_code=500, detail=f"Simulation error: {exc}") from exc


@app.post(f"{settings.api_prefix}/stream-step/{{scenario_id}}")
async def stream_step_endpoint(
    scenario_id: str,
    req: StreamStepRequest | None = None,
) -> dict[str, Any]:
    body = req or StreamStepRequest()
    try:
        payload = session_manager.stream_advance(
            scenario_id=scenario_id,
            n_ticks=body.n_ticks,
            apply_interventions=body.apply_interventions,
        )
        save_analysis_snapshot(payload)
        return payload
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Live stream step failed")
        raise HTTPException(status_code=500, detail=f"Stream step failed: {exc}") from exc


@app.post(f"{settings.api_prefix}/ingest-custom")
async def ingest_custom_csv(req: CustomCsvIngestRequest) -> dict[str, Any]:
    try:
        payload = session_manager.ingest_and_analyze_csv(
            csv_text=req.csv_text,
            name=req.name,
            domain=req.domain,
            target_var=req.target_var,
            controllable_vars=req.controllable_vars,
        )
        save_analysis_snapshot(payload)
        return payload
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Custom CSV ingestion failed")
        raise HTTPException(status_code=500, detail=f"Custom ingestion error: {exc}") from exc


@app.get(f"{settings.api_prefix}/benchmarks")
async def get_benchmarks(refresh: bool = Query(default=False)) -> dict[str, Any]:
    if refresh:
        return run_full_benchmark()
    return load_or_run_benchmark()


@app.get(f"{settings.api_prefix}/benchmarks/report.md", response_class=PlainTextResponse)
async def download_benchmark_markdown() -> str:
    if not BENCHMARK_MD_PATH.exists():
        run_full_benchmark()
    return BENCHMARK_MD_PATH.read_text(encoding="utf-8")


@app.get(f"{settings.api_prefix}/audit-history")
async def get_audit_history(limit: int = Query(default=25, ge=1, le=100)) -> dict[str, Any]:
    return list_audit_history(limit=limit)
