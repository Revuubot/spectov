"""Pydantic v2 Request and Response Schemas for the CausalTwin REST API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    force_reset: bool = Field(default=False, description="Reset twin to initial crisis window before analysis")
    target_risk: float = Field(default=0.045, ge=0.02, le=0.50)
    horizon: int = Field(default=20, ge=5, le=50)


class SimulateDoRequest(BaseModel):
    scenario_id: str = Field(..., min_length=1)
    interventions: dict[str, float] = Field(
        default_factory=dict,
        description="Map of variable_name -> clamped do() value",
    )
    horizon: int = Field(default=20, ge=5, le=50)


class StreamStepRequest(BaseModel):
    n_ticks: int = Field(default=4, ge=1, le=20)
    apply_interventions: dict[str, float] | None = Field(
        default=None,
        description="Optional operator intervention applied during live ticks",
    )


class CustomCsvIngestRequest(BaseModel):
    csv_text: str = Field(..., min_length=50)
    name: str = Field(default="Custom Uploaded System Twin", max_length=120)
    domain: str = Field(default="Custom Telemetry Dataset", max_length=120)
    target_var: str | None = Field(default=None)
    controllable_vars: list[str] | None = Field(default=None)


class ScenarioSummaryItem(BaseModel):
    scenario_id: str
    name: str
    domain: str
    subtitle: str
    description: str
    variable_count: int
    controllable_count: int
    target_var: str
    is_synthetic: bool


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    active_twins: list[str]
    llm_enrichment_configured: bool
    benchmark_cached: bool
    meta: dict[str, Any] = Field(default_factory=dict)
