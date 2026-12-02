"""Configuration and environment management for CausalTwin."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    app_name: str = "CausalTwin AI Engine"
    app_version: str = "1.0.0"
    api_prefix: str = "/api/v1"
    database_url: str = os.getenv(
        "DATABASE_URL", f"sqlite:///{(ROOT_DIR / 'data' / 'causaltwin.db').as_posix()}"
    )
    groq_api_key: str | None = os.getenv("GROQ_API_KEY") or None
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    default_horizon: int = int(os.getenv("DEFAULT_HORIZON", "20"))
    safe_risk_threshold: float = float(os.getenv("SAFE_RISK_THRESHOLD", "0.045"))
    cors_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
    )


settings = Settings()
