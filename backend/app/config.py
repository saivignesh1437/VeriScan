"""Central configuration management for VeriScan."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]

GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "VeriScan"
    app_version: str = "2.0.0"
    app_tagline: str = "Evidence-based verification for claims and AI-generated answers."

    # Provider selection
    ai_provider: str = Field(default="gemini")  # gemini | groq

    # Primary External AI: Google Gemini
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_timeout_seconds: float = Field(default=30.0, ge=5.0, le=120.0)
    gemini_max_retries: int = Field(default=2, ge=0, le=5)

    # Alternative External AI: Groq
    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="openai/gpt-oss-120b")
    groq_timeout_seconds: float = Field(default=30.0, ge=5.0, le=120.0)
    groq_max_retries: int = Field(default=2, ge=0, le=5)

    # Optional Web Research Upgrade: Tavily
    tavily_api_key: str = Field(default="")
    tavily_timeout_seconds: float = Field(default=12.0, ge=3.0, le=60.0)

    # Zero-key Online Evidence Retrieval
    enable_online_search: bool = Field(default=True)
    online_search_timeout_seconds: float = Field(default=10.0, ge=3.0, le=30.0)
    max_sources_per_claim: int = Field(default=5, ge=1, le=10)

    # Storage paths
    veriscan_data_dir: str = Field(default="data")
    veriscan_db_path: str = Field(default="data/veriscan.db")
    veriscan_qdrant_path: str = Field(default="data/qdrant")
    veriscan_upload_dir: str = Field(default="data/uploads")
    veriscan_report_dir: str = Field(default="data/reports")

    # Embedding configuration (local document library)
    embedding_backend: str = Field(default="auto")
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    allow_model_download: bool = Field(default=False)

    # Limits & Safety
    max_upload_size_mb: int = Field(default=20, ge=1, le=100)
    max_documents_per_request: int = Field(default=10, ge=1, le=50)
    max_claims_per_investigation: int = Field(default=20, ge=1, le=50)
    enable_url_checks: bool = Field(default=True)
    url_check_timeout_seconds: float = Field(default=8.0, ge=2.0, le=30.0)

    # Server
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000)
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000"
    )
    log_level: str = Field(default="INFO")

    def resolve_path(self, raw: str) -> Path:
        p = Path(raw)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return p.resolve()

    @property
    def data_dir(self) -> Path:
        return self.resolve_path(self.veriscan_data_dir)

    @property
    def db_path(self) -> Path:
        return self.resolve_path(self.veriscan_db_path)

    @property
    def qdrant_path(self) -> Path:
        return self.resolve_path(self.veriscan_qdrant_path)

    @property
    def upload_dir(self) -> Path:
        return self.resolve_path(self.veriscan_upload_dir)

    @property
    def report_dir(self) -> Path:
        return self.resolve_path(self.veriscan_report_dir)

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def effective_gemini_key(self) -> str:
        return (self.gemini_api_key or os.environ.get("GOOGLE_API_KEY", "")).strip()

    @property
    def effective_groq_key(self) -> str:
        return self.groq_api_key.strip()

    @property
    def gemini_configured(self) -> bool:
        return bool(self.effective_gemini_key)

    @property
    def groq_configured(self) -> bool:
        return bool(self.effective_groq_key)

    @property
    def tavily_configured(self) -> bool:
        return bool(self.tavily_api_key.strip())

    def ensure_directories(self) -> None:
        for path in (self.data_dir, self.db_path.parent, self.qdrant_path, self.upload_dir, self.report_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
