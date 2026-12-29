"""Health, dashboard statistics, and settings endpoints."""

from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi import APIRouter, Request

from app.config import GEMINI_MODELS
from app.models.schemas import (
    DashboardStatsOut,
    HealthOut,
    ServiceStatusOut,
    SettingsOut,
    SettingsUpdateRequest,
)

router = APIRouter(prefix="/api", tags=["system"])

AVAILABLE_GEMINI_MODELS = GEMINI_MODELS


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += (Path(root) / f).stat().st_size
            except OSError:
                pass
    return total


@router.get("/health", response_model=HealthOut)
async def get_health(request: Request) -> HealthOut:
    state = request.app.state
    settings = state.settings
    db_ok = state.db.ping()
    gem = state.gemini.status_summary()

    tavily_status = ServiceStatusOut(
        name="Tavily Web Search",
        configured=settings.tavily_configured,
        available=settings.tavily_configured,
        mode="live_optional" if settings.tavily_configured else "disabled_local_mode",
        detail=(
            "API key detected. Optional web search enabled when toggled per investigation."
            if settings.tavily_configured
            else "No TAVILY_API_KEY configured. VeriScan operates using local documents and direct URL checks."
        ),
    )

    return HealthOut(
        status="healthy" if db_ok else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        uptime_seconds=round(time.time() - state.started_at, 1),
        database_ok=db_ok,
        vector_store_backend=state.vector_store.backend,
        embedding_backend=state.embedder.active_backend,
        embedding_model=settings.embedding_model,
        gemini=ServiceStatusOut(
            name="Google Gemini API",
            configured=gem.configured,
            available=gem.available,
            mode="gemini_optional" if gem.configured else "local_deterministic",
            detail=gem.detail,
        ),
        tavily=tavily_status,
        storage_bytes=_dir_size_bytes(settings.data_dir),
    )


@router.get("/stats", response_model=DashboardStatsOut)
async def get_stats(request: Request) -> DashboardStatsOut:
    return request.app.state.repo.get_dashboard_stats()


@router.get("/settings", response_model=SettingsOut)
async def get_settings_info(request: Request) -> SettingsOut:
    state = request.app.state
    settings = state.settings
    repo = state.repo
    active_model = repo.get_setting("gemini_model", settings.gemini_model)
    enable_url = bool(repo.get_setting("enable_url_checks", settings.enable_url_checks))
    emb_backend = repo.get_setting("embedding_backend", settings.embedding_backend)

    return SettingsOut(
        gemini_configured=settings.gemini_configured,
        gemini_model=active_model,
        available_gemini_models=AVAILABLE_GEMINI_MODELS,
        tavily_configured=settings.tavily_configured,
        embedding_backend=emb_backend,
        active_embedding_backend=state.embedder.active_backend,
        embedding_model=settings.embedding_model,
        vector_store_backend=state.vector_store.backend,
        enable_url_checks=enable_url,
        max_upload_size_mb=settings.max_upload_size_mb,
        max_claims_per_investigation=settings.max_claims_per_investigation,
        data_dir=str(settings.data_dir),
        db_path=str(settings.db_path),
        storage_bytes=_dir_size_bytes(settings.data_dir),
        document_count=len(repo.list_documents()),
        investigation_count=len(repo.list_investigations(limit=1000)),
    )


@router.put("/settings", response_model=SettingsOut)
async def update_settings(payload: SettingsUpdateRequest, request: Request) -> SettingsOut:
    state = request.app.state
    repo = state.repo
    if payload.gemini_model and payload.gemini_model in AVAILABLE_GEMINI_MODELS:
        repo.set_setting("gemini_model", payload.gemini_model)
        state.settings.gemini_model = payload.gemini_model
    if payload.enable_url_checks is not None:
        repo.set_setting("enable_url_checks", payload.enable_url_checks)
    if payload.embedding_backend in {"auto", "sentence-transformers", "local-tfidf"}:
        repo.set_setting("embedding_backend", payload.embedding_backend)
        state.embedder.requested_backend = payload.embedding_backend
    return await get_settings_info(request)


@router.delete("/data/reset")
async def reset_all_data(request: Request):
    """Clear all local investigations, documents, and vector indexes."""
    state = request.app.state
    state.repo.clear_all_data()
    state.vector_store.clear()
    # Safely clear uploaded files inside upload_dir
    for p in state.settings.upload_dir.glob("*"):
        if p.is_file():
            try:
                p.unlink()
            except OSError:
                pass
    return {"status": "cleared", "message": "All local VeriScan documents, vectors, and investigations were deleted."}
