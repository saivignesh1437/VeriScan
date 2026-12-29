"""Streamlined /api/verify and /api/providers endpoints with truthful persisted test state."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from app.config import GEMINI_MODELS, GROQ_MODELS
from app.services.verifier import VerifyRequest, VerifyResponse

router = APIRouter(prefix="/api", tags=["verify"])


class ProviderTestRequest(BaseModel):
    provider: str  # gemini | groq
    model: Optional[str] = None


class ProviderSettingsUpdate(BaseModel):
    ai_provider: Optional[str] = None  # gemini | groq
    gemini_model: Optional[str] = None
    groq_model: Optional[str] = None
    enable_online_search: Optional[bool] = None
    enable_url_checks: Optional[bool] = None


def _build_provider_payload(state, name: str, model: str, available_models: list[str]) -> dict:
    st = state.providers.get(name).status(model)
    saved = state.repo.get_setting(f"provider_test_{name}", None)
    # Invalidate stale test status if model changed or key is no longer configured
    test_valid = (
        isinstance(saved, dict)
        and st.configured
        and saved.get("model") == model
    )
    last_ok = bool(saved.get("ok")) if test_valid else None
    operational = (
        "operational"
        if (test_valid and last_ok is True)
        else ("unavailable" if (test_valid and last_ok is False) else ("not_configured" if not st.configured else "untested"))
    )
    return {
        "provider": st.provider,
        "display_name": st.display_name,
        "configured": st.configured,
        "model": st.model,
        "available_models": available_models,
        "quota_note": st.quota_note,
        "detail": st.detail,
        "env_var": st.env_var,
        "last_test_ok": last_ok,
        "last_tested_at": saved.get("tested_at") if test_valid else None,
        "last_test_latency_ms": saved.get("latency_ms") if test_valid else None,
        "last_test_error": saved.get("message") if (test_valid and not last_ok) else None,
        "operational_status": operational,  # operational | unavailable | untested | not_configured
    }


@router.post("/verify", response_model=VerifyResponse)
async def verify_text(payload: VerifyRequest, request: Request) -> VerifyResponse:
    """Verify a claim or AI-generated answer using live evidence retrieval + Gemini/Groq evaluation."""
    if not payload.text.strip() or len(payload.text.strip()) < 5:
        raise HTTPException(status_code=400, detail="Please enter a claim or AI-generated answer (at least 5 characters).")
    return await request.app.state.verifier.verify(payload)


@router.get("/providers")
async def list_providers(request: Request):
    """Return non-secret status, persisted test status, and model lists for Gemini & Groq."""
    state = request.app.state
    repo = state.repo
    settings = state.settings
    active = repo.get_setting("ai_provider", settings.ai_provider)
    gemini_model = repo.get_setting("gemini_model", settings.gemini_model)
    groq_model = repo.get_setting("groq_model", settings.groq_model)
    enable_online = bool(repo.get_setting("enable_online_search", settings.enable_online_search))

    return {
        "active_provider": active,
        "enable_online_search": enable_online,
        "online_sources": ["OpenAlex (scholarly)", "Wikipedia", "DuckDuckGo Web"]
        + (["Tavily (API key set)"] if settings.tavily_configured else []),
        "tavily_configured": settings.tavily_configured,
        "providers": {
            "gemini": _build_provider_payload(state, "gemini", gemini_model, GEMINI_MODELS),
            "groq": _build_provider_payload(state, "groq", groq_model, GROQ_MODELS),
        },
    }


@router.post("/providers/test")
async def test_provider_connection(payload: ProviderTestRequest, request: Request):
    """Run a live connectivity test against Gemini or Groq and persist result (never exposes secrets)."""
    state = request.app.state
    name = (payload.provider or "").strip().lower()
    if name not in {"gemini", "groq"}:
        raise HTTPException(status_code=400, detail="Provider must be 'gemini' or 'groq'.")
    prov = state.providers.get(name)
    model = payload.model or state.repo.get_setting(f"{name}_model", prov.default_model)
    res = await prov.test_connection(model=model)
    tested_at = datetime.now(timezone.utc).isoformat()
    state.repo.set_setting(
        f"provider_test_{name}",
        {
            "ok": res.ok,
            "model": res.model,
            "latency_ms": res.latency_ms,
            "error_code": res.error_code,
            "message": res.message,
            "tested_at": tested_at,
        },
    )
    return {
        "ok": res.ok,
        "provider": res.provider,
        "model": res.model,
        "latency_ms": res.latency_ms,
        "error_code": res.error_code,
        "message": res.message,
        "quota_note": res.quota_note,
        "tested_at": tested_at,
    }


@router.put("/providers/settings")
async def update_provider_settings(payload: ProviderSettingsUpdate, request: Request):
    state = request.app.state
    repo = state.repo
    if payload.ai_provider in {"gemini", "groq"}:
        repo.set_setting("ai_provider", payload.ai_provider)
        state.settings.ai_provider = payload.ai_provider
    if payload.gemini_model and payload.gemini_model.strip():
        mdl = payload.gemini_model.strip()[:80]
        repo.set_setting("gemini_model", mdl)
        state.settings.gemini_model = mdl
    if payload.groq_model and payload.groq_model.strip():
        mdl = payload.groq_model.strip()[:80]
        repo.set_setting("groq_model", mdl)
        state.settings.groq_model = mdl
    if payload.enable_online_search is not None:
        repo.set_setting("enable_online_search", payload.enable_online_search)
        state.settings.enable_online_search = payload.enable_online_search
    if payload.enable_url_checks is not None:
        repo.set_setting("enable_url_checks", payload.enable_url_checks)
    return await list_providers(request)
