"""Failure-resilience tests simulating Gemini 429/503, malformed LLM JSON, Tavily outage, and bad PDFs."""

from unittest.mock import AsyncMock

import pytest

from app.models.schemas import InvestigationStatus
from app.services.claim_extractor import extract_claims
from app.services.llm_client import GeminiClient, LLMUnavailableError
from app.services.web_research import WebResearchClient, WebResearchError


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [429, 503])
async def test_gemini_rate_limit_and_503_gracefully_fallback(test_settings, code):
    settings = test_settings.model_copy(update={"gemini_api_key": "fake-key-for-mock-test"})
    client = GeminiClient(settings)
    client.generate_json = AsyncMock(
        side_effect=LLMUnavailableError(f"Simulated HTTP {code}", status_code=code, retryable=True)
    )
    claims, mode, warning = await extract_claims(
        "When did X happen?",
        "Project Alpha launched in 2024 with 120 engineers.",
        gemini=client,
        mode_preference="auto",
    )
    assert mode == "hybrid_fallback"
    assert warning is not None and str(code) in warning
    assert len(claims) == 1


@pytest.mark.asyncio
async def test_gemini_malformed_json_parser(test_settings):
    client = GeminiClient(test_settings)
    with pytest.raises(LLMUnavailableError):
        client._parse_json_response("Sorry, I cannot output JSON right now!")
    parsed = client._parse_json_response("```json\n{\"claims\": []}\n```")
    assert parsed == {"claims": []}


@pytest.mark.asyncio
async def test_tavily_outage_preserves_investigation(app_client):
    state = app_client.app.state
    state.settings.tavily_api_key = "fake-tavily-mock"
    state.web_client.search_tavily = AsyncMock(side_effect=WebResearchError("Tavily service unavailable (HTTP 503)."))

    resp = app_client.post(
        "/api/investigations/sync",
        json={
            "question": "What happened in 2024?",
            "ai_answer": "Global output increased by 3.2% in 2024.",
            "use_web_search": True,
            "check_citations": False,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == InvestigationStatus.COMPLETED_WITH_WARNINGS.value
    assert any("Tavily" in w for w in data["warnings"])
    assert data["total_claims"] == 1


def test_corrupted_pdf_upload_records_failed_status_without_crashing(app_client):
    resp = app_client.post(
        "/api/documents/upload",
        files={"files": ("broken.pdf", b"%PDF-1.7 CORRUPT GARBAGE", "application/pdf")},
    )
    assert resp.status_code == 200
    doc = resp.json()[0]
    assert doc["status"] == "failed"
    assert doc["error_message"] is not None
