"""Tests for provider-independent Gemini & Groq layer, free online retriever, and 4-verdict /api/verify pipeline."""

from unittest.mock import AsyncMock, patch

import pytest

from app.config import Settings
from app.services.ai_providers import (
    AIProviderError,
    AIProviderManager,
    GeminiProvider,
    GroqProvider,
    classify_http_error,
    parse_json_object,
)
from app.services.evidence_retriever import (
    OnlineEvidenceItem,
    OnlineEvidenceRetriever,
    _reconstruct_openalex_abstract,
    _unwrap_ddg_url,
    classify_domain,
    utc_iso,
)
from app.services.verifier import VerifyRequest


def test_domain_authority_tiers():
    assert classify_domain("https://www.who.int/news/item/covid")[1] == "official_gov"
    assert classify_domain("https://www.nasa.gov/mission/webb")[1] == "official_gov"
    assert classify_domain("https://doi.org/10.1038/s41586-024-00001")[1] == "research"
    assert classify_domain("https://en.wikipedia.org/wiki/Python")[1] == "institutional"
    assert classify_domain("https://www.reuters.com/world/article")[1] == "reputable"
    assert classify_domain("https://random.reddit.com/r/news")[2] < 0.4


def test_provider_error_classification_and_json_parser():
    assert classify_http_error(401, "Invalid API key")[0] == "invalid_key"
    assert classify_http_error(429, "Quota exceeded")[0] == "rate_limit"
    assert classify_http_error(404, "Model not found")[0] == "model_not_found"
    assert classify_http_error(503, "Unavailable")[1] is True

    assert parse_json_object('```json\n{"ok": true}\n```', "gemini") == {"ok": True}
    with pytest.raises(AIProviderError):
        parse_json_object("Not JSON output!", "groq")


def test_openalex_abstract_and_ddg_unwrap():
    abstract = _reconstruct_openalex_abstract({"Solar": [0], "power": [1], "grew": [2]})
    assert abstract == "Solar power grew"
    assert _unwrap_ddg_url("//duckduckgo.com/l/?uddg=https%3A%2F%2Fnasa.gov%2Fwebb") == "https://nasa.gov/webb"


@pytest.mark.asyncio
async def test_provider_connection_test_unconfigured_and_errors(test_settings: Settings):
    mgr = AIProviderManager(test_settings)
    gem_res = await mgr.gemini.test_connection()
    assert not gem_res.ok and gem_res.error_code == "not_configured"
    groq_res = await mgr.groq.test_connection()
    assert not groq_res.ok and groq_res.error_code == "not_configured"

    # Simulated invalid key on Groq
    bad_settings = test_settings.model_copy(update={"groq_api_key": "gsk_invalid"})
    g = GroqProvider(bad_settings)
    g.generate_json = AsyncMock(side_effect=AIProviderError("API key rejected", provider="groq", error_code="invalid_key", status_code=401))
    res = await g.test_connection()
    assert not res.ok and res.error_code == "invalid_key"

    # Simulated rate limit on Gemini
    gem_settings = test_settings.model_copy(update={"gemini_api_key": "AIza_fake"})
    gem = GeminiProvider(gem_settings)
    gem.generate_json = AsyncMock(side_effect=AIProviderError("Rate limit exceeded", provider="gemini", error_code="rate_limit", status_code=429))
    res2 = await gem.test_connection()
    assert not res2.ok and res2.error_code == "rate_limit"


@pytest.mark.asyncio
async def test_verify_endpoint_all_four_verdicts_and_validation(app_client):
    # Empty / too-short input rejected
    assert app_client.post("/api/verify", json={"text": "hi"}).status_code == 422

    # Providers list never leaks keys
    provs = app_client.get("/api/providers")
    assert provs.status_code == 200
    body = provs.json()
    assert "gemini" in body["providers"] and "groq" in body["providers"]
    assert "AIza" not in str(body) and "gsk_" not in str(body)
    assert "gemini_api_key" not in body and "groq_api_key" not in body

    # Settings switch to groq and back
    upd = app_client.put("/api/providers/settings", json={"ai_provider": "groq", "groq_model": "openai/gpt-oss-20b"})
    assert upd.status_code == 200
    assert upd.json()["active_provider"] == "groq"
    assert upd.json()["providers"]["groq"]["model"] == "openai/gpt-oss-20b"
    app_client.put("/api/providers/settings", json={"ai_provider": "gemini"})

    # Test connection endpoint without keys returns honest error
    t_res = app_client.post("/api/providers/test", json={"provider": "gemini"})
    assert t_res.status_code == 200
    assert t_res.json()["ok"] is False
    assert t_res.json()["error_code"] == "not_configured"

    # INSUFFICIENT EVIDENCE when no sources retrieved
    state = app_client.app.state
    state.online_retriever.retrieve_for_claim = AsyncMock(return_value=([], []))
    r_ins = app_client.post("/api/verify", json={"text": "Zephyr-99 station launched in 2049.", "use_local_docs": False})
    assert r_ins.status_code == 200
    d_ins = r_ins.json()
    assert d_ins["verdict"] == "INSUFFICIENT EVIDENCE"
    assert d_ins["evidence_strength"] == "NONE"

    # SUPPORTED with mocked live evidence + AI evaluation
    ev_item = OnlineEvidenceItem(
        title="WHO Statement — May 2023",
        url="https://www.who.int/news/item/05-05-2023",
        domain="who.int",
        source_tier="official_gov",
        authority_score=0.95,
        excerpt="The WHO declared on May 5, 2023 that COVID-19 no longer constitutes a global health emergency.",
        publication_date="2023-05-05",
        retrieved_at=utc_iso(),
        retriever="duckduckgo",
        relevance_score=0.88,
    )
    state.online_retriever.retrieve_for_claim = AsyncMock(return_value=([ev_item], []))
    state.settings.gemini_api_key = "fake_key_for_mock"
    state.providers.gemini.generate_json = AsyncMock(
        return_value={
            "verdict": "SUPPORTED",
            "explanation": "The WHO officially ended the COVID-19 global health emergency in May 2023.",
            "supporting": [{"index": 0, "summary": "WHO statement confirms the declaration on May 5, 2023."}],
            "contradicting": [],
            "final_note": "Confirmed by an official health authority source.",
        }
    )
    r_sup = app_client.post(
        "/api/verify",
        json={"text": "WHO ended the COVID-19 global health emergency in May 2023.", "use_local_docs": False},
    )
    assert r_sup.status_code == 200
    d_sup = r_sup.json()
    assert d_sup["verdict"] == "SUPPORTED"
    assert d_sup["evidence_strength"] == "MODERATE"
    assert len(d_sup["supporting_evidence"]) == 1
    assert d_sup["supporting_evidence"][0]["url"] == "https://www.who.int/news/item/05-05-2023"

    # CONTRADICTED when AI evaluates contradicting evidence
    con_item = OnlineEvidenceItem(
        title="NASA James Webb Launch",
        url="https://www.nasa.gov/mission/webb",
        domain="nasa.gov",
        source_tier="official_gov",
        authority_score=0.95,
        excerpt="James Webb Space Telescope launched on December 25, 2021 from French Guiana.",
        publication_date="2021-12-25",
        retrieved_at=utc_iso(),
        retriever="wikipedia",
        relevance_score=0.85,
    )
    state.online_retriever.retrieve_for_claim = AsyncMock(return_value=([con_item], []))
    state.providers.gemini.generate_json = AsyncMock(
        return_value={
            "verdict": "CONTRADICTED",
            "explanation": "NASA launched the James Webb Space Telescope in December 2021 from French Guiana, not 2018 from Florida.",
            "supporting": [],
            "contradicting": [{"index": 0, "summary": "NASA confirms launch date December 25, 2021 from French Guiana."}],
            "final_note": "Both the year and launch location are contradicted.",
        }
    )
    r_con = app_client.post(
        "/api/verify",
        json={"text": "James Webb Space Telescope launched in 2018 from Florida.", "use_local_docs": False},
    )
    assert r_con.status_code == 200
    assert r_con.json()["verdict"] == "CONTRADICTED"
    assert len(r_con.json()["contradicting_evidence"]) == 1

    # PARTIALLY SUPPORTED on mixed/conflicting sources
    state.providers.gemini.generate_json = AsyncMock(
        return_value={
            "verdict": "PARTIALLY SUPPORTED",
            "explanation": "One source supports the core fact while another disputes a detail.",
            "supporting": [{"index": 0, "summary": "Supports the telescope reference."}],
            "contradicting": [{"index": 0, "summary": "Disputes the launch year."}],
            "final_note": "Sources conflict on specific details.",
        }
    )
    r_part = app_client.post(
        "/api/verify",
        json={"text": "James Webb Space Telescope launched in 2020.", "use_local_docs": False},
    )
    assert r_part.status_code == 200
    assert r_part.json()["verdict"] == "PARTIALLY SUPPORTED"

    # Malformed AI response falls back gracefully without crashing
    state.providers.gemini.generate_json = AsyncMock(
        side_effect=AIProviderError("Malformed JSON", provider="gemini", error_code="malformed_response")
    )
    r_mal = app_client.post(
        "/api/verify",
        json={"text": "James Webb Space Telescope launched on December 25, 2021.", "use_local_docs": False},
    )
    assert r_mal.status_code == 200
    assert any(
    "unavailable" in w.lower() or "malformed_response" in w.lower()
    for w in r_mal.json()["warnings"]
    )
    assert r_mal.json()["provider_used"] == "local_deterministic"
