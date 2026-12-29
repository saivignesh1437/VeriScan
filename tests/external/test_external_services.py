"""External service integration tests (live tests explicitly skipped if API keys are absent)."""

import os
import pytest

from app.config import Settings
from app.services.ai_providers import GeminiProvider, GroqProvider
from app.services.web_research import WebResearchClient

HAS_GEMINI = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
HAS_GROQ = bool(os.environ.get("GROQ_API_KEY"))
HAS_TAVILY = bool(os.environ.get("TAVILY_API_KEY"))


@pytest.mark.skipif(not HAS_GEMINI, reason="GEMINI_API_KEY not set — live Gemini test not executed.")
@pytest.mark.asyncio
async def test_live_gemini_connection():
    res = await GeminiProvider(Settings()).test_connection()
    assert res.ok, res.message


@pytest.mark.skipif(not HAS_GROQ, reason="GROQ_API_KEY not set — live Groq test not executed.")
@pytest.mark.asyncio
async def test_live_groq_connection():
    res = await GroqProvider(Settings()).test_connection()
    assert res.ok, res.message


@pytest.mark.skipif(not HAS_TAVILY, reason="TAVILY_API_KEY not set — live Tavily test not executed.")
@pytest.mark.asyncio
async def test_live_tavily_search():
    results = await WebResearchClient(Settings()).search_tavily("Python 3.12 release date", max_results=2)
    assert len(results) >= 1
