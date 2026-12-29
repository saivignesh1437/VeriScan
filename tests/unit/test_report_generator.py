"""Unit tests for citation extraction, fabricated vs inaccessible distinction, and report generation."""

import json
import pytest

from app.models.schemas import (
    CitationStatus,
    ClaimClassification,
    ClaimOut,
    InvestigationDetailOut,
    InvestigationStatus,
    Verdict,
)
from app.services.citation_auditor import audit_citations, extract_citations
from app.services.report_generator import generate_json_report, generate_pdf_report
from app.services.web_research import URLCheckResult, WebResearchClient


def test_extract_citations_multiple_types():
    text = (
        "According to annual_report.pdf, adoption jumped [1]. "
        "See (Smith et al., 2024) and DOI 10.1038/s41586-024-00001-x "
        "and https://example.com/2099/fake-study."
    )
    cits = extract_citations(text, explicit_urls=["https://www.nist.gov/itl/ai-risk-management-framework"])
    types = {c.citation_type for c in cits}
    assert "url" in types
    assert "doi" in types
    assert "author_year" in types
    assert "document_ref" in types
    assert "inline_bracket" in types


@pytest.mark.asyncio
async def test_audit_citations_distinguishes_inaccessible_from_fabricated(test_settings):
    class StubWeb(WebResearchClient):
        async def check_and_fetch_url(self, url: str) -> URLCheckResult:
            return URLCheckResult(
                url=url,
                accessible=False,
                blocked_security=False,
                http_status=403,
                title=None,
                content_excerpt="",
                note="HTTP 403 paywall/bot restriction",
            )

    claim = ClaimOut(
        id="clm_1",
        investigation_id="inv_1",
        claim_index=1,
        original_text="See https://example.com/2099/fake and https://paywalled-journal.org/article",
        normalized_text="See report.",
        classification=ClaimClassification.FACTUAL,
        verdict=Verdict.INSUFFICIENT_EVIDENCE,
        confidence=0.4,
        reasoning="Pending.",
    )
    cits, _ = await audit_citations(
        "inv_1",
        claim.original_text,
        [claim],
        [],
        StubWeb(test_settings),
        enable_url_checks=True,
    )
    by_url = {c.url: c for c in cits}
    assert by_url["https://example.com/2099/fake"].status == CitationStatus.SUSPECTED_FABRICATED
    assert by_url["https://paywalled-journal.org/article"].status == CitationStatus.INACCESSIBLE
    assert "does NOT mean fabricated" in by_url["https://paywalled-journal.org/article"].explanation


def test_pdf_and_json_report_generation():
    inv = InvestigationDetailOut(
        id="inv_test1",
        title="Report Test Audit",
        question="Did capacity grow?",
        ai_answer="Solar grew 73% in 2024.",
        status=InvestigationStatus.COMPLETED,
        engine_mode="local_deterministic",
        total_claims=1,
        factual_claims=1,
        verdict_counts={"supported": 1},
        trust_score=100.0,
        created_at="2026-12-28T12:00:00+00:00",
        updated_at="2026-12-28T12:00:05+00:00",
        completed_at="2026-12-28T12:00:05+00:00",
        claims=[
            ClaimOut(
                id="clm_1",
                investigation_id="inv_test1",
                claim_index=1,
                original_text="Solar grew 73% in 2024.",
                normalized_text="Solar grew 73% in 2024.",
                classification=ClaimClassification.FACTUAL,
                verdict=Verdict.SUPPORTED,
                confidence=0.88,
                reasoning="Verified against source.",
            )
        ],
    )
    js = generate_json_report(inv)
    parsed = json.loads(js)
    assert parsed["report_format"] == "veriscan-audit-report-v1"
    pdf_bytes = generate_pdf_report(inv)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000
