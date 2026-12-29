"""Unit tests for evidence analysis, calibrated 8-class verdicts, and trust score."""

import pytest

from app.models.schemas import ClaimClassification, EvidenceStance, Verdict
from app.services.evidence_analyzer import analyze_claim_evidence
from app.services.verdict_engine import compute_claim_verdict, compute_trust_score


@pytest.mark.asyncio
async def test_supporting_and_refuted_verdicts():
    sup_ev, _ = await analyze_claim_evidence(
        "clm_1",
        "In 2024, India added 24.5 GW of solar capacity.",
        [{
            "source_type": "uploaded_doc",
            "source_title": "India Energy Report 2024",
            "page_number": 1,
            "excerpt": "India added 24.5 GW of solar capacity in 2024, setting a new annual record.",
            "relevance_score": 0.85,
            "semantic_score": 0.82,
            "bm25_score": 6.4,
        }],
    )
    assert sup_ev[0].stance == EvidenceStance.SUPPORTING
    v1, _, _, _, _ = compute_claim_verdict(ClaimClassification.FACTUAL, "India added 24.5 GW of solar capacity.", sup_ev)
    assert v1 == Verdict.SUPPORTED

    con_ev, _ = await analyze_claim_evidence(
        "clm_2",
        "Solar accounted for 95% of all net renewable additions in 2024.",
        [{
            "source_type": "uploaded_doc",
            "source_title": "Global Grid Brief",
            "page_number": 1,
            "excerpt": "Solar accounted for 73% of all net renewable additions in 2024.",
            "relevance_score": 0.82,
            "semantic_score": 0.78,
            "bm25_score": 5.9,
        }],
    )
    assert con_ev[0].stance == EvidenceStance.CONTRADICTORY
    v2, _, _, _, _ = compute_claim_verdict(ClaimClassification.FACTUAL, "Solar accounted for 95%...", con_ev)
    assert v2 == Verdict.REFUTED


def test_missing_evidence_is_insufficient_not_refuted():
    verdict, _, reasoning, _, _ = compute_claim_verdict(ClaimClassification.FACTUAL, "Mars has 42 active bases.", [])
    assert verdict == Verdict.INSUFFICIENT_EVIDENCE
    assert "does NOT prove" in reasoning


def test_opinion_is_not_independently_verifiable():
    verdict, _, _, _, _ = compute_claim_verdict(ClaimClassification.OPINION, "Solar is inspiring.", [])
    assert verdict == Verdict.NOT_INDEPENDENTLY_VERIFIABLE


def test_trust_score_excludes_non_verifiable():
    score = compute_trust_score(
        {"supported": 1, "refuted": 1, "not_independently_verifiable": 5},
        factual_claims=2,
    )
    assert score == 50.0
