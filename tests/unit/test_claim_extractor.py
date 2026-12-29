"""Unit tests for claim extraction, 6-way classification, and deduplication."""

from app.models.schemas import ClaimClassification
from app.services.claim_extractor import classify_statement, extract_claims_local


def test_classify_all_six_categories():
    assert classify_statement("The EU AI Act entered into force on August 1, 2024.") == ClaimClassification.FACTUAL
    assert classify_statement("In my opinion, Python is the most beautiful language.") == ClaimClassification.OPINION
    assert classify_statement("By 2035, solar will replace all coal generation globally.") == ClaimClassification.PREDICTION
    assert classify_statement("Organizations should verify AI answers before publishing.") == ClaimClassification.RECOMMENDATION
    assert classify_statement("How does hybrid retrieval improve factual accuracy?") == ClaimClassification.QUESTION
    assert classify_statement("Sure, here is a brief overview.") == ClaimClassification.OTHER


def test_extract_claims_deduplicates_and_preserves_wording():
    answer = (
        "Global renewable capacity reached 3,870 GW in 2024. "
        "Global renewable capacity reached 3,870 GW in 2024. "
        "In my opinion, renewable energy is amazing. "
        "Teams should audit every generated statistic."
    )
    claims = extract_claims_local("How much renewable capacity?", answer)
    assert len(claims) == 3
    factual = [c for c in claims if c.classification == ClaimClassification.FACTUAL]
    assert len(factual) == 1
    assert "3,870 GW" in factual[0].original_text
    assert factual[0].research_queries
