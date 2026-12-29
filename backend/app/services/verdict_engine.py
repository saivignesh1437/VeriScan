"""8-class calibrated Verdict Engine with claim-specific reasoning and evidence limitations."""

from __future__ import annotations

from typing import Dict, List, Tuple

from app.models.schemas import (
    ClaimClassification,
    DeterministicCheckResult,
    EvidenceItemOut,
    EvidenceStance,
    Verdict,
)


def compute_claim_verdict(
    classification: ClaimClassification,
    claim_text: str,
    evidence: List[EvidenceItemOut],
    *,
    had_external_warning: bool = False,
) -> Tuple[Verdict, float, str, List[str], List[DeterministicCheckResult]]:
    """Produce a transparent, conservative verdict without equating missing evidence with falsehood."""
    limitations: List[str] = []
    # Aggregate key deterministic checks across top relevant non-irrelevant evidence
    agg_checks: List[DeterministicCheckResult] = []
    for ev in evidence[:4]:
        if ev.stance != EvidenceStance.IRRELEVANT:
            agg_checks.extend(ev.checks)

    # Non-factual statements are never given factual true/false verdicts
    if classification != ClaimClassification.FACTUAL:
        label = classification.value.replace("_", " ")
        return (
            Verdict.NOT_INDEPENDENTLY_VERIFIABLE,
            0.90,
            f"Classified as a {label}, which is inherently non-factual or forward-looking and cannot be independently verified as true or false.",
            [f"Statement type '{label}' is excluded from factual truth-value scoring."],
            [],
        )

    supporting = [e for e in evidence if e.stance == EvidenceStance.SUPPORTING and not e.is_duplicate_source]
    contradictory = [e for e in evidence if e.stance == EvidenceStance.CONTRADICTORY and not e.is_duplicate_source]
    neutral = [e for e in evidence if e.stance == EvidenceStance.NEUTRAL]

    unique_sources = {e.source_title.lower() for e in (supporting + contradictory)}
    if len(supporting) == 1 and not contradictory:
        limitations.append("Verdict relies on a single independent source; corroborate with additional primary sources.")
    if any(e.prompt_injection_flagged for e in evidence):
        limitations.append("Prompt-injection pattern detected in one or more retrieved sources; suspicious passages were neutralized and penalized.")
    if had_external_warning:
        limitations.append("One or more optional external services were unavailable; verdict relies on locally accessible evidence.")

    # No usable evidence retrieved
    if not supporting and not contradictory:
        if neutral:
            if any(e.temporal_consistency == "potentially_outdated" for e in neutral):
                return (
                    Verdict.OUTDATED,
                    0.55,
                    f"Retrieved {len(neutral)} related passage(s), but the most recent referenced dates are older than the present-tense claim.",
                    limitations + ["Newer sources are needed to confirm whether the statement still holds today."],
                    agg_checks[:8],
                )
            return (
                Verdict.INSUFFICIENT_EVIDENCE,
                0.42,
                f"Found {len(neutral)} contextually related passage(s), but none provide sufficient direct confirmation or refutation. Missing direct evidence does NOT prove the claim is false.",
                limitations + ["Neutral or tangential context cannot substantiate factual support."],
                agg_checks[:8],
            )
        return (
            Verdict.INSUFFICIENT_EVIDENCE,
            0.25,
            "No relevant evidence was found in the available documents or enabled sources. Absence of evidence does NOT prove the claim is false.",
            limitations + ["Upload authoritative PDFs/TXTs or configure Tavily web search to expand coverage."],
            [],
        )

    # Check quantitative/date/comparison contradictions
    has_num_mismatch = any(c.check_type in {"percentage", "number"} and c.status == "mismatch" for c in agg_checks)
    has_date_mismatch = any(c.check_type == "date" and c.status == "mismatch" for c in agg_checks)
    has_stale = any(e.temporal_consistency == "potentially_outdated" for e in evidence if e.stance != EvidenceStance.IRRELEVANT)

    avg_sup_q = sum(e.source_quality_score for e in supporting) / len(supporting) if supporting else 0.0
    avg_con_q = sum(e.source_quality_score for e in contradictory) / len(contradictory) if contradictory else 0.0

    # Both supporting and contradictory evidence present
    if supporting and contradictory:
        if has_num_mismatch:
            return (
                Verdict.MISLEADING,
                round(min(0.82, 0.58 + 0.08 * len(contradictory)), 2),
                f"Evidence shows topical alignment ({len(supporting)} supporting) alongside a numerical or quantitative discrepancy ({len(contradictory)} contradictory source(s)).",
                limitations + ["Verify exact units, denominators, and reporting periods across sources."],
                agg_checks[:8],
            )
        if avg_sup_q > avg_con_q + 0.22 and len(supporting) > len(contradictory):
            return (
                Verdict.PARTIALLY_SUPPORTED,
                0.63,
                f"{len(supporting)} higher-quality source(s) support core aspects, while {len(contradictory)} source(s) raise conflicting details.",
                limitations,
                agg_checks[:8],
            )
        return (
            Verdict.MIXED_EVIDENCE,
            0.55,
            f"Independent evidence is divided: {len(supporting)} supporting source(s) and {len(contradictory)} contradictory source(s) across {len(unique_sources)} unique source(s).",
            limitations + ["Human review recommended to resolve source disagreement."],
            agg_checks[:8],
        )

    # Only contradictory evidence
    if contradictory and not supporting:
        if has_date_mismatch and not has_num_mismatch:
            return (
                Verdict.OUTDATED,
                round(min(0.84, 0.62 + 0.08 * len(contradictory)), 2),
                f"Evidence ({len(contradictory)} source(s)) conflicts on dates/years referenced by the claim, indicating potentially outdated or misdated information.",
                limitations,
                agg_checks[:8],
            )
        if has_num_mismatch:
            detail = next((c.explanation for c in agg_checks if c.check_type in {"percentage", "number"} and c.status == "mismatch"), "")
            return (
                Verdict.REFUTED,
                round(min(0.90, 0.68 + 0.08 * len(contradictory)), 2),
                f"Claim is refuted by {len(contradictory)} contradictory passage(s). {detail}".strip(),
                limitations,
                agg_checks[:8],
            )
        return (
            Verdict.REFUTED,
            round(min(0.86, 0.62 + 0.09 * len(contradictory)), 2),
            f"Claim is directly contradicted by {len(contradictory)} source passage(s) with no supporting evidence retrieved.",
            limitations,
            agg_checks[:8],
        )

    # Only supporting evidence
    if has_stale:
        return (
            Verdict.OUTDATED,
            0.60,
            f"Historical evidence supports the claim ({len(supporting)} source(s)), but referenced dates suggest the information may be outdated for a present-tense statement.",
            limitations,
            agg_checks[:8],
        )

    avg_rel = sum(e.relevance_score for e in supporting) / len(supporting)
    if len(supporting) >= 2 and avg_rel >= 0.45 and avg_sup_q >= 0.65:
        conf = min(0.93, 0.68 + 0.08 * min(len(unique_sources), 3) + 0.1 * avg_rel)
        return (
            Verdict.SUPPORTED,
            round(conf, 2),
            f"Corroborated by {len(supporting)} supporting passage(s) across {len(unique_sources)} unique source(s) (avg source quality {avg_sup_q:.2f}) with no contradictions detected.",
            limitations,
            agg_checks[:8],
        )

    if supporting[0].entity_overlap >= 0.5 and avg_rel >= 0.40:
        conf = min(0.82, 0.62 + 0.15 * avg_rel)
        return (
            Verdict.SUPPORTED,
            round(conf, 2),
            f"Directly supported by '{supporting[0].source_title}'"
            + (f" (page {supporting[0].page_number})" if supporting[0].page_number else "")
            + " with aligned entities and no conflicting evidence retrieved.",
            limitations,
            agg_checks[:8],
        )

    return (
        Verdict.PARTIALLY_SUPPORTED,
        round(min(0.68, 0.48 + 0.2 * avg_rel), 2),
        f"Found {len(supporting)} partially aligned supporting passage(s), though coverage or source corroboration is incomplete.",
        limitations + ["Additional primary evidence would strengthen confidence."],
        agg_checks[:8],
    )


def compute_trust_score(verdict_counts: Dict[str, int], factual_claims: int) -> float | None:
    """Compute an interpretable 0-100 Trust Score over factual claims only."""
    if factual_claims <= 0:
        return None
    weights = {
        Verdict.SUPPORTED.value: 100.0,
        Verdict.PARTIALLY_SUPPORTED.value: 68.0,
        Verdict.OUTDATED.value: 45.0,
        Verdict.MIXED_EVIDENCE.value: 42.0,
        Verdict.INSUFFICIENT_EVIDENCE.value: 50.0,  # Neutral! Not penalized like refuted
        Verdict.MISLEADING.value: 25.0,
        Verdict.REFUTED.value: 0.0,
        Verdict.NOT_INDEPENDENTLY_VERIFIABLE.value: 50.0,
    }
    total_w = 0.0
    total_n = 0
    for k, count in verdict_counts.items():
        if k == Verdict.NOT_INDEPENDENTLY_VERIFIABLE.value:
            continue
        total_w += weights.get(k, 50.0) * count
        total_n += count
    if total_n == 0:
        return None
    return round(total_w / total_n, 1)
