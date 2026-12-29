"""Deterministic temporal, numerical, percentage, comparison, entity, and attribute-value verification checks."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import List, Optional, Set, Tuple

from app.models.schemas import DeterministicCheckResult

_YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2}|2100)\b")
_PCT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent\b|per\s+cent\b)", re.IGNORECASE)
_MONEY_NUM_RE = re.compile(
    r"(?:[\$€£₹]\s*)?(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(trillion|billion|million|thousand|bn|mn|k)?\b",
    re.IGNORECASE,
)
_ENTITY_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*|[A-Z]{2,}(?:\s+[A-Z]{2,})*)\b")
_ENTITY_STOPWORDS = {
    "The", "This", "That", "These", "Those", "In", "On", "At", "By", "For", "From", "With",
    "As", "An", "And", "But", "Or", "If", "It", "Its", "He", "She", "They", "We", "You",
    "However", "Additionally", "Furthermore", "Moreover", "Therefore", "Thus", "According",
    "Overall", "Since", "While", "Whereas", "During", "After", "Before", "Between", "Among",
    "Currently", "Today", "Recent", "Recently", "Modern", "Annual", "Global", "World",
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
    "Saturday", "Sunday", "Notably", "Specifically", "Historically", "Report", "Study",
}

_UNIT_MULTIPLIERS = {
    "trillion": 1e12,
    "billion": 1e9,
    "bn": 1e9,
    "million": 1e6,
    "mn": 1e6,
    "thousand": 1e3,
    "k": 1e3,
}

_INCREASE_WORDS = {"increased", "increase", "grew", "grow", "rose", "rise", "higher", "exceeded", "expanded", "up", "more", "above", "surged"}
_DECREASE_WORDS = {"decreased", "decrease", "fell", "fall", "dropped", "drop", "lower", "declined", "decline", "reduced", "down", "less", "below", "shrunk"}
_CURRENT_MARKERS = re.compile(r"\b(currently|today|as of now|at present|presently|latest|right now|still is|most recent)\b", re.IGNORECASE)

# General-purpose attribute/copula patterns (zero hardcoded facts!)
_CLAIM_ATTR_RE = re.compile(
    r"^(?:the\s+)?(?P<attr>[a-z][a-z\s\-]{2,32}?)\s+(?:of|in|for)\s+(?P<subj>[A-Z][A-Za-z0-9\-\s]{1,35}?)\s+(?:is|was|are|were)\s+(?:the\s+)?(?P<val>[A-Z][A-Za-z0-9\-\s]{1,35}?)[.!?]?$"
)


def extract_years(text: str) -> List[int]:
    return sorted({int(y) for y in _YEAR_RE.findall(text or "")})


def extract_percentages(text: str) -> List[float]:
    vals: List[float] = []
    for m in _PCT_RE.findall(text or ""):
        try:
            vals.append(float(m))
        except ValueError:
            pass
    return vals


def extract_quantities(text: str) -> List[Tuple[float, str]]:
    """Extract numeric quantities normalized with scale multipliers (excluding bare 4-digit years and percentages)."""
    pct_spans = {m.span() for m in _PCT_RE.finditer(text or "")}
    results: List[Tuple[float, str]] = []
    for match in _MONEY_NUM_RE.finditer(text or ""):
        span = match.span()
        if any(span[0] >= ps[0] and span[1] <= ps[1] for ps in pct_spans):
            continue
        raw_num = match.group(1).replace(",", "")
        unit = (match.group(2) or "").lower()
        try:
            val = float(raw_num)
        except ValueError:
            continue
        if not unit and 1900 <= val <= 2100 and "." not in raw_num:
            continue
        scaled = val * _UNIT_MULTIPLIERS.get(unit, 1.0)
        label = f"{match.group(1)}{(' ' + unit) if unit else ''}".strip()
        results.append((scaled, label))
    return results


def extract_entities(text: str) -> Set[str]:
    ents: Set[str] = set()
    for match in _ENTITY_RE.findall(text or ""):
        cleaned = match.strip()
        if cleaned in _ENTITY_STOPWORDS:
            continue
        if len(cleaned) >= 2:
            ents.add(cleaned.lower())
    return ents


def compute_entity_overlap(claim: str, evidence: str) -> float:
    c_ents = extract_entities(claim)
    if not c_ents:
        return 0.5
    ev_lower = (evidence or "").lower()
    matched = sum(1 for e in c_ents if e in ev_lower)
    return round(matched / len(c_ents), 4)


def detect_attribute_value_conflict(claim_text: str, evidence_text: str) -> Optional[DeterministicCheckResult]:
    """General-purpose detector for 'The <attr> of <subject> is <claimed_val>' vs evidence naming a different value.

    Works for capitals, CEOs, presidents, currencies, headquarters, founders, languages, etc. — zero hardcoding.
    """
    m = _CLAIM_ATTR_RE.match((claim_text or "").strip())
    if not m:
        return None
    attr = m.group("attr").strip().lower()
    subj = m.group("subj").strip()
    claimed_val = m.group("val").strip()
    ev = (evidence_text or "").strip()
    ev_low = ev.lower()

    if subj.lower() not in ev_low or attr not in ev_low:
        return None

    # Pattern A: "<TrueVal> is (the) <attr> of <subj>" (e.g., "Canberra is the capital city of Australia")
    pat_a = re.compile(
        rf"\b([A-Z][A-Za-z\-]+(?:\s+[A-Z][A-Za-z\-]+){{0,2}})\s+(?:is|was)\s+(?:the\s+)?{re.escape(attr)}(?:\s+[a-z]+){{0,2}}\s+(?:of|in|for)\s+(?:the\s+)?{re.escape(subj)}\b"
    )
    # Pattern B: "(the) <attr> of <subj> is <TrueVal>"
    pat_b = re.compile(
        rf"\b{re.escape(attr)}(?:\s+[a-z]+){{0,2}}\s+(?:of|in|for)\s+(?:the\s+)?{re.escape(subj)}\s+(?:is|was)\s+(?:the\s+)?([A-Z][A-Za-z\-]+(?:\s+[A-Z][A-Za-z\-]+){{0,2}})\b",
        re.IGNORECASE,
    )
    # Pattern C: "<subj>'s <attr> is <TrueVal>"
    pat_c = re.compile(
        rf"\b{re.escape(subj)}(?:'s|’s)\s+{re.escape(attr)}(?:\s+[a-z]+){{0,2}}\s+(?:is|was)\s+(?:the\s+)?([A-Z][A-Za-z\-]+(?:\s+[A-Z][A-Za-z\-]+){{0,2}})\b",
        re.IGNORECASE,
    )

    found_val: Optional[str] = None
    for pat in (pat_a, pat_b, pat_c):
        hit = pat.search(ev)
        if hit:
            candidate = hit.group(1).strip(" ,.;:")
            if candidate and candidate[0].isupper() and candidate.lower() not in {"the", "a", "an", "it", "this", "that"}:
                found_val = candidate
                break

    if not found_val:
        return None

    c_low = claimed_val.lower()
    f_low = found_val.lower()
    if c_low == f_low or c_low in f_low or f_low in c_low:
        return DeterministicCheckResult(
            check_type="attribute_value",
            status="consistent",
            claim_value=f"{attr} of {subj} = {claimed_val}",
            evidence_value=found_val,
            explanation=f"Evidence directly confirms that the {attr} of {subj} is {found_val}.",
        )
    return DeterministicCheckResult(
        check_type="attribute_value",
        status="mismatch",
        claim_value=f"{attr} of {subj} = {claimed_val}",
        evidence_value=found_val,
        explanation=f"Attribute contradiction: evidence identifies '{found_val}' (not '{claimed_val}') as the {attr} of {subj}.",
    )


def has_effective_negation(text: str) -> bool:
    """Count negation markers mod 2 so simple double negatives ('did not fail to') resolve accurately."""
    words = re.findall(r"[a-z']+", (text or "").lower())
    neg_count = 0
    neg_words = {
        "not", "no", "never", "neither", "nor", "false", "incorrect", "inaccurate",
        "denied", "refutes", "refuted", "disproves", "disproved", "debunked",
        "untrue", "cannot", "unable", "wrong", "failed", "didn't", "doesn't",
        "isn't", "aren't", "wasn't", "weren't", "won't", "can't", "don't",
    }
    for w in words:
        if w in neg_words:
            neg_count += 1
    # Guard harmless idiom "not only"
    if re.search(r"\bnot\s+only\b", (text or "").lower()):
        neg_count = max(0, neg_count - 1)
    return (neg_count % 2) == 1


def run_deterministic_checks(claim_text: str, evidence_text: str) -> Tuple[List[DeterministicCheckResult], str, str]:
    """Run deterministic date, percentage, number, comparison, entity, attribute-value, and temporal checks."""
    checks: List[DeterministicCheckResult] = []
    num_status = "not_applicable"
    temp_status = "not_applicable"

    # 0. General-purpose attribute-value check (capitals, CEOs, currencies, etc.)
    attr_chk = detect_attribute_value_conflict(claim_text, evidence_text)
    if attr_chk is not None:
        checks.append(attr_chk)

    # 1. Entity matching check
    c_ents = extract_entities(claim_text)
    if c_ents:
        ev_lower = evidence_text.lower()
        hits = sorted(e for e in c_ents if e in ev_lower)
        misses = sorted(e for e in c_ents if e not in ev_lower)
        ratio = len(hits) / len(c_ents)
        checks.append(
            DeterministicCheckResult(
                check_type="entity",
                status="consistent" if ratio >= 0.7 else ("warning" if ratio >= 0.35 else "mismatch"),
                claim_value=", ".join(sorted(c_ents)[:6]),
                evidence_value=", ".join(hits[:6]) or "none matched",
                explanation=(
                    f"Matched {len(hits)}/{len(c_ents)} named entities in evidence."
                    + (f" Missing: {', '.join(misses[:4])}." if misses else "")
                ),
            )
        )

    # 2. Percentage checks
    c_pcts = extract_percentages(claim_text)
    e_pcts = extract_percentages(evidence_text)
    if c_pcts and e_pcts:
        mismatches = 0
        for cp in c_pcts[:3]:
            closest = min(e_pcts, key=lambda ep: abs(ep - cp))
            diff = abs(closest - cp)
            if diff <= 0.15:
                checks.append(
                    DeterministicCheckResult(
                        check_type="percentage",
                        status="consistent",
                        claim_value=f"{cp:g}%",
                        evidence_value=f"{closest:g}%",
                        explanation=f"Percentage matches evidence within rounding tolerance (Δ={diff:.2f}pp).",
                    )
                )
            elif diff <= 2.0:
                checks.append(
                    DeterministicCheckResult(
                        check_type="percentage",
                        status="warning",
                        claim_value=f"{cp:g}%",
                        evidence_value=f"{closest:g}%",
                        explanation=f"Percentage differs slightly from nearest evidence value ({closest:g}%, Δ={diff:.2f}pp).",
                    )
                )
            else:
                mismatches += 1
                checks.append(
                    DeterministicCheckResult(
                        check_type="percentage",
                        status="mismatch",
                        claim_value=f"{cp:g}%",
                        evidence_value=f"{closest:g}%",
                        explanation=f"Quantitative percentage discrepancy: claim states {cp:g}% vs evidence {closest:g}% (Δ={diff:.2f}pp).",
                    )
                )
        num_status = "mismatch" if mismatches > 0 else ("warning" if any(c.check_type == "percentage" and c.status == "warning" for c in checks) else "consistent")
    elif c_pcts and not e_pcts:
        num_status = "unverified"
        checks.append(
            DeterministicCheckResult(
                check_type="percentage",
                status="warning",
                claim_value=", ".join(f"{p:g}%" for p in c_pcts[:3]),
                evidence_value="no percentage found",
                explanation="Claim cites a percentage, but this evidence passage does not contain a percentage figure.",
            )
        )

    # 3. Scaled numerical quantity checks
    c_nums = extract_quantities(claim_text)
    e_nums = extract_quantities(evidence_text)
    if c_nums and e_nums:
        for c_val, c_lbl in c_nums[:3]:
            if c_val == 0:
                continue
            closest_val, closest_lbl = min(e_nums, key=lambda pair: abs(pair[0] - c_val) / max(c_val, 1.0))
            rel_diff = abs(closest_val - c_val) / max(abs(c_val), abs(closest_val), 1.0)
            if rel_diff <= 0.03:
                checks.append(
                    DeterministicCheckResult(
                        check_type="number",
                        status="consistent",
                        claim_value=c_lbl,
                        evidence_value=closest_lbl,
                        explanation=f"Numeric quantity '{c_lbl}' aligns with evidence '{closest_lbl}'.",
                    )
                )
                if num_status == "not_applicable":
                    num_status = "consistent"
            elif rel_diff <= 0.12:
                checks.append(
                    DeterministicCheckResult(
                        check_type="number",
                        status="warning",
                        claim_value=c_lbl,
                        evidence_value=closest_lbl,
                        explanation=f"Numeric value '{c_lbl}' is close to '{closest_lbl}' ({rel_diff*100:.1f}% difference).",
                    )
                )
                if num_status in {"not_applicable", "consistent"}:
                    num_status = "warning"
            else:
                checks.append(
                    DeterministicCheckResult(
                        check_type="number",
                        status="mismatch",
                        claim_value=c_lbl,
                        evidence_value=closest_lbl,
                        explanation=f"Numeric mismatch: claim reports '{c_lbl}' vs nearest evidence figure '{closest_lbl}' ({rel_diff*100:.1f}% difference).",
                    )
                )
                num_status = "mismatch"

    # 4. Directional comparison check
    c_toks = set(re.findall(r"[a-z]+", claim_text.lower()))
    e_toks = set(re.findall(r"[a-z]+", evidence_text.lower()))
    c_inc, c_dec = bool(c_toks & _INCREASE_WORDS), bool(c_toks & _DECREASE_WORDS)
    e_inc, e_dec = bool(e_toks & _INCREASE_WORDS), bool(e_toks & _DECREASE_WORDS)
    if (c_inc and not c_dec and e_dec and not e_inc) or (c_dec and not c_inc and e_inc and not e_dec):
        checks.append(
            DeterministicCheckResult(
                check_type="comparison",
                status="mismatch",
                claim_value="increase/higher" if c_inc else "decrease/lower",
                evidence_value="decrease/lower" if e_dec else "increase/higher",
                explanation="Directional contradiction detected between claim trend and evidence trend.",
            )
        )
        num_status = "mismatch"

    # 5. Date & Temporal consistency / staleness checks
    c_years = extract_years(claim_text)
    e_years = extract_years(evidence_text)
    current_year = datetime.now(timezone.utc).year
    if c_years and e_years:
        overlap = set(c_years) & set(e_years)
        if overlap:
            checks.append(
                DeterministicCheckResult(
                    check_type="date",
                    status="consistent",
                    claim_value=", ".join(map(str, c_years)),
                    evidence_value=", ".join(map(str, e_years)),
                    explanation=f"Year reference matches evidence ({', '.join(map(str, sorted(overlap)))}).",
                )
            )
            temp_status = "consistent"
        else:
            min_gap = min(abs(cy - ey) for cy in c_years for ey in e_years)
            checks.append(
                DeterministicCheckResult(
                    check_type="date",
                    status="mismatch" if min_gap >= 1 else "warning",
                    claim_value=", ".join(map(str, c_years)),
                    evidence_value=", ".join(map(str, e_years)),
                    explanation=f"Date discrepancy: claim references {c_years}, whereas evidence references {e_years}.",
                )
            )
            temp_status = "mismatch"
    elif _CURRENT_MARKERS.search(claim_text) and e_years and max(e_years) <= current_year - 3:
        checks.append(
            DeterministicCheckResult(
                check_type="temporal_staleness",
                status="warning",
                claim_value="present-tense/current claim",
                evidence_value=f"most recent year in evidence: {max(e_years)}",
                explanation=f"Claim asserts current state, while evidence dates to {max(e_years)} ({current_year - max(e_years)} years old).",
            )
        )
        temp_status = "potentially_outdated"

    return checks, num_status, temp_status
