"""Citation Intelligence: extraction, accessibility checking, claim matching, and fabrication risk detection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from app.db.repository import new_id, utc_now_iso
from app.models.schemas import CitationOut, CitationStatus, ClaimOut
from app.services.embeddings import tokenize
from app.services.web_research import URLCheckResult, WebResearchClient

_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)
_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Z0-9]+)\b", re.IGNORECASE)
_BRACKET_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_AUTHOR_YEAR_RE = re.compile(r"\(([A-Z][A-Za-z\-]+(?:\s+et\s+al\.)?(?:\s*(?:&|and)\s*[A-Z][A-Za-z\-]+)?,\s*(?:19|20)\d{2}[a-z]?)\)")
_DOC_REF_RE = re.compile(r"\b(?:according to|source:|per|from|see)\s+([A-Z][A-Za-z0-9_\-\s]{2,50}\.(?:pdf|txt|md))\b", re.IGNORECASE)

_SUSPICIOUS_URL_TOKENS = (
    "example.com", "example.org", "fake-source", "placeholder", "yoursite.com",
    "localhost", "127.0.0.1", "xxx", "lorem", "dummy-report", "nonexistent",
)


@dataclass
class RawCitation:
    raw_text: str
    citation_type: str
    url: Optional[str] = None


def extract_citations(ai_answer: str, explicit_urls: Optional[List[str]] = None) -> List[RawCitation]:
    """Extract URLs, DOIs, author-year citations, inline brackets, and local document references."""
    found: List[RawCitation] = []
    seen = set()

    def _add(raw_text: str, ctype: str, url: Optional[str] = None) -> None:
        cleaned = raw_text.strip().rstrip(".,;:")
        key = (url or cleaned).lower()
        if not cleaned or key in seen:
            return
        seen.add(key)
        found.append(RawCitation(raw_text=cleaned, citation_type=ctype, url=url))

    # 1. Explicit user-supplied source URLs
    for u in explicit_urls or []:
        if u.strip():
            clean_u = u.strip().rstrip(".,;:")
            _add(clean_u, "url", clean_u)

    # 2. Inline URLs inside AI answer
    for m in _URL_RE.findall(ai_answer or ""):
        clean_u = m.rstrip(".,;:)")
        _add(clean_u, "url", clean_u)

    # 3. DOIs
    for m in _DOI_RE.findall(ai_answer or ""):
        doi = m.rstrip(".,;:")
        _add(f"DOI: {doi}", "doi", f"https://doi.org/{doi}")

    # 4. Author-year references like (Smith et al., 2024)
    for m in _AUTHOR_YEAR_RE.findall(ai_answer or ""):
        _add(f"({m})", "author_year", None)

    # 5. Document references like "according to report.pdf"
    for m in _DOC_REF_RE.findall(ai_answer or ""):
        _add(m.strip(), "document_ref", None)

    # 6. Inline numeric brackets like [1] only when not already flooded
    bracket_nums = sorted({n.strip() for grp in _BRACKET_RE.findall(ai_answer or "") for n in grp.split(",")})
    if bracket_nums and len(bracket_nums) <= 15:
        for num in bracket_nums:
            _add(f"[{num}]", "inline_bracket", None)

    return found[:30]


def _match_claims(citation: RawCitation, claims: List[ClaimOut], fetched_text: str = "") -> Tuple[List[str], float]:
    """Match a citation to the most relevant claims using literal presence and content overlap."""
    matched: List[str] = []
    best_rel = 0.0
    cit_toks = set(tokenize(citation.raw_text + " " + fetched_text[:1500], remove_stopwords=True))

    for claim in claims:
        # Direct mention in claim original text
        if citation.raw_text.lower() in claim.original_text.lower() or (
            citation.url and citation.url.lower() in claim.original_text.lower()
        ):
            matched.append(claim.id)
            best_rel = max(best_rel, 0.75)
            continue
        if fetched_text:
            c_toks = set(tokenize(claim.normalized_text, remove_stopwords=True))
            if c_toks:
                ov = len(c_toks & cit_toks) / len(c_toks)
                if ov >= 0.35:
                    matched.append(claim.id)
                    best_rel = max(best_rel, ov)
    return matched[:6], round(min(1.0, best_rel), 4)


def _looks_fabricated_url(url: str) -> bool:
    low = url.lower()
    if any(tok in low for tok in _SUSPICIOUS_URL_TOKENS):
        return True
    # Detect repetitive placeholder path patterns like /2099/fake-study or /12345678
    if re.search(r"/(?:20[4-9]\d|21\d{2})/", low):
        return True
    return False


async def audit_citations(
    investigation_id: str,
    ai_answer: str,
    claims: List[ClaimOut],
    explicit_urls: List[str],
    web_client: WebResearchClient,
    *,
    indexed_doc_names: Optional[List[str]] = None,
    enable_url_checks: bool = True,
) -> Tuple[List[CitationOut], Dict[str, URLCheckResult]]:
    """Audit all extracted and user-supplied citations carefully without conflating unreachable with fabricated."""
    raw_citations = extract_citations(ai_answer, explicit_urls)
    results: List[CitationOut] = []
    fetched_pages: Dict[str, URLCheckResult] = {}
    doc_name_map = {n.lower(): n for n in (indexed_doc_names or [])}
    now = utc_now_iso()

    for raw in raw_citations:
        if raw.citation_type in {"url", "doi"} and raw.url:
            if _looks_fabricated_url(raw.url):
                matched_ids, rel = _match_claims(raw, claims)
                results.append(
                    CitationOut(
                        id=new_id("cit"),
                        investigation_id=investigation_id,
                        raw_text=raw.raw_text,
                        citation_type=raw.citation_type,
                        url=raw.url,
                        status=CitationStatus.SUSPECTED_FABRICATED,
                        http_status=None,
                        accessibility_note="URL matches placeholder or implausible future-dated citation patterns.",
                        relevance_score=rel,
                        support_assessment="suspicious_placeholder",
                        matched_claim_ids=matched_ids,
                        explanation="Citation contains placeholder/synthetic URL indicators rather than a verifiable source.",
                        checked_at=now,
                    )
                )
                continue

            if not enable_url_checks:
                matched_ids, rel = _match_claims(raw, claims)
                results.append(
                    CitationOut(
                        id=new_id("cit"),
                        investigation_id=investigation_id,
                        raw_text=raw.raw_text,
                        citation_type=raw.citation_type,
                        url=raw.url,
                        status=CitationStatus.UNCHECKED,
                        accessibility_note="Live URL verification is disabled in Settings.",
                        relevance_score=rel,
                        support_assessment="unchecked",
                        matched_claim_ids=matched_ids,
                        explanation="Skipped live HTTP check because external URL checks are turned off.",
                        checked_at=now,
                    )
                )
                continue

            check = await web_client.check_and_fetch_url(raw.url)
            if check.blocked_security:
                matched_ids, rel = _match_claims(raw, claims)
                results.append(
                    CitationOut(
                        id=new_id("cit"),
                        investigation_id=investigation_id,
                        raw_text=raw.raw_text,
                        citation_type=raw.citation_type,
                        url=raw.url,
                        status=CitationStatus.BLOCKED_SECURITY,
                        accessibility_note=check.note,
                        relevance_score=rel,
                        support_assessment="blocked_security",
                        matched_claim_ids=matched_ids,
                        explanation=check.note,
                        checked_at=now,
                    )
                )
                continue

            if not check.accessible:
                matched_ids, rel = _match_claims(raw, claims)
                # Crucial: Distinguish inaccessible (offline/paywall/timeout/403) from fabricated!
                if check.http_status == 404:
                    status = CitationStatus.INACCESSIBLE
                    exp = (
                        "HTTP 404 Not Found. This link may be broken, moved, or fabricated; "
                        "HTTP 404 alone does not prove fabrication without checking archives."
                    )
                else:
                    status = CitationStatus.INACCESSIBLE
                    exp = (
                        f"Source could not be retrieved ({check.note}). "
                        "Inaccessible does NOT mean fabricated — it may be offline, rate-limited, or paywalled."
                    )
                results.append(
                    CitationOut(
                        id=new_id("cit"),
                        investigation_id=investigation_id,
                        raw_text=raw.raw_text,
                        citation_type=raw.citation_type,
                        url=raw.url,
                        status=status,
                        http_status=check.http_status,
                        accessibility_note=check.note,
                        relevance_score=rel,
                        support_assessment="unreachable",
                        matched_claim_ids=matched_ids,
                        explanation=exp,
                        checked_at=now,
                    )
                )
                continue

            fetched_pages[raw.url] = check
            matched_ids, rel = _match_claims(raw, claims, check.content_excerpt)
            if rel >= 0.45:
                status = CitationStatus.VERIFIED_SUPPORTING
                support = "likely_relevant_supporting"
                exp = f"URL accessible (HTTP {check.http_status}) and content shows {rel*100:.0f}% term relevance to matched claim(s)."
            else:
                status = CitationStatus.ACCESSIBLE_NOT_SUPPORTING
                support = "accessible_low_support"
                exp = f"URL accessible (HTTP {check.http_status}), but retrieved text shows low alignment ({rel*100:.0f}%) with audited claims."

            results.append(
                CitationOut(
                    id=new_id("cit"),
                    investigation_id=investigation_id,
                    raw_text=raw.raw_text,
                    citation_type=raw.citation_type,
                    url=raw.url,
                    status=status,
                    http_status=check.http_status,
                    accessibility_note=check.note,
                    fetched_title=check.title,
                    relevance_score=rel,
                    support_assessment=support,
                    matched_claim_ids=matched_ids,
                    explanation=exp,
                    checked_at=now,
                )
            )
        elif raw.citation_type == "document_ref":
            matched_doc = doc_name_map.get(raw.raw_text.lower())
            matched_ids, rel = _match_claims(raw, claims)
            if matched_doc:
                results.append(
                    CitationOut(
                        id=new_id("cit"),
                        investigation_id=investigation_id,
                        raw_text=raw.raw_text,
                        citation_type="document_ref",
                        status=CitationStatus.LOCAL_REFERENCE,
                        accessibility_note=f"Matched indexed local document '{matched_doc}'.",
                        relevance_score=max(rel, 0.7),
                        support_assessment="matched_local_document",
                        matched_claim_ids=matched_ids,
                        explanation="Referenced filename exists in your indexed Document Library.",
                        checked_at=now,
                    )
                )
            else:
                results.append(
                    CitationOut(
                        id=new_id("cit"),
                        investigation_id=investigation_id,
                        raw_text=raw.raw_text,
                        citation_type="document_ref",
                        status=CitationStatus.UNCHECKED,
                        accessibility_note="Referenced document is not uploaded to the local library.",
                        relevance_score=rel,
                        support_assessment="missing_local_document",
                        matched_claim_ids=matched_ids,
                        explanation="Upload this document to verify claims against its text.",
                        checked_at=now,
                    )
                )
        else:
            # Inline bracket [1] or author-year (Smith, 2024) without resolvable URL
            matched_ids, rel = _match_claims(raw, claims)
            results.append(
                CitationOut(
                    id=new_id("cit"),
                    investigation_id=investigation_id,
                    raw_text=raw.raw_text,
                    citation_type=raw.citation_type,
                    status=CitationStatus.UNCHECKED,
                    accessibility_note="No resolvable URL provided for this citation marker.",
                    relevance_score=rel,
                    support_assessment="unverified_reference_marker",
                    matched_claim_ids=matched_ids,
                    explanation="Unlinked inline citation marker; cannot automatically confirm without a matching URL or uploaded PDF.",
                    checked_at=now,
                )
            )

    return results, fetched_pages
