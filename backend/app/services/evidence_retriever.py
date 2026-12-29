
"""Zero-key, free-access online evidence retrieval engine.

VeriScan v2.2:
- Multi-query claim verification.
- Parallel DuckDuckGo, Wikipedia and OpenAlex retrieval.
- Optional Tavily integration.
- TTL caching.
- Independent authority and relevance scores.
- Best-passage extraction.
- Explicit retrieval diagnostics.
- Public URL validation and prompt-injection detection.
"""

from __future__ import annotations

import asyncio
import html
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import httpx

from app.config import Settings
from app.logging_config import redact_secrets
from app.security import (
    detect_prompt_injection,
    sanitize_text,
    validate_public_url,
)
from app.services.embeddings import tokenize
from app.services.web_research import (
    WebResearchClient,
    WebResearchError,
    strip_html_to_text,
)

logger = logging.getLogger(__name__)

_UA = "VeriScan-FactChecker/2.2 (Independent Evidence Verification)"

_GOV_MARKERS = (
    ".gov", ".mil", "europa.eu", "who.int", "un.org",
    "oecd.org", "worldbank.org", "imf.org", "nasa.gov",
    "nist.gov", "cdc.gov", "nih.gov", "ipcc.ch",
    "iea.org", "parliament.", "abs.gov.au",
    "australia.gov.au",
)

_RESEARCH_MARKERS = (
    "doi.org", "arxiv.org", "pubmed", "ncbi.nlm.nih.gov",
    "nature.com", "science.org", "thelancet.com",
    "nejm.org", "ieee.org", "acm.org", "springer.com",
    "sciencedirect.com", "wiley.com", "cambridge.org",
    "oxfordacademic", ".edu",
)

_INSTITUTIONAL_MARKERS = (
    "wikipedia.org", "britannica.com", "iso.org",
    "w3.org", "ietf.org", "python.org", "mozilla.org",
    "github.com", "nationalgeographic.com",
    "smithsonianmag.com", "unesco.org",
)

_REPUTABLE_NEWS = (
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk",
    "theguardian.com", "nytimes.com", "economist.com",
    "ft.com", "npr.org", "pbs.org", "aljazeera.com",
    "abc.net.au", "cbc.ca",
)

_LOW_TRUST = (
    "reddit.com", "quora.com", "blogspot.com",
    "wordpress.com", "medium.com", "twitter.com",
    "x.com", "tiktok.com", "facebook.com",
    "pinterest.com", "instagram.com",
)

_COPULA_ATTR_RE = re.compile(
    r"^(?:the\s+)?"
    r"(?P<attr>[a-z][a-z\s\-]{2,40}?"
    r"\s+(?:of|for|in)\s+[a-z][a-z0-9\s\-]{1,40}?)"
    r"\s+(?:is|was|are|were)\s+"
    r"(?P<val>.+?)[.!?]?$",
    re.IGNORECASE,
)

_ENTITY_COPULA_RE = re.compile(
    r"^(?P<subj>[A-Z][A-Za-z0-9\-\s]{1,50}?)"
    r"\s+(?:is|was|are|were)\s+"
    r"(?:also\s+)?(?:the\s+)?(?P<pred>.+?)[.!?]?$"
)


@dataclass
class OnlineEvidenceItem:
    title: str
    url: str
    domain: str
    source_tier: str
    authority_score: float
    excerpt: str
    publication_date: Optional[str]
    retrieved_at: str
    retriever: str
    relevance_score: float = 0.0
    accessible: bool = True
    prompt_injection_flagged: bool = False
    evidence_type: str = "indirect"


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def classify_domain(url: str) -> Tuple[str, str, float]:
    """Return domain, source tier and authority score."""
    try:
        host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    except Exception:
        host = ""

    if not host:
        return "unknown", "web", 0.45

    if any(m in host for m in _GOV_MARKERS):
        return host, "official_gov", 0.95

    if any(m in host for m in _RESEARCH_MARKERS):
        return host, "research", 0.90

    if any(m in host for m in _INSTITUTIONAL_MARKERS):
        return host, "institutional", 0.78

    if any(m in host for m in _REPUTABLE_NEWS):
        return host, "reputable", 0.80

    if any(m in host for m in _LOW_TRUST):
        return host, "web", 0.32

    if host.endswith(".org"):
        return host, "institutional", 0.68

    return host, "web", 0.50


def _lexical_relevance(query: str, text: str) -> float:
    """Calculate topical overlap independently of source authority."""
    q_tokens = set(tokenize(query, remove_stopwords=True))

    if not q_tokens:
        return 0.0

    t_tokens = set(tokenize(text, remove_stopwords=True))

    overlap = len(q_tokens & t_tokens) / len(q_tokens)

    q_clean = " ".join(tokenize(query, remove_stopwords=True))
    t_clean = " ".join(tokenize(text, remove_stopwords=True))

    words = q_clean.split()

    bigrams = [
        f"{a} {b}"
        for a, b in zip(words, words[1:])
        if len(a) >= 3 and len(b) >= 3
    ]

    phrase_bonus = 0.0

    if bigrams:
        hits = sum(1 for phrase in bigrams if phrase in t_clean)
        phrase_bonus = 0.12 * hits / len(bigrams)

    return round(min(1.0, overlap + phrase_bonus), 3)


def _select_best_passage(
    claim: str,
    full_text: str,
    max_chars: int = 850,
) -> str:
    """Extract relevant sentences from a longer document."""

    if not full_text or len(full_text) <= max_chars:
        return full_text

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", full_text)
        if len(s.strip()) >= 12
    ]

    if len(sentences) <= 2:
        return full_text[:max_chars]

    anchors = set(tokenize(claim, remove_stopwords=True))

    match = _COPULA_ATTR_RE.match(claim.strip())

    if match:
        anchors = set(
            tokenize(match.group("attr"), remove_stopwords=True)
        )

    scored = []

    for index, sentence in enumerate(sentences):
        tokens = set(tokenize(sentence, remove_stopwords=True))

        if not tokens:
            continue

        overlap = len(anchors & tokens) / max(len(anchors), 1)

        position_bonus = 0.04 if index < 2 else 0.0

        scored.append(
            (overlap + position_bonus, index, sentence)
        )

    if not scored:
        return full_text[:max_chars]

    scored.sort(key=lambda item: (-item[0], item[1]))

    selected_indices = sorted(
        item[1] for item in scored[:3]
    )

    selected = " ".join(
        sentences[index] for index in selected_indices
    )

    return selected[:max_chars]


def build_search_queries(
    claim_text: str,
    question: str = "",
) -> List[str]:
    """Generate alternative queries for independent verification."""

    cleaned = sanitize_text(
        claim_text,
        max_length=400,
    ).strip()

    queries: List[str] = []

    def add(query: str) -> None:
        normalized = " ".join(query.split()).strip()

        if (
            normalized
            and len(normalized) >= 4
            and normalized.lower()
            not in {item.lower() for item in queries}
        ):
            queries.append(normalized)

    match = _COPULA_ATTR_RE.match(cleaned)

    if match:
        attribute = match.group("attr").strip()
        value_words = match.group("val").split()

        add(attribute)

        if value_words:
            add(f"{attribute} {value_words[0]}")

    stripped_numbers = re.sub(
        r"\b(?:1[5-9]\d{2}|20\d{2})\b|\b\d+(?:\.\d+)?%?",
        "",
        cleaned,
    )

    number_tokens = tokenize(
        stripped_numbers,
        remove_stopwords=True,
    )

    if stripped_numbers != cleaned and len(number_tokens) >= 2:
        add(" ".join(number_tokens[:8]))

    main_tokens = tokenize(
        cleaned,
        remove_stopwords=True,
    )

    if main_tokens:
        add(" ".join(main_tokens[:10]))

    if question and len(question.strip()) >= 8:
        question_tokens = tokenize(
            question,
            remove_stopwords=True,
        )

        if question_tokens:
            add(" ".join(question_tokens[:8]))

    return queries[:3]


def _reconstruct_openalex_abstract(
    inv_index: Optional[dict],
) -> str:
    if not isinstance(inv_index, dict) or not inv_index:
        return ""

    words: Dict[int, str] = {}

    for word, positions in inv_index.items():
        if isinstance(positions, list):
            for position in positions:
                if isinstance(position, int) and 0 <= position < 2000:
                    words[position] = word

    return " ".join(
        words[index] for index in sorted(words)
    )


def _extract_meta_date(raw_html: str) -> Optional[str]:
    patterns = [
        r'<meta[^>]+(?:property|name)=["\']'
        r'(?:article:published_time|datePublished|publication_date|'
        r'citation_publication_date|date|DC\.date\.issued)'
        r'["\'][^>]+content=["\']([^"\']{4,40})["\']',

        r'"datePublished"\s*:\s*'
        r'"([0-9]{4}-[0-9]{2}-[0-9]{2})',
    ]

    for pattern in patterns:
        match = re.search(
            pattern,
            raw_html,
            flags=re.IGNORECASE,
        )

        if match:
            raw = match.group(1).strip()

            if re.match(r"^\d{4}-\d{2}-\d{2}", raw):
                return raw[:10]

            return raw[:20]

    return None


def _unwrap_ddg_url(href: str) -> str:
    href = html.unescape(href.strip())

    if href.startswith("//"):
        href = "https:" + href

    if "duckduckgo.com/l/" in href:
        parsed = urlparse(href)
        values = parse_qs(parsed.query).get("uddg", [])

        if values:
            return unquote(values[0])

    return href


class _TTLCache:
    """Bounded in-memory cache with expiration."""

    def __init__(
        self,
        ttl_seconds: float = 300.0,
        max_entries: int = 180,
    ):
        self.ttl = ttl_seconds
        self.max_entries = max_entries

        self._store: Dict[
            str,
            Tuple[
                float,
                Tuple[
                    List[OnlineEvidenceItem],
                    List[str],
                ],
            ],
        ] = {}

    def get(self, key: str):
        entry = self._store.get(key)

        if not entry:
            return None

        timestamp, value = entry

        if time.monotonic() - timestamp > self.ttl:
            self._store.pop(key, None)
            return None

        return value

    def set(self, key: str, value) -> None:
        if len(self._store) >= self.max_entries:
            oldest = min(
                self._store,
                key=lambda item: self._store[item][0],
            )
            self._store.pop(oldest, None)

        self._store[key] = (time.monotonic(), value)


class OnlineEvidenceRetriever:
    """Retrieve online evidence from free and optional sources."""

    def __init__(
        self,
        settings: Settings,
        web_client: Optional[WebResearchClient] = None,
    ):
        self.settings = settings
        self.web_client = web_client or WebResearchClient(settings)

        self._cache = _TTLCache(
            ttl_seconds=300.0,
            max_entries=180,
        )

    def clear_cache(self) -> None:
        self._cache._store.clear()

    async def _search_wikipedia(
        self,
        client: httpx.AsyncClient,
        query: str,
        claim_text: str,
        limit: int = 3,
    ) -> List[OnlineEvidenceItem]:

        now = utc_iso()
        items: List[OnlineEvidenceItem] = []

        try:
            response = await client.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query[:220],
                    "srlimit": limit,
                    "format": "json",
                    "utf8": 1,
                },
                headers={"User-Agent": _UA},
            )

            if response.status_code != 200:
                logger.warning(
                    "Wikipedia search HTTP %s",
                    response.status_code,
                )
                return []

            hits = (
                response.json()
                .get("query", {})
                .get("search", [])
                or []
            )

            titles = [
                hit.get("title", "")
                for hit in hits
                if hit.get("title")
            ]

            if not titles:
                logger.info("Wikipedia returned no results for query")
                return []

            detail = await client.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "prop": "extracts|info|revisions",
                    "exintro": 1,
                    "explaintext": 1,
                    "exchars": 2200,
                    "inprop": "url",
                    "rvprop": "timestamp",
                    "titles": "|".join(titles[:limit]),
                    "format": "json",
                },
                headers={"User-Agent": _UA},
            )

            if detail.status_code != 200:
                logger.warning(
                    "Wikipedia detail HTTP %s",
                    detail.status_code,
                )
                return []

            pages = (
                detail.json()
                .get("query", {})
                .get("pages", {})
                or {}
            )

            for page in pages.values():
                if not isinstance(page, dict) or "missing" in page:
                    continue

                title = sanitize_text(
                    str(page.get("title", "")),
                    max_length=200,
                )

                extract = sanitize_text(
                    str(page.get("extract", "")),
                    max_length=2200,
                )

                url = str(page.get("fullurl", "")).strip()

                revisions = page.get("revisions") or []

                publication_date = (
                    str(revisions[0].get("timestamp", ""))[:10]
                    if revisions
                    and isinstance(revisions[0], dict)
                    else None
                )

                if not title or not extract or not url:
                    continue

                excerpt = _select_best_passage(
                    claim_text,
                    extract,
                    max_chars=900,
                )

                domain, tier, authority = classify_domain(url)

                relevance = max(
                    _lexical_relevance(
                        claim_text,
                        f"{title} {excerpt}",
                    ),
                    _lexical_relevance(
                        query,
                        f"{title} {excerpt}",
                    ),
                )

                if relevance < 0.22:
                    continue

                items.append(
                    OnlineEvidenceItem(
                        title=f"{title} — Wikipedia",
                        url=url,
                        domain=domain,
                        source_tier=tier,
                        authority_score=authority,
                        excerpt=excerpt,
                        publication_date=publication_date,
                        retrieved_at=now,
                        retriever="wikipedia",
                        relevance_score=relevance,
                        prompt_injection_flagged=(
                            detect_prompt_injection(excerpt)
                        ),
                        evidence_type=(
                            "direct"
                            if relevance >= 0.55
                            else "indirect"
                        ),
                    )
                )

        except Exception as exc:
            logger.warning(
                "Wikipedia retrieval failed: %s",
                redact_secrets(str(exc))[:200],
            )

        logger.info(
            "Wikipedia returned %d relevant items",
            len(items),
        )

        return items

    async def _search_openalex(
        self,
        client: httpx.AsyncClient,
        query: str,
        claim_text: str,
        limit: int = 2,
    ) -> List[OnlineEvidenceItem]:

        now = utc_iso()
        items: List[OnlineEvidenceItem] = []

        try:
            response = await client.get(
                "https://api.openalex.org/works",
                params={
                    "search": query[:200],
                    "per-page": limit,
                    "select": (
                        "display_name,publication_date,publication_year,"
                        "doi,primary_location,abstract_inverted_index"
                    ),
                },
                headers={"User-Agent": _UA},
            )

            if response.status_code != 200:
                logger.warning(
                    "OpenAlex HTTP %s",
                    response.status_code,
                )
                return []

            works = response.json().get("results", []) or []

            for work in works:
                title = sanitize_text(
                    str(work.get("display_name", "")),
                    max_length=240,
                )

                abstract = sanitize_text(
                    _reconstruct_openalex_abstract(
                        work.get("abstract_inverted_index")
                    ),
                    max_length=1500,
                )

                doi = work.get("doi")

                location = work.get("primary_location") or {}

                landing_url = (
                    location.get("landing_page_url") or ""
                ).strip()

                url = (doi or landing_url).strip()

                publication_date = (
                    work.get("publication_date")
                    or work.get("publication_year")
                )

                if (
                    not title
                    or not abstract
                    or not url.startswith("http")
                ):
                    continue

                excerpt = _select_best_passage(
                    claim_text,
                    abstract,
                    max_chars=850,
                )

                relevance = max(
                    _lexical_relevance(
                        claim_text,
                        f"{title} {excerpt}",
                    ),
                    _lexical_relevance(
                        query,
                        f"{title} {excerpt}",
                    ),
                )

                if relevance < 0.30:
                    continue

                domain, _, _ = classify_domain(url)

                items.append(
                    OnlineEvidenceItem(
                        title=title,
                        url=url,
                        domain=domain,
                        source_tier="research",
                        authority_score=0.90,
                        excerpt=excerpt,
                        publication_date=(
                            str(publication_date)[:10]
                            if publication_date
                            else None
                        ),
                        retrieved_at=now,
                        retriever="openalex",
                        relevance_score=relevance,
                        prompt_injection_flagged=(
                            detect_prompt_injection(excerpt)
                        ),
                        evidence_type=(
                            "direct"
                            if relevance >= 0.55
                            else "indirect"
                        ),
                    )
                )

        except Exception as exc:
            logger.warning(
                "OpenAlex retrieval failed: %s",
                redact_secrets(str(exc))[:200],
            )

        logger.info(
            "OpenAlex returned %d relevant items",
            len(items),
        )

        return items

    async def _search_duckduckgo(
        self,
        client: httpx.AsyncClient,
        query: str,
        claim_text: str,
        limit: int = 4,
    ) -> Tuple[List[OnlineEvidenceItem], bool]:
        """Return evidence items and whether DDG was blocked."""

        now = utc_iso()
        items: List[OnlineEvidenceItem] = []

        try:
            response = await client.post(
                "https://html.duckduckgo.com/html/",
                data={"q": query[:240]},
                headers={
                    "User-Agent": _UA,
                    "Content-Type": "application/x-www-form-urlencoded",
                },
            )

            if (
                response.status_code == 429
                or "anomaly-modal" in response.text[:3000].lower()
            ):
                logger.warning("DuckDuckGo rate-limited or blocked")
                return [], True

            if response.status_code != 200:
                logger.warning(
                    "DuckDuckGo HTTP %s",
                    response.status_code,
                )
                return [], False

            body = response.text

            # Parse result blocks rather than pairing independent
            # title and snippet lists by their indexes.
            result_blocks = re.findall(
                r'<div[^>]+class=["\'][^"\']*result[^"\']*["\']'
                r'[^>]*>(.*?)</div>\s*</div>',
                body,
                flags=re.IGNORECASE | re.DOTALL,
            )

            # Fallback for changed DuckDuckGo markup.
            if not result_blocks:
                result_blocks = re.findall(
                    r'(<div[^>]+class=["\'][^"\']*result[^"\']*["\']'
                    r'.*?)(?=<div[^>]+class=["\'][^"\']*result|$)',
                    body,
                    flags=re.IGNORECASE | re.DOTALL,
                )

            for block in result_blocks:
                link_match = re.search(
                    r'<a[^>]+class=["\'][^"\']*result__a[^"\']*'
                    r'["\'][^>]+href=["\']([^"\']+)["\'][^>]*>'
                    r'(.*?)</a>',
                    block,
                    flags=re.IGNORECASE | re.DOTALL,
                )

                if not link_match:
                    continue

                raw_href = link_match.group(1)

                url = _unwrap_ddg_url(raw_href)

                valid, reason = validate_public_url(url)

                if not valid:
                    logger.debug(
                        "Rejected DuckDuckGo URL: %s",
                        reason,
                    )
                    continue

                raw_title = link_match.group(2)

                title = sanitize_text(
                    html.unescape(
                        re.sub(r"<[^>]+>", "", raw_title)
                    ),
                    max_length=220,
                )

                snippet_match = re.search(
                    r'class=["\'][^"\']*result__snippet[^"\']*'
                    r'["\'][^>]*>(.*?)</(?:a|div|span)>',
                    block,
                    flags=re.IGNORECASE | re.DOTALL,
                )

                raw_snippet = (
                    snippet_match.group(1)
                    if snippet_match
                    else ""
                )

                snippet = sanitize_text(
                    html.unescape(
                        re.sub(r"<[^>]+>", "", raw_snippet)
                    ),
                    max_length=650,
                )

                if not title or not snippet:
                    continue

                domain, tier, authority = classify_domain(url)

                relevance = max(
                    _lexical_relevance(
                        claim_text,
                        f"{title} {snippet}",
                    ),
                    _lexical_relevance(
                        query,
                        f"{title} {snippet}",
                    ),
                )

                if relevance < 0.25:
                    continue

                items.append(
                    OnlineEvidenceItem(
                        title=title,
                        url=url,
                        domain=domain,
                        source_tier=tier,
                        authority_score=authority,
                        excerpt=snippet,
                        publication_date=None,
                        retrieved_at=now,
                        retriever="duckduckgo",
                        relevance_score=relevance,
                        prompt_injection_flagged=(
                            detect_prompt_injection(snippet)
                        ),
                        evidence_type=(
                            "direct"
                            if relevance >= 0.55
                            else "indirect"
                        ),
                    )
                )

                if len(items) >= limit:
                    break

        except Exception as exc:
            logger.warning(
                "DuckDuckGo retrieval failed: %s",
                redact_secrets(str(exc))[:200],
            )

        logger.info(
            "DuckDuckGo returned %d relevant items",
            len(items),
        )

        return items, False

    async def fetch_supplied_url(
        self,
        url: str,
    ) -> Optional[OnlineEvidenceItem]:

        now = utc_iso()

        valid, reason = validate_public_url(url)

        if not valid:
            logger.warning(
                "Rejected supplied URL: %s",
                reason,
            )
            return None

        try:
            async with httpx.AsyncClient(
                timeout=self.settings.url_check_timeout_seconds,
                follow_redirects=True,
                max_redirects=4,
            ) as client:

                response = await client.get(
                    url,
                    headers={"User-Agent": _UA},
                )

                if response.status_code >= 400:
                    logger.warning(
                        "Supplied URL returned HTTP %s",
                        response.status_code,
                    )
                    return None

                final_url = str(response.url)

                final_valid, reason = validate_public_url(
                    final_url
                )

                if not final_valid:
                    logger.warning(
                        "Rejected redirected URL: %s",
                        reason,
                    )
                    return None

                raw = response.text[:120_000]

                publication_date = _extract_meta_date(raw)

                title, text = strip_html_to_text(raw)

                if not text:
                    return None

                domain, tier, authority = classify_domain(
                    final_url
                )

                return OnlineEvidenceItem(
                    title=title or domain,
                    url=final_url,
                    domain=domain,
                    source_tier=tier,
                    authority_score=max(authority, 0.70),
                    excerpt=text[:1200],
                    publication_date=publication_date,
                    retrieved_at=now,
                    retriever="supplied_url",
                    relevance_score=0.75,
                    prompt_injection_flagged=(
                        detect_prompt_injection(text)
                    ),
                    evidence_type="direct",
                )

        except Exception as exc:
            logger.warning(
                "Supplied URL fetch failed: %s",
                redact_secrets(str(exc))[:200],
            )
            return None

    async def retrieve_for_claim(
        self,
        claim_text: str,
        *,
        question: str = "",
        max_sources: Optional[int] = None,
        supplied_urls: Optional[List[str]] = None,
    ) -> Tuple[List[OnlineEvidenceItem], List[str]]:
        """Retrieve, deduplicate and rank evidence for one claim."""

        cap = max_sources or self.settings.max_sources_per_claim

        if not self.settings.enable_online_search and not supplied_urls:
            return [], [
                "Online search is disabled in configuration."
            ]

        cache_key = (
            f"{claim_text.strip().lower()}|"
            f"{question.strip().lower()}|"
            f"{','.join(sorted(supplied_urls or []))}"
        )

        if not supplied_urls:
            cached = self._cache.get(cache_key)

            if cached is not None:
                logger.info("Evidence retrieval cache hit")
                return cached

        queries = build_search_queries(
            claim_text,
            question,
        )

        if not queries:
            queries = [claim_text[:160]]

        primary_query = queries[0]

        secondary_query = (
            queries[1]
            if len(queries) > 1
            else None
        )

        logger.info(
            "Evidence retrieval started. Queries: %s",
            queries,
        )

        notices: List[str] = []
        collected: List[OnlineEvidenceItem] = []

        if self.settings.enable_online_search:

            try:
                timeout = httpx.Timeout(
                    self.settings.online_search_timeout_seconds
                )

                async with httpx.AsyncClient(
                    timeout=timeout,
                    follow_redirects=True,
                    max_redirects=4,
                ) as client:

                    tasks = [
                        self._search_duckduckgo(
                            client,
                            primary_query,
                            claim_text,
                            limit=4,
                        ),
                        self._search_wikipedia(
                            client,
                            primary_query,
                            claim_text,
                            limit=3,
                        ),
                        self._search_openalex(
                            client,
                            primary_query,
                            claim_text,
                            limit=2,
                        ),
                    ]

                    if (
                        secondary_query
                        and secondary_query.lower()
                        != primary_query.lower()
                    ):
                        tasks.extend([
                            self._search_wikipedia(
                                client,
                                secondary_query,
                                claim_text,
                                limit=2,
                            ),
                            self._search_duckduckgo(
                                client,
                                secondary_query,
                                claim_text,
                                limit=3,
                            ),
                        ])

                    results = await asyncio.gather(
                        *tasks,
                        return_exceptions=True,
                    )

                    names = [
                        "DuckDuckGo primary",
                        "Wikipedia primary",
                        "OpenAlex",
                        "Wikipedia secondary",
                        "DuckDuckGo secondary",
                    ]

                    ddg_blocked = False

                    for index, result in enumerate(results):

                        name = (
                            names[index]
                            if index < len(names)
                            else f"Retriever {index + 1}"
                        )

                        if isinstance(result, BaseException):
                            message = redact_secrets(
                                str(result)
                            )[:200]

                            logger.warning(
                                "%s failed: %s",
                                name,
                                message,
                            )

                            notices.append(
                                f"{name} failed: {message}"
                            )
                            continue

                        if (
                            isinstance(result, tuple)
                            and len(result) == 2
                        ):
                            evidence, blocked = result
                            collected.extend(evidence)

                            if blocked:
                                ddg_blocked = True

                        elif isinstance(result, list):
                            collected.extend(result)

                    if ddg_blocked:
                        notices.append(
                            "DuckDuckGo was rate-limited or blocked."
                        )

            except Exception as exc:
                message = redact_secrets(str(exc))[:200]

                logger.error(
                    "Online retrieval client failed: %s",
                    message,
                )

                notices.append(
                    f"Online retrieval failed: {message}"
                )

            # Optional Tavily retrieval.
            if self.settings.tavily_configured:
                try:
                    tavily_hits = await self.web_client.search_tavily(
                        primary_query,
                        max_results=4,
                    )

                    now = utc_iso()

                    for hit in tavily_hits:
                        domain, tier, authority = classify_domain(
                            hit.url
                        )

                        relevance = round(
                            min(
                                1.0,
                                max(
                                    _lexical_relevance(
                                        claim_text,
                                        hit.content,
                                    ),
                                    hit.score,
                                ),
                            ),
                            3,
                        )

                        if relevance < 0.25:
                            continue

                        excerpt = _select_best_passage(
                            claim_text,
                            hit.content,
                            max_chars=850,
                        )

                        collected.append(
                            OnlineEvidenceItem(
                                title=hit.title,
                                url=hit.url,
                                domain=domain,
                                source_tier=tier,
                                authority_score=authority,
                                excerpt=excerpt,
                                publication_date=None,
                                retrieved_at=now,
                                retriever="tavily",
                                relevance_score=relevance,
                                prompt_injection_flagged=(
                                    hit.prompt_injection_flagged
                                ),
                                evidence_type=(
                                    "direct"
                                    if relevance >= 0.55
                                    else "indirect"
                                ),
                            )
                        )

                except Exception as exc:
                    message = redact_secrets(str(exc))[:200]

                    logger.warning(
                        "Tavily retrieval failed: %s",
                        message,
                    )

                    notices.append(
                        f"Tavily unavailable: {message}"
                    )

        # Fetch user-supplied URLs.
        if supplied_urls:

            urls = supplied_urls[:5]

            results = await asyncio.gather(
                *[
                    self.fetch_supplied_url(url)
                    for url in urls
                ],
                return_exceptions=True,
            )

            for url, result in zip(urls, results):

                if isinstance(result, OnlineEvidenceItem):

                    result.excerpt = _select_best_passage(
                        claim_text,
                        result.excerpt,
                        max_chars=900,
                    )

                    result.relevance_score = max(
                        0.30,
                        _lexical_relevance(
                            claim_text,
                            f"{result.title} {result.excerpt}",
                        ),
                    )

                    collected.append(result)

                else:
                    notices.append(
                        f"Could not access supplied source URL: {url}"
                    )

        # Deduplicate evidence.
        seen_urls = set()
        seen_titles = set()

        unique: List[OnlineEvidenceItem] = []

        for item in collected:

            normalized_url = item.url.rstrip("/").lower()

            normalized_title = " ".join(
                item.title.lower().split()[:8]
            )

            if (
                normalized_url in seen_urls
                or normalized_title in seen_titles
            ):
                continue

            seen_urls.add(normalized_url)
            seen_titles.add(normalized_title)

            unique.append(item)

        # Relevance dominates authority.
        unique.sort(
            key=lambda item: (
                0.72 * item.relevance_score
                + 0.28 * item.authority_score
            ),
            reverse=True,
        )

        result = (
            unique[:cap],
            notices,
        )

        logger.info(
            "Evidence retrieval completed: %d collected, %d unique, %d returned",
            len(collected),
            len(unique),
            len(result[0]),
        )

        if not unique and self.settings.enable_online_search:
            notices.append(
                "No relevant evidence was retrieved. "
                "Check provider HTTP status codes, network connectivity, "
                "search response parsing and relevance thresholds."
            )

        if not supplied_urls and unique:
            self._cache.set(cache_key, result)

        return result
