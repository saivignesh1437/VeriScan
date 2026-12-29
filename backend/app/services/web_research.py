"""Optional Tavily web research integration and SSRF-safe URL fetcher."""

from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass
from typing import List, Optional

import httpx

from app.config import Settings
from app.logging_config import redact_secrets
from app.security import detect_prompt_injection, sanitize_text, validate_public_url

logger = logging.getLogger(__name__)


class WebResearchError(Exception):
    """Raised when Tavily or URL retrieval fails."""


@dataclass
class WebResult:
    title: str
    url: str
    content: str
    score: float = 0.5
    prompt_injection_flagged: bool = False


@dataclass
class URLCheckResult:
    url: str
    accessible: bool
    blocked_security: bool
    http_status: Optional[int]
    title: Optional[str]
    content_excerpt: str
    note: str
    prompt_injection_flagged: bool = False


def strip_html_to_text(raw_html: str) -> tuple[Optional[str], str]:
    """Extract page title and readable body text from HTML safely without executing scripts."""
    title_match = re.search(r"<title[^>]*>(.*?)</title>", raw_html, flags=re.IGNORECASE | re.DOTALL)
    title = html.unescape(re.sub(r"\s+", " ", title_match.group(1))).strip() if title_match else None

    cleaned = re.sub(r"<(script|style|noscript|svg|header|footer|nav)[^>]*>.*?</\1>", " ", raw_html, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return (title[:200] if title else None), sanitize_text(cleaned, max_length=20_000)


class WebResearchClient:
    """Handles optional Tavily web search and safe HTTP fetching for citation auditing."""

    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def tavily_configured(self) -> bool:
        return self.settings.tavily_configured

    async def search_tavily(self, query: str, *, max_results: int = 5) -> List[WebResult]:
        if not self.tavily_configured:
            raise WebResearchError("TAVILY_API_KEY is not configured.")
        payload = {
            "api_key": self.settings.tavily_api_key.strip(),
            "query": query[:400],
            "max_results": max(1, min(max_results, 10)),
            "search_depth": "basic",
            "include_answer": False,
        }
        try:
            async with httpx.AsyncClient(timeout=self.settings.tavily_timeout_seconds) as client:
                resp = await client.post("https://api.tavily.com/search", json=payload)
                if resp.status_code == 429:
                    raise WebResearchError("Tavily rate limit reached (HTTP 429).")
                if resp.status_code in {401, 403}:
                    raise WebResearchError(f"Tavily authentication failed (HTTP {resp.status_code}).")
                if resp.status_code >= 500:
                    raise WebResearchError(f"Tavily service unavailable (HTTP {resp.status_code}).")
                resp.raise_for_status()
                data = resp.json()
        except WebResearchError:
            raise
        except Exception as exc:
            raise WebResearchError(f"Tavily request failed: {redact_secrets(str(exc))[:240]}") from exc

        results: List[WebResult] = []
        for item in data.get("results", []) or []:
            content = sanitize_text(str(item.get("content", "")), max_length=4000)
            url = str(item.get("url", "")).strip()
            title = sanitize_text(str(item.get("title", url or "Web Source")), max_length=240)
            if not content or not url:
                continue
            results.append(
                WebResult(
                    title=title,
                    url=url,
                    content=content,
                    score=float(item.get("score", 0.5) or 0.5),
                    prompt_injection_flagged=detect_prompt_injection(content),
                )
            )
        return results

    async def check_and_fetch_url(self, url: str) -> URLCheckResult:
        """Safely validate, check accessibility, and retrieve text content of a cited URL."""
        ok, reason = validate_public_url(url)
        if not ok:
            return URLCheckResult(
                url=url,
                accessible=False,
                blocked_security=True,
                http_status=None,
                title=None,
                content_excerpt="",
                note=f"Blocked by security policy: {reason}",
            )

        headers = {
            "User-Agent": "VeriScan-Auditor/1.0 (Evidence Verification Bot; +local)",
            "Accept": "text/html,text/plain,application/json;q=0.9,*/*;q=0.5",
        }
        try:
            async with httpx.AsyncClient(
                timeout=self.settings.url_check_timeout_seconds,
                follow_redirects=True,
                max_redirects=4,
            ) as client:
                resp = await client.get(url, headers=headers)
                # Verify final redirected URL is still public
                final_ok, final_reason = validate_public_url(str(resp.url))
                if not final_ok:
                    return URLCheckResult(
                        url=url,
                        accessible=False,
                        blocked_security=True,
                        http_status=resp.status_code,
                        title=None,
                        content_excerpt="",
                        note=f"Redirect blocked by security policy: {final_reason}",
                    )
                if resp.status_code >= 400:
                    return URLCheckResult(
                        url=url,
                        accessible=False,
                        blocked_security=False,
                        http_status=resp.status_code,
                        title=None,
                        content_excerpt="",
                        note=f"HTTP {resp.status_code} returned when accessing cited source.",
                    )
                ctype = (resp.headers.get("content-type") or "").lower()
                raw_text = resp.text[:120_000]
                if "html" in ctype or "<html" in raw_text[:400].lower():
                    title, extracted = strip_html_to_text(raw_text)
                else:
                    title, extracted = None, sanitize_text(raw_text, max_length=20_000)

                return URLCheckResult(
                    url=url,
                    accessible=True,
                    blocked_security=False,
                    http_status=resp.status_code,
                    title=title,
                    content_excerpt=extracted,
                    note="Accessible and content retrieved.",
                    prompt_injection_flagged=detect_prompt_injection(extracted),
                )
        except httpx.TimeoutException:
            return URLCheckResult(
                url=url,
                accessible=False,
                blocked_security=False,
                http_status=None,
                title=None,
                content_excerpt="",
                note="Request timed out while attempting to reach the URL.",
            )
        except httpx.ConnectError as exc:
            return URLCheckResult(
                url=url,
                accessible=False,
                blocked_security=False,
                http_status=None,
                title=None,
                content_excerpt="",
                note=f"Connection failed (DNS/network unavailable): {redact_secrets(str(exc))[:140]}",
            )
        except Exception as exc:
            return URLCheckResult(
                url=url,
                accessible=False,
                blocked_security=False,
                http_status=None,
                title=None,
                content_excerpt="",
                note=f"Unable to fetch URL: {redact_secrets(str(exc))[:140]}",
            )
