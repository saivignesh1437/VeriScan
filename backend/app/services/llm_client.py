"""Optional Google Gemini client (google-genai) with retries, backoff, timeouts, and error classification."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

from app.config import Settings
from app.logging_config import redact_secrets

logger = logging.getLogger(__name__)


class LLMUnavailableError(Exception):
    """Raised when Gemini is unconfigured, rate-limited, or temporarily unavailable."""

    def __init__(self, message: str, status_code: Optional[int] = None, retryable: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


@dataclass
class GeminiHealth:
    configured: bool
    available: bool
    model: str
    detail: str


class GeminiClient:
    """Wrapper over google-genai with safe structured JSON parsing and exponential backoff."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = None

    @property
    def configured(self) -> bool:
        return self.settings.gemini_configured

    def _get_client(self):
        if self._client is not None:
            return self._client
        if not self.configured:
            raise LLMUnavailableError("GEMINI_API_KEY is not configured.", retryable=False)
        try:
            from google import genai

            self._client = genai.Client(api_key=self.settings.effective_gemini_key)
            return self._client
        except ImportError as exc:
            raise LLMUnavailableError("google-genai package is not installed.", retryable=False) from exc
        except Exception as exc:
            raise LLMUnavailableError(f"Failed to initialize Gemini client: {redact_secrets(str(exc))}", retryable=False) from exc

    def _extract_status_code(self, exc: Exception) -> Optional[int]:
        for attr in ("code", "status_code", "status"):
            val = getattr(exc, attr, None)
            if isinstance(val, int):
                return val
        msg = str(exc)
        match = re.search(r"\b(429|500|502|503|504|401|403|404)\b", msg)
        return int(match.group(1)) if match else None

    def _parse_json_response(self, text: str) -> Dict[str, Any]:
        if not text or not text.strip():
            raise LLMUnavailableError("Gemini returned an empty response.", retryable=False)
        raw = text.strip()
        # Strip accidental markdown code fences
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            # Attempt locating outermost JSON object
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(raw[start : end + 1])
                except json.JSONDecodeError:
                    raise LLMUnavailableError(f"Malformed JSON from Gemini: {exc}", retryable=False) from exc
            else:
                raise LLMUnavailableError(f"Malformed non-JSON response from Gemini: {exc}", retryable=False) from exc
        if not isinstance(parsed, dict):
            raise LLMUnavailableError("Gemini JSON response was not an object.", retryable=False)
        return parsed

    async def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str = "",
        model: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """Execute a structured JSON call with timeout, retries, and exponential backoff."""
        if not self.configured:
            raise LLMUnavailableError("GEMINI_API_KEY is not configured.", retryable=False)

        active_model = model or self.settings.gemini_model
        max_retries = self.settings.gemini_max_retries
        timeout = self.settings.gemini_timeout_seconds

        last_exc: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            try:
                client = self._get_client()
                from google.genai import types

                config = types.GenerateContentConfig(
                    temperature=temperature,
                    response_mime_type="application/json",
                    system_instruction=system_instruction or None,
                )

                def _call():
                    return client.models.generate_content(
                        model=active_model,
                        contents=prompt,
                        config=config,
                    )

                response = await asyncio.wait_for(asyncio.to_thread(_call), timeout=timeout)
                text = getattr(response, "text", "") or ""
                return self._parse_json_response(text)
            except asyncio.TimeoutError as exc:
                last_exc = LLMUnavailableError(f"Gemini request timed out after {timeout}s.", retryable=True)
                logger.warning("Gemini timeout (attempt %d/%d)", attempt + 1, max_retries + 1)
            except LLMUnavailableError as exc:
                last_exc = exc
                if not exc.retryable:
                    raise
            except Exception as exc:
                code = self._extract_status_code(exc)
                retryable = code in {429, 500, 502, 503, 504}
                safe_msg = redact_secrets(str(exc))[:300]
                last_exc = LLMUnavailableError(
                    f"Gemini API error (status={code or 'unknown'}): {safe_msg}",
                    status_code=code,
                    retryable=retryable,
                )
                logger.warning("Gemini error status=%s attempt=%d/%d: %s", code, attempt + 1, max_retries + 1, safe_msg)
                if not retryable:
                    raise last_exc from exc

            if attempt < max_retries:
                backoff = min(0.5 * (2 ** attempt), 4.0)
                await asyncio.sleep(backoff)

        assert last_exc is not None
        raise last_exc

    def status_summary(self) -> GeminiHealth:
        if not self.configured:
            return GeminiHealth(
                configured=False,
                available=False,
                model=self.settings.gemini_model,
                detail="No GEMINI_API_KEY configured. Running in local deterministic verification mode.",
            )
        return GeminiHealth(
            configured=True,
            available=True,
            model=self.settings.gemini_model,
            detail=f"API key detected for model '{self.settings.gemini_model}'. Live connectivity verified on request.",
        )
