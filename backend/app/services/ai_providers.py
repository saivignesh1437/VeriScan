"""Provider-independent AI layer supporting Google Gemini (primary) and Groq (alternative)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.config import GEMINI_MODELS, GROQ_MODELS, Settings
from app.logging_config import redact_secrets

logger = logging.getLogger(__name__)


class AIProviderError(Exception):
    """Normalized exception across Gemini and Groq providers."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        error_code: str = "provider_error",
        status_code: Optional[int] = None,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.provider = provider
        self.error_code = error_code  # not_configured | invalid_key | rate_limit | timeout | network_error | model_not_found | malformed_response | server_error
        self.status_code = status_code
        self.retryable = retryable


@dataclass
class ProviderStatus:
    provider: str
    display_name: str
    configured: bool
    model: str
    available_models: List[str]
    quota_note: str
    detail: str
    env_var: str


@dataclass
class ConnectionTestResult:
    ok: bool
    provider: str
    model: str
    latency_ms: Optional[int]
    error_code: Optional[str]
    message: str
    quota_note: str


def parse_json_object(raw_text: str, provider_name: str) -> Dict[str, Any]:
    """Safely parse a JSON object from LLM text, stripping optional markdown fences."""
    if not raw_text or not raw_text.strip():
        raise AIProviderError(
            f"{provider_name} returned an empty response.",
            provider=provider_name,
            error_code="malformed_response",
        )
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
            except json.JSONDecodeError as inner:
                raise AIProviderError(
                    f"{provider_name} returned malformed JSON: {inner}",
                    provider=provider_name,
                    error_code="malformed_response",
                ) from inner
        else:
            raise AIProviderError(
                f"{provider_name} returned non-JSON output: {exc}",
                provider=provider_name,
                error_code="malformed_response",
            ) from exc
    if not isinstance(parsed, dict):
        raise AIProviderError(
            f"{provider_name} returned JSON that was not an object.",
            provider=provider_name,
            error_code="malformed_response",
        )
    return parsed


def classify_http_error(status_code: Optional[int], message: str) -> Tuple[str, bool, str]:
    """Map HTTP status codes / exception text into clear error code, retryable flag, and friendly hint."""
    low = (message or "").lower()
    if status_code == 429 or "rate limit" in low or "quota" in low or "resource_exhausted" in low:
        return "rate_limit", True, "Rate limit or free-tier quota exceeded (HTTP 429). Wait briefly or switch provider."
    if status_code in {401, 403} or "api key not valid" in low or "invalid api key" in low or "unauthorized" in low:
        return "invalid_key", False, f"API key rejected (HTTP {status_code or 401}). Check your key in .env and restart."
    if status_code == 404 or "not found" in low and "model" in low:
        return "model_not_found", False, f"Model unavailable or deprecated (HTTP {status_code or 404}). Pick another model in Settings."
    if status_code in {500, 502, 503, 504}:
        return "server_error", True, f"Provider service temporarily unavailable (HTTP {status_code})."
    return "server_error", False, redact_secrets(message)[:240]


class BaseAIProvider(ABC):
    name: str
    display_name: str
    env_var: str
    quota_note: str

    @property
    @abstractmethod
    def configured(self) -> bool:
        ...

    @property
    @abstractmethod
    def default_model(self) -> str:
        ...

    @property
    @abstractmethod
    def available_models(self) -> List[str]:
        ...

    @abstractmethod
    async def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str = "",
        model: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        ...

    def status(self, active_model: Optional[str] = None) -> ProviderStatus:
        mdl = active_model or self.default_model
        if self.configured:
            detail = f"API key configured in backend .env for '{mdl}'. Use Test Connection to verify live access."
        else:
            detail = f"{self.env_var} is not set in backend .env."
        return ProviderStatus(
            provider=self.name,
            display_name=self.display_name,
            configured=self.configured,
            model=mdl,
            available_models=self.available_models,
            quota_note=self.quota_note,
            detail=detail,
            env_var=self.env_var,
        )

    async def test_connection(self, model: Optional[str] = None) -> ConnectionTestResult:
        mdl = model or self.default_model
        if not self.configured:
            return ConnectionTestResult(
                ok=False,
                provider=self.name,
                model=mdl,
                latency_ms=None,
                error_code="not_configured",
                message=f"{self.env_var} is not configured. Add it to your .env file and restart VeriScan.",
                quota_note=self.quota_note,
            )
        t0 = time.perf_counter()
        try:
            res = await self.generate_json(
                'Respond strictly with JSON: {"ok": true, "provider": "' + self.name + '"}',
                system_instruction="Return only valid JSON confirming connectivity.",
                model=mdl,
                temperature=0.0,
            )
            ms = int((time.perf_counter() - t0) * 1000)
            if isinstance(res, dict) and res.get("ok") is True:
                return ConnectionTestResult(
                    ok=True,
                    provider=self.name,
                    model=mdl,
                    latency_ms=ms,
                    error_code=None,
                    message=f"Connected to {self.display_name} ({mdl}) in {ms} ms.",
                    quota_note=self.quota_note,
                )
            return ConnectionTestResult(
                ok=False,
                provider=self.name,
                model=mdl,
                latency_ms=ms,
                error_code="malformed_response",
                message=f"{self.display_name} responded, but did not return expected confirmation JSON.",
                quota_note=self.quota_note,
            )
        except AIProviderError as exc:
            ms = int((time.perf_counter() - t0) * 1000)
            return ConnectionTestResult(
                ok=False,
                provider=self.name,
                model=mdl,
                latency_ms=ms,
                error_code=exc.error_code,
                message=str(exc),
                quota_note=self.quota_note,
            )


class GeminiProvider(BaseAIProvider):
    name = "gemini"
    display_name = "Google Gemini"
    env_var = "GEMINI_API_KEY"
    quota_note = "Free tier via Google AI Studio (~10–15 RPM, ~250K TPM, ~500–1,000 RPD per project; exact limits vary by model)."

    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = None

    @property
    def configured(self) -> bool:
        return self.settings.gemini_configured

    @property
    def default_model(self) -> str:
        return self.settings.gemini_model

    @property
    def available_models(self) -> List[str]:
        return GEMINI_MODELS

    def _get_client(self):
        if self._client is not None:
            return self._client
        if not self.configured:
            raise AIProviderError("GEMINI_API_KEY is not configured.", provider=self.name, error_code="not_configured")
        try:
            from google import genai

            self._client = genai.Client(api_key=self.settings.effective_gemini_key)
            return self._client
        except ImportError as exc:
            raise AIProviderError("google-genai package is not installed.", provider=self.name, error_code="not_configured") from exc
        except Exception as exc:
            raise AIProviderError(
                f"Failed to initialize Gemini client: {redact_secrets(str(exc))[:200]}",
                provider=self.name,
                error_code="invalid_key",
            ) from exc

    def _extract_code(self, exc: Exception) -> Optional[int]:
        for attr in ("code", "status_code", "status"):
            val = getattr(exc, attr, None)
            if isinstance(val, int):
                return val
        m = re.search(r"\b(400|401|403|404|429|500|502|503|504)\b", str(exc))
        return int(m.group(1)) if m else None

    async def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str = "",
        model: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        if not self.configured:
            raise AIProviderError("GEMINI_API_KEY is not configured.", provider=self.name, error_code="not_configured")

        active_model = model or self.settings.gemini_model
        max_retries = self.settings.gemini_max_retries
        timeout = self.settings.gemini_timeout_seconds
        last_err: Optional[AIProviderError] = None

        for attempt in range(max_retries + 1):
            try:
                client = self._get_client()
                from google.genai import types

                cfg = types.GenerateContentConfig(
                    temperature=temperature,
                    response_mime_type="application/json",
                    system_instruction=system_instruction or None,
                )

                def _call():
                    return client.models.generate_content(model=active_model, contents=prompt, config=cfg)

                response = await asyncio.wait_for(asyncio.to_thread(_call), timeout=timeout)
                text = getattr(response, "text", "") or ""
                return parse_json_object(text, "gemini")
            except asyncio.TimeoutError:
                last_err = AIProviderError(
                    f"Gemini request timed out after {timeout:.0f}s.",
                    provider=self.name,
                    error_code="timeout",
                    retryable=True,
                )
            except AIProviderError as exc:
                last_err = exc
                if not exc.retryable:
                    raise
            except (ConnectionError, OSError) as exc:
                last_err = AIProviderError(
                    f"Network error contacting Gemini: {redact_secrets(str(exc))[:180]}",
                    provider=self.name,
                    error_code="network_error",
                    retryable=True,
                )
            except Exception as exc:
                status = self._extract_code(exc)
                err_code, retryable, hint = classify_http_error(status, str(exc))
                last_err = AIProviderError(hint, provider=self.name, error_code=err_code, status_code=status, retryable=retryable)
                logger.warning("Gemini error code=%s status=%s attempt=%d/%d", err_code, status, attempt + 1, max_retries + 1)
                if not retryable:
                    raise last_err from exc

            if attempt < max_retries:
                await asyncio.sleep(min(0.6 * (2 ** attempt), 4.0))

        assert last_err is not None
        raise last_err


class GroqProvider(BaseAIProvider):
    name = "groq"
    display_name = "Groq"
    env_var = "GROQ_API_KEY"
    quota_note = "Free tier via Groq Console (~10 RPM, ~100 RPD, ~8K TPM, ~200K TPD per organization; no credit card required)."
    endpoint = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def configured(self) -> bool:
        return self.settings.groq_configured

    @property
    def default_model(self) -> str:
        return self.settings.groq_model

    @property
    def available_models(self) -> List[str]:
        return GROQ_MODELS

    async def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str = "",
        model: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        if not self.configured:
            raise AIProviderError("GROQ_API_KEY is not configured.", provider=self.name, error_code="not_configured")

        active_model = model or self.settings.groq_model
        max_retries = self.settings.groq_max_retries
        timeout = self.settings.groq_timeout_seconds
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": active_model,
            "messages": messages,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {self.settings.effective_groq_key}",
            "Content-Type": "application/json",
        }

        last_err: Optional[AIProviderError] = None
        for attempt in range(max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    resp = await client.post(self.endpoint, json=payload, headers=headers)
                if resp.status_code >= 400:
                    body_msg = ""
                    try:
                        body_msg = str(resp.json().get("error", {}).get("message", resp.text))
                    except Exception:
                        body_msg = resp.text
                    err_code, retryable, hint = classify_http_error(resp.status_code, body_msg)
                    last_err = AIProviderError(
                        hint,
                        provider=self.name,
                        error_code=err_code,
                        status_code=resp.status_code,
                        retryable=retryable,
                    )
                    logger.warning("Groq error code=%s status=%s attempt=%d/%d", err_code, resp.status_code, attempt + 1, max_retries + 1)
                    if not retryable:
                        raise last_err
                else:
                    data = resp.json()
                    content = (
                        data.get("choices", [{}])[0]
                        .get("message", {})
                        .get("content", "")
                    )
                    return parse_json_object(str(content), "groq")
            except httpx.TimeoutException:
                last_err = AIProviderError(
                    f"Groq request timed out after {timeout:.0f}s.",
                    provider=self.name,
                    error_code="timeout",
                    retryable=True,
                )
            except httpx.ConnectError as exc:
                last_err = AIProviderError(
                    f"Network error contacting Groq: {redact_secrets(str(exc))[:180]}",
                    provider=self.name,
                    error_code="network_error",
                    retryable=True,
                )
            except AIProviderError as exc:
                last_err = exc
                if not exc.retryable:
                    raise
            except (KeyError, ValueError, TypeError) as exc:
                raise AIProviderError(
                    f"Malformed response from Groq API: {exc}",
                    provider=self.name,
                    error_code="malformed_response",
                ) from exc

            if attempt < max_retries:
                await asyncio.sleep(min(0.6 * (2 ** attempt), 4.0))

        assert last_err is not None
        raise last_err


class AIProviderManager:
    """Coordinates Gemini (primary) and Groq (alternative) providers cleanly."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.gemini = GeminiProvider(settings)
        self.groq = GroqProvider(settings)
        self._providers: Dict[str, BaseAIProvider] = {
            "gemini": self.gemini,
            "groq": self.groq,
        }

    def get(self, name: str) -> BaseAIProvider:
        key = (name or "gemini").strip().lower()
        return self._providers.get(key, self.gemini)

    def get_active_pair(self, preferred_provider: Optional[str] = None) -> List[BaseAIProvider]:
        primary = self.get(preferred_provider or self.settings.ai_provider)
        secondary = self.groq if primary.name == "gemini" else self.gemini
        return [primary, secondary]

    def all_statuses(self, gemini_model: Optional[str] = None, groq_model: Optional[str] = None) -> Dict[str, ProviderStatus]:
        return {
            "gemini": self.gemini.status(gemini_model),
            "groq": self.groq.status(groq_model),
        }
