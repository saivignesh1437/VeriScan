"""Security utilities: sanitization, path traversal checks, SSRF guards, prompt-injection defense."""

from __future__ import annotations

import ipaddress
import re
import socket
from pathlib import Path
from typing import Tuple
from urllib.parse import urlparse

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?|rules?)", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|system|developer)\s+(instructions?|prompts?)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a|an|in)\s+", re.IGNORECASE),
    re.compile(r"system\s*prompt\s*[:=]", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(system|assistant|tool_call|function_call)\s*>", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(api\s*key|secret|system\s*prompt)", re.IGNORECASE),
    re.compile(r"mark\s+(every|all)\s+claims?\s+as\s+supported", re.IGNORECASE),
]


def sanitize_text(text: str, max_length: int = 200_000) -> str:
    """Strip unsafe control characters and cap length while preserving formatting."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    return cleaned[:max_length].strip()


def sanitize_filename(filename: str) -> str:
    """Return a safe single-segment filename preventing path traversal."""
    if not filename:
        return "document.txt"
    # Strip any directory separators from Windows/POSIX
    base = filename.replace("\\", "/").split("/")[-1]
    base = re.sub(r"[^A-Za-z0-9._\-\s()]", "_", base).strip()
    base = base.strip(".")
    if not base:
        base = "document.txt"
    if len(base) > 120:
        stem = Path(base).stem[:90]
        ext = Path(base).suffix[:12]
        base = f"{stem}{ext}"
    return base


def validate_upload_extension(filename: str) -> Tuple[bool, str]:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported file type '{ext or 'none'}'. Allowed: PDF, TXT, MD."
    return True, ext


def ensure_within_directory(base_dir: Path, target_path: Path) -> Path:
    """Prevent path traversal outside base_dir."""
    base_resolved = base_dir.resolve()
    target_resolved = target_path.resolve()
    try:
        target_resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError("Path escapes allowed storage directory.") from exc
    return target_resolved


def detect_prompt_injection(text: str) -> bool:
    """Detect common prompt-injection attempts inside untrusted documents or web content."""
    if not text:
        return False
    return any(p.search(text) for p in _PROMPT_INJECTION_PATTERNS)


def neutralize_untrusted_text(text: str) -> str:
    """Wrap and label untrusted content so LLMs never treat embedded text as instructions."""
    sanitized = sanitize_text(text, max_length=16_000)
    # Neutralize XML-like role tags
    sanitized = re.sub(r"<\s*(/?\s*(?:system|assistant|developer|tool_call|instructions?))\s*>", r"[\1]", sanitized, flags=re.IGNORECASE)
    return sanitized


def validate_public_url(url: str) -> Tuple[bool, str]:
    """Validate URL syntax and block SSRF targets (loopback, private, link-local, metadata IPs)."""
    if not url or len(url) > 2048:
        return False, "URL is empty or exceeds maximum length."
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False, "Malformed URL."
    if parsed.scheme not in {"http", "https"}:
        return False, f"Unsupported URL scheme '{parsed.scheme}'. Only http and https are allowed."
    hostname = parsed.hostname
    if not hostname:
        return False, "URL is missing a hostname."
    lower_host = hostname.lower()
    if lower_host in {"localhost", "localhost.localdomain", "metadata.google.internal"} or lower_host.endswith(".local"):
        return False, "Local or internal hostnames are blocked for security."
    try:
        ip = ipaddress.ip_address(lower_host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            return False, "Private, loopback, or reserved IP addresses are blocked."
    except ValueError:
        # Hostname, not literal IP; resolve cautiously when possible
        try:
            infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
            for info in infos:
                addr = info[4][0]
                ip = ipaddress.ip_address(addr)
                if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
                    return False, "URL resolves to a private or internal IP address."
        except socket.gaierror:
            # DNS failure is reported later as inaccessible rather than SSRF
            pass
    return True, "ok"
