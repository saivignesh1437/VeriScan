"""Document parsing (PyMuPDF PDF + TXT/MD) with page-level provenance and intelligent chunking."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.db.repository import new_id
from app.security import detect_prompt_injection, sanitize_text

logger = logging.getLogger(__name__)


class DocumentParseError(Exception):
    """Raised when a document cannot be parsed safely or contains no readable text."""


@dataclass
class PageText:
    page_number: int
    text: str


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_for_index(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_pages_from_pdf(file_path: Path) -> Tuple[List[PageText], Dict[str, Any]]:
    """Extract text page-by-page using PyMuPDF (fitz)."""
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise DocumentParseError("PyMuPDF is not installed. Cannot parse PDF files.") from exc

    try:
        doc = fitz.open(str(file_path))
    except Exception as exc:
        raise DocumentParseError(f"Corrupted or unreadable PDF file: {exc}") from exc

    try:
        if doc.is_encrypted:
            raise DocumentParseError("Encrypted/password-protected PDFs are not supported.")
        if doc.page_count == 0:
            raise DocumentParseError("PDF contains zero pages.")

        pages: List[PageText] = []
        for idx in range(doc.page_count):
            page = doc.load_page(idx)
            raw = page.get_text("text") or ""
            cleaned = sanitize_text(raw, max_length=250_000)
            if cleaned:
                pages.append(PageText(page_number=idx + 1, text=cleaned))

        meta: Dict[str, Any] = {
            "page_count_total": doc.page_count,
            "pages_with_text": len(pages),
            "pdf_title": (doc.metadata or {}).get("title") or "",
            "pdf_author": (doc.metadata or {}).get("author") or "",
        }
        if not pages:
            raise DocumentParseError("PDF contains no extractable text (it may be scanned/image-only).")
        return pages, meta
    finally:
        doc.close()


def extract_pages_from_text(file_path: Path) -> Tuple[List[PageText], Dict[str, Any]]:
    """Extract text from UTF-8/Latin-1 TXT or Markdown files, honoring form-feed page breaks."""
    raw_bytes = file_path.read_bytes()
    if not raw_bytes or not raw_bytes.strip():
        raise DocumentParseError("Document is empty.")

    text = ""
    encoding_used = "utf-8"
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            encoding_used = enc
            break
        except UnicodeDecodeError:
            continue

    cleaned_full = sanitize_text(text, max_length=500_000)
    if not cleaned_full:
        raise DocumentParseError("Document contains no readable text after sanitization.")

    # Split on explicit form feeds if present, otherwise treat as page 1
    if "\f" in text:
        raw_pages = text.split("\f")
        pages = [
            PageText(page_number=i + 1, text=sanitize_text(p))
            for i, p in enumerate(raw_pages)
            if sanitize_text(p)
        ]
    else:
        pages = [PageText(page_number=1, text=cleaned_full)]

    return pages, {"encoding": encoding_used, "pages_with_text": len(pages)}


def parse_document(file_path: Path, file_type: str) -> Tuple[List[PageText], Dict[str, Any]]:
    ft = file_type.lower().lstrip(".")
    if ft == "pdf":
        return extract_pages_from_pdf(file_path)
    if ft in {"txt", "md"}:
        return extract_pages_from_text(file_path)
    raise DocumentParseError(f"Unsupported file type: .{ft}")


def _split_into_sentences(text: str) -> List[str]:
    """Split text into paragraphs/sentences while preserving decimal numbers and abbreviations."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    units: List[str] = []
    for para in paragraphs:
        # Collapse single line breaks inside wrapped PDF paragraphs
        para_norm = re.sub(r"(?<!\n)\n(?!\n)", " ", para)
        para_norm = re.sub(r"\s+", " ", para_norm).strip()
        if not para_norm:
            continue
        # Protect common abbreviations before splitting
        protected = re.sub(
            r"\b(Dr|Mr|Mrs|Ms|Prof|Inc|Ltd|Co|Corp|vs|e\.g|i\.e|Fig|Eq|Sec|Vol|No|St|Jan|Feb|Mar|Apr|Aug|Sept|Oct|Nov|Dec)\.",
            r"\1<DOT>",
            para_norm,
        )
        sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", protected)
        for s in sents:
            restored = s.replace("<DOT>", ".").strip()
            if restored:
                units.append(restored)
    return units


def chunk_pages(
    pages: List[PageText],
    *,
    chunk_size: int = 850,
    overlap: int = 160,
    min_chunk_chars: int = 30,
) -> List[Dict[str, Any]]:
    """Chunk extracted pages intelligently while preserving exact page provenance."""
    chunks: List[Dict[str, Any]] = []
    chunk_index = 0

    for page in pages:
        sentences = _split_into_sentences(page.text)
        if not sentences:
            continue

        current: List[str] = []
        current_len = 0

        for sent in sentences:
            # Handle excessively long single sentence / table dump
            if len(sent) > chunk_size * 1.4:
                if current:
                    content = " ".join(current).strip()
                    if len(content) >= min_chunk_chars:
                        chunks.append(_build_chunk(chunk_index, page.page_number, content))
                        chunk_index += 1
                    current, current_len = [], 0
                start = 0
                step = max(chunk_size - overlap, 200)
                while start < len(sent):
                    piece = sent[start : start + chunk_size].strip()
                    if len(piece) >= min_chunk_chars:
                        chunks.append(_build_chunk(chunk_index, page.page_number, piece))
                        chunk_index += 1
                    if start + chunk_size >= len(sent):
                        break
                    start += step
                continue

            if current_len + len(sent) + (1 if current else 0) > chunk_size and current:
                content = " ".join(current).strip()
                if len(content) >= min_chunk_chars:
                    chunks.append(_build_chunk(chunk_index, page.page_number, content))
                    chunk_index += 1
                # Retain trailing sentences for overlap
                overlap_buf: List[str] = []
                overlap_len = 0
                for prev in reversed(current):
                    if overlap_len + len(prev) > overlap and overlap_buf:
                        break
                    overlap_buf.insert(0, prev)
                    overlap_len += len(prev) + 1
                current = overlap_buf
                current_len = sum(len(s) for s in current) + max(0, len(current) - 1)

            current.append(sent)
            current_len += len(sent) + (1 if len(current) > 1 else 0)

        if current:
            content = " ".join(current).strip()
            if len(content) >= min_chunk_chars or not chunks:
                chunks.append(_build_chunk(chunk_index, page.page_number, content))
                chunk_index += 1

    return chunks


def _build_chunk(chunk_index: int, page_number: Optional[int], content: str) -> Dict[str, Any]:
    return {
        "id": new_id("chk"),
        "chunk_index": chunk_index,
        "page_number": page_number,
        "content": content,
        "normalized_content": normalize_for_index(content),
        "char_count": len(content),
        "prompt_injection_flagged": detect_prompt_injection(content),
    }
