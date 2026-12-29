"""Shared pytest fixtures for VeriScan unit, integration, API, and failure tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.main import create_app


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        veriscan_data_dir=str(data_dir),
        veriscan_db_path=str(data_dir / "test.db"),
        veriscan_qdrant_path=str(data_dir / "qdrant"),
        veriscan_upload_dir=str(data_dir / "uploads"),
        veriscan_report_dir=str(data_dir / "reports"),
        gemini_api_key="",
        groq_api_key="",
        tavily_api_key="",
        embedding_backend="local-tfidf",
        enable_url_checks=False,
        log_level="WARNING",
    )


@pytest.fixture()
def app_client(test_settings: Settings):
    app = create_app(test_settings)
    with TestClient(app) as client:
        yield client


def make_simple_pdf_bytes(text_pages: list[str]) -> bytes:
    """Create a real multi-page PDF in memory using PyMuPDF with proper word wrapping."""
    import fitz

    doc = fitz.open()
    for content in text_pages:
        page = doc.new_page()
        rect = fitz.Rect(50, 50, page.rect.width - 50, page.rect.height - 50)
        page.insert_textbox(rect, content, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data
