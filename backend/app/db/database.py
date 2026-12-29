"""SQLite connection manager, schema initialization, and transaction helpers."""

from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_type TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    page_count INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'uploaded',
    error_message TEXT,
    sha256 TEXT NOT NULL,
    is_synthetic_demo INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS document_chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    page_number INTEGER,
    content TEXT NOT NULL,
    normalized_content TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    prompt_injection_flagged INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON document_chunks(document_id);

CREATE TABLE IF NOT EXISTS investigations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    question TEXT NOT NULL,
    ai_answer TEXT NOT NULL,
    source_urls_json TEXT NOT NULL DEFAULT '[]',
    document_ids_json TEXT NOT NULL DEFAULT '[]',
    use_library INTEGER NOT NULL DEFAULT 1,
    use_web_search INTEGER NOT NULL DEFAULT 0,
    check_citations INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'queued',
    engine_mode TEXT NOT NULL DEFAULT 'local_deterministic',
    total_claims INTEGER NOT NULL DEFAULT 0,
    factual_claims INTEGER NOT NULL DEFAULT 0,
    verdict_counts_json TEXT NOT NULL DEFAULT '{}',
    trust_score REAL,
    warnings_json TEXT NOT NULL DEFAULT '[]',
    limitations_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    is_synthetic_demo INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_investigations_created_at ON investigations(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_investigations_status ON investigations(status);

CREATE TABLE IF NOT EXISTS investigation_stages (
    id TEXT PRIMARY KEY,
    investigation_id TEXT NOT NULL,
    stage_key TEXT NOT NULL,
    stage_label TEXT NOT NULL,
    stage_order INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    message TEXT NOT NULL DEFAULT '',
    started_at TEXT,
    completed_at TEXT,
    duration_ms INTEGER,
    details_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (investigation_id) REFERENCES investigations(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_stages_inv_id ON investigation_stages(investigation_id, stage_order);

CREATE TABLE IF NOT EXISTS claims (
    id TEXT PRIMARY KEY,
    investigation_id TEXT NOT NULL,
    claim_index INTEGER NOT NULL,
    original_text TEXT NOT NULL,
    normalized_text TEXT NOT NULL,
    classification TEXT NOT NULL,
    research_queries_json TEXT NOT NULL DEFAULT '[]',
    verdict TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.0,
    reasoning TEXT NOT NULL,
    limitations_json TEXT NOT NULL DEFAULT '[]',
    deterministic_checks_json TEXT NOT NULL DEFAULT '[]',
    supporting_count INTEGER NOT NULL DEFAULT 0,
    contradictory_count INTEGER NOT NULL DEFAULT 0,
    neutral_count INTEGER NOT NULL DEFAULT 0,
    irrelevant_count INTEGER NOT NULL DEFAULT 0,
    source_diversity_count INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (investigation_id) REFERENCES investigations(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_claims_inv_id ON claims(investigation_id, claim_index);

CREATE TABLE IF NOT EXISTS evidence_items (
    id TEXT PRIMARY KEY,
    investigation_id TEXT NOT NULL,
    claim_id TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_id TEXT,
    source_title TEXT NOT NULL,
    source_url TEXT,
    page_number INTEGER,
    excerpt TEXT NOT NULL,
    stance TEXT NOT NULL,
    relevance_score REAL NOT NULL DEFAULT 0.0,
    semantic_score REAL NOT NULL DEFAULT 0.0,
    bm25_score REAL NOT NULL DEFAULT 0.0,
    source_quality_score REAL NOT NULL DEFAULT 0.5,
    entity_overlap REAL NOT NULL DEFAULT 0.0,
    numerical_consistency TEXT NOT NULL DEFAULT 'not_applicable',
    temporal_consistency TEXT NOT NULL DEFAULT 'not_applicable',
    retrieval_method TEXT NOT NULL DEFAULT 'hybrid',
    is_duplicate_source INTEGER NOT NULL DEFAULT 0,
    prompt_injection_flagged INTEGER NOT NULL DEFAULT 0,
    explanation TEXT NOT NULL DEFAULT '',
    checks_json TEXT NOT NULL DEFAULT '[]',
    FOREIGN KEY (investigation_id) REFERENCES investigations(id) ON DELETE CASCADE,
    FOREIGN KEY (claim_id) REFERENCES claims(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_evidence_claim_id ON evidence_items(claim_id);
CREATE INDEX IF NOT EXISTS idx_evidence_inv_id ON evidence_items(investigation_id);

CREATE TABLE IF NOT EXISTS citations (
    id TEXT PRIMARY KEY,
    investigation_id TEXT NOT NULL,
    raw_text TEXT NOT NULL,
    citation_type TEXT NOT NULL,
    url TEXT,
    status TEXT NOT NULL,
    http_status INTEGER,
    accessibility_note TEXT NOT NULL DEFAULT '',
    fetched_title TEXT,
    relevance_score REAL NOT NULL DEFAULT 0.0,
    support_assessment TEXT NOT NULL DEFAULT 'unchecked',
    matched_claim_ids_json TEXT NOT NULL DEFAULT '[]',
    explanation TEXT NOT NULL DEFAULT '',
    checked_at TEXT,
    FOREIGN KEY (investigation_id) REFERENCES investigations(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_citations_inv_id ON citations(investigation_id);

CREATE TABLE IF NOT EXISTS runtime_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class Database:
    """Thread-safe SQLite database manager using WAL mode."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=20.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(SCHEMA_SQL)
                conn.commit()
            finally:
                conn.close()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._connect()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def ping(self) -> bool:
        try:
            with self.connection() as conn:
                row = conn.execute("SELECT 1").fetchone()
                return row is not None and row[0] == 1
        except Exception as exc:
            logger.error("Database ping failed: %s", exc)
            return False
