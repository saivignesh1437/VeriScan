"""Repository layer encapsulating all SQLite CRUD operations."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.db.database import Database
from app.models.schemas import (
    CitationOut,
    CitationStatus,
    ClaimClassification,
    ClaimOut,
    DashboardStatsOut,
    DeterministicCheckResult,
    DocumentChunkOut,
    DocumentOut,
    DocumentStatus,
    EvidenceItemOut,
    EvidenceStance,
    InvestigationDetailOut,
    InvestigationStageOut,
    InvestigationStatus,
    InvestigationSummaryOut,
    StageStatus,
    Verdict,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _jload(raw: Optional[str], default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


class Repository:
    def __init__(self, db: Database):
        self.db = db

    # --- Runtime settings ---

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.db.connection() as conn:
            row = conn.execute("SELECT value_json FROM runtime_settings WHERE key = ?", (key,)).fetchone()
            return _jload(row["value_json"], default) if row else default

    def set_setting(self, key: str, value: Any) -> None:
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO runtime_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), utc_now_iso()),
            )

    # --- Documents ---

    def create_document(
        self,
        *,
        doc_id: str,
        filename: str,
        original_filename: str,
        file_path: str,
        file_type: str,
        file_size_bytes: int,
        sha256: str,
        status: DocumentStatus = DocumentStatus.UPLOADED,
        is_synthetic_demo: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DocumentOut:
        now = utc_now_iso()
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, filename, original_filename, file_path, file_type,
                    file_size_bytes, page_count, chunk_count, status, sha256,
                    is_synthetic_demo, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    filename,
                    original_filename,
                    file_path,
                    file_type,
                    file_size_bytes,
                    status.value,
                    sha256,
                    1 if is_synthetic_demo else 0,
                    json.dumps(metadata or {}),
                    now,
                    now,
                ),
            )
        doc = self.get_document(doc_id)
        assert doc is not None
        return doc

    def update_document_status(
        self,
        doc_id: str,
        status: DocumentStatus,
        *,
        page_count: Optional[int] = None,
        chunk_count: Optional[int] = None,
        error_message: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = utc_now_iso()
        updates = ["status = ?", "updated_at = ?"]
        params: List[Any] = [status.value, now]
        if page_count is not None:
            updates.append("page_count = ?")
            params.append(page_count)
        if chunk_count is not None:
            updates.append("chunk_count = ?")
            params.append(chunk_count)
        if error_message is not None:
            updates.append("error_message = ?")
            params.append(error_message)
        if metadata is not None:
            updates.append("metadata_json = ?")
            params.append(json.dumps(metadata))
        params.append(doc_id)
        with self.db.connection() as conn:
            conn.execute(f"UPDATE documents SET {', '.join(updates)} WHERE id = ?", params)

    def replace_document_chunks(self, doc_id: str, chunks: List[Dict[str, Any]]) -> None:
        now = utc_now_iso()
        with self.db.connection() as conn:
            conn.execute("DELETE FROM document_chunks WHERE document_id = ?", (doc_id,))
            conn.executemany(
                """
                INSERT INTO document_chunks (
                    id, document_id, chunk_index, page_number, content,
                    normalized_content, char_count, prompt_injection_flagged, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c["id"],
                        doc_id,
                        c["chunk_index"],
                        c.get("page_number"),
                        c["content"],
                        c["normalized_content"],
                        c["char_count"],
                        1 if c.get("prompt_injection_flagged") else 0,
                        now,
                    )
                    for c in chunks
                ],
            )

    def _row_to_document(self, row: Any) -> DocumentOut:
        return DocumentOut(
            id=row["id"],
            filename=row["filename"],
            original_filename=row["original_filename"],
            file_type=row["file_type"],
            file_size_bytes=row["file_size_bytes"],
            page_count=row["page_count"],
            chunk_count=row["chunk_count"],
            status=DocumentStatus(row["status"]),
            error_message=row["error_message"],
            sha256=row["sha256"],
            is_synthetic_demo=bool(row["is_synthetic_demo"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=_jload(row["metadata_json"], {}),
        )

    def get_document(self, doc_id: str) -> Optional[DocumentOut]:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return self._row_to_document(row) if row else None

    def get_document_file_path(self, doc_id: str) -> Optional[str]:
        with self.db.connection() as conn:
            row = conn.execute("SELECT file_path FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return row["file_path"] if row else None

    def find_document_by_sha256(self, sha256: str) -> Optional[DocumentOut]:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM documents WHERE sha256 = ? AND status = 'indexed' LIMIT 1", (sha256,)).fetchone()
            return self._row_to_document(row) if row else None

    def list_documents(self, search: Optional[str] = None) -> List[DocumentOut]:
        with self.db.connection() as conn:
            if search:
                like = f"%{search.strip()}%"
                rows = conn.execute(
                    "SELECT * FROM documents WHERE original_filename LIKE ? OR filename LIKE ? ORDER BY created_at DESC",
                    (like, like),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
            return [self._row_to_document(r) for r in rows]

    def get_all_chunks(self, document_ids: Optional[List[str]] = None) -> List[DocumentChunkOut]:
        with self.db.connection() as conn:
            if document_ids:
                placeholders = ",".join("?" for _ in document_ids)
                rows = conn.execute(
                    f"""
                    SELECT c.*, d.original_filename AS document_title
                    FROM document_chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE d.status = 'indexed' AND c.document_id IN ({placeholders})
                    ORDER BY c.document_id, c.chunk_index
                    """,
                    document_ids,
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.*, d.original_filename AS document_title
                    FROM document_chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE d.status = 'indexed'
                    ORDER BY c.document_id, c.chunk_index
                    """
                ).fetchall()
            return [
                DocumentChunkOut(
                    id=r["id"],
                    document_id=r["document_id"],
                    document_title=r["document_title"],
                    chunk_index=r["chunk_index"],
                    page_number=r["page_number"],
                    content=r["content"],
                    char_count=r["char_count"],
                    prompt_injection_flagged=bool(r["prompt_injection_flagged"]),
                )
                for r in rows
            ]

    def get_document_chunks(self, doc_id: str) -> List[DocumentChunkOut]:
        return self.get_all_chunks([doc_id])

    def delete_document(self, doc_id: str) -> bool:
        with self.db.connection() as conn:
            cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            return cur.rowcount > 0

    # --- Investigations ---

    def create_investigation(
        self,
        *,
        inv_id: str,
        title: str,
        question: str,
        ai_answer: str,
        source_urls: List[str],
        document_ids: List[str],
        use_library: bool,
        use_web_search: bool,
        check_citations: bool,
        stage_defs: List[Tuple[str, str, int]],
        is_synthetic_demo: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        now = utc_now_iso()
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO investigations (
                    id, title, question, ai_answer, source_urls_json, document_ids_json,
                    use_library, use_web_search, check_citations, status, engine_mode,
                    metadata_json, is_synthetic_demo, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', 'local_deterministic', ?, ?, ?, ?)
                """,
                (
                    inv_id,
                    title,
                    question,
                    ai_answer,
                    json.dumps(source_urls),
                    json.dumps(document_ids),
                    1 if use_library else 0,
                    1 if use_web_search else 0,
                    1 if check_citations else 0,
                    json.dumps(metadata or {}),
                    1 if is_synthetic_demo else 0,
                    now,
                    now,
                ),
            )
            conn.executemany(
                """
                INSERT INTO investigation_stages (
                    id, investigation_id, stage_key, stage_label, stage_order, status, message
                ) VALUES (?, ?, ?, ?, ?, 'pending', '')
                """,
                [(new_id("stg"), inv_id, key, label, order) for key, label, order in stage_defs],
            )
        return inv_id

    def update_stage(
        self,
        inv_id: str,
        stage_key: str,
        status: StageStatus,
        *,
        message: str = "",
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
        duration_ms: Optional[int] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        updates = ["status = ?", "message = ?"]
        params: List[Any] = [status.value, message]
        if started_at is not None:
            updates.append("started_at = ?")
            params.append(started_at)
        if completed_at is not None:
            updates.append("completed_at = ?")
            params.append(completed_at)
        if duration_ms is not None:
            updates.append("duration_ms = ?")
            params.append(duration_ms)
        if details is not None:
            updates.append("details_json = ?")
            params.append(json.dumps(details))
        params.extend([inv_id, stage_key])
        with self.db.connection() as conn:
            conn.execute(
                f"UPDATE investigation_stages SET {', '.join(updates)} WHERE investigation_id = ? AND stage_key = ?",
                params,
            )
            conn.execute("UPDATE investigations SET updated_at = ? WHERE id = ?", (utc_now_iso(), inv_id))

    def update_investigation(
        self,
        inv_id: str,
        *,
        status: Optional[InvestigationStatus] = None,
        engine_mode: Optional[str] = None,
        total_claims: Optional[int] = None,
        factual_claims: Optional[int] = None,
        verdict_counts: Optional[Dict[str, int]] = None,
        trust_score: Optional[float] = None,
        warnings: Optional[List[str]] = None,
        limitations: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        completed_at: Optional[str] = None,
    ) -> None:
        updates = ["updated_at = ?"]
        params: List[Any] = [utc_now_iso()]
        if status is not None:
            updates.append("status = ?")
            params.append(status.value)
        if engine_mode is not None:
            updates.append("engine_mode = ?")
            params.append(engine_mode)
        if total_claims is not None:
            updates.append("total_claims = ?")
            params.append(total_claims)
        if factual_claims is not None:
            updates.append("factual_claims = ?")
            params.append(factual_claims)
        if verdict_counts is not None:
            updates.append("verdict_counts_json = ?")
            params.append(json.dumps(verdict_counts))
        if trust_score is not None:
            updates.append("trust_score = ?")
            params.append(trust_score)
        if warnings is not None:
            updates.append("warnings_json = ?")
            params.append(json.dumps(warnings))
        if limitations is not None:
            updates.append("limitations_json = ?")
            params.append(json.dumps(limitations))
        if metadata is not None:
            updates.append("metadata_json = ?")
            params.append(json.dumps(metadata))
        if completed_at is not None:
            updates.append("completed_at = ?")
            params.append(completed_at)
        params.append(inv_id)
        with self.db.connection() as conn:
            conn.execute(f"UPDATE investigations SET {', '.join(updates)} WHERE id = ?", params)

    def save_investigation_results(
        self,
        inv_id: str,
        claims: List[ClaimOut],
        citations: List[CitationOut],
    ) -> None:
        """Persist claims, evidence items, and citations atomically in a single transaction."""
        with self.db.connection() as conn:
            conn.execute("DELETE FROM evidence_items WHERE investigation_id = ?", (inv_id,))
            conn.execute("DELETE FROM claims WHERE investigation_id = ?", (inv_id,))
            conn.execute("DELETE FROM citations WHERE investigation_id = ?", (inv_id,))

            for c in claims:
                conn.execute(
                    """
                    INSERT INTO claims (
                        id, investigation_id, claim_index, original_text, normalized_text,
                        classification, research_queries_json, verdict, confidence, reasoning,
                        limitations_json, deterministic_checks_json,
                        supporting_count, contradictory_count, neutral_count, irrelevant_count,
                        source_diversity_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        c.id,
                        inv_id,
                        c.claim_index,
                        c.original_text,
                        c.normalized_text,
                        c.classification.value,
                        json.dumps(c.research_queries),
                        c.verdict.value,
                        c.confidence,
                        c.reasoning,
                        json.dumps(c.limitations),
                        json.dumps([chk.model_dump() for chk in c.deterministic_checks]),
                        c.supporting_count,
                        c.contradictory_count,
                        c.neutral_count,
                        c.irrelevant_count,
                        c.source_diversity_count,
                    ),
                )
                for e in c.evidence:
                    conn.execute(
                        """
                        INSERT INTO evidence_items (
                            id, investigation_id, claim_id, source_type, source_id, source_title,
                            source_url, page_number, excerpt, stance, relevance_score,
                            semantic_score, bm25_score, source_quality_score, entity_overlap,
                            numerical_consistency, temporal_consistency, retrieval_method,
                            is_duplicate_source, prompt_injection_flagged, explanation, checks_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            e.id,
                            inv_id,
                            c.id,
                            e.source_type,
                            e.source_id,
                            e.source_title,
                            e.source_url,
                            e.page_number,
                            e.excerpt,
                            e.stance.value,
                            e.relevance_score,
                            e.semantic_score,
                            e.bm25_score,
                            e.source_quality_score,
                            e.entity_overlap,
                            e.numerical_consistency,
                            e.temporal_consistency,
                            e.retrieval_method,
                            1 if e.is_duplicate_source else 0,
                            1 if e.prompt_injection_flagged else 0,
                            e.explanation,
                            json.dumps([chk.model_dump() for chk in e.checks]),
                        ),
                    )

            for cit in citations:
                conn.execute(
                    """
                    INSERT INTO citations (
                        id, investigation_id, raw_text, citation_type, url, status,
                        http_status, accessibility_note, fetched_title, relevance_score,
                        support_assessment, matched_claim_ids_json, explanation, checked_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cit.id,
                        inv_id,
                        cit.raw_text,
                        cit.citation_type,
                        cit.url,
                        cit.status.value,
                        cit.http_status,
                        cit.accessibility_note,
                        cit.fetched_title,
                        cit.relevance_score,
                        cit.support_assessment,
                        json.dumps(cit.matched_claim_ids),
                        cit.explanation,
                        cit.checked_at,
                    ),
                )

    def _row_to_summary(self, row: Any, citation_count: int = 0) -> InvestigationSummaryOut:
        doc_ids = _jload(row["document_ids_json"], [])
        return InvestigationSummaryOut(
            id=row["id"],
            title=row["title"],
            question=row["question"],
            status=InvestigationStatus(row["status"]),
            engine_mode=row["engine_mode"],
            total_claims=row["total_claims"],
            factual_claims=row["factual_claims"],
            verdict_counts=_jload(row["verdict_counts_json"], {}),
            trust_score=row["trust_score"],
            citation_count=citation_count,
            document_count=len(doc_ids),
            warnings=_jload(row["warnings_json"], []),
            is_synthetic_demo=bool(row["is_synthetic_demo"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
        )

    def list_investigations(
        self,
        *,
        search: Optional[str] = None,
        status: Optional[str] = None,
        verdict: Optional[str] = None,
        limit: int = 100,
    ) -> List[InvestigationSummaryOut]:
        clauses: List[str] = []
        params: List[Any] = []
        if search:
            like = f"%{search.strip()}%"
            clauses.append("(i.title LIKE ? OR i.question LIKE ? OR i.ai_answer LIKE ?)")
            params.extend([like, like, like])
        if status and status != "all":
            clauses.append("i.status = ?")
            params.append(status)
        if verdict and verdict != "all":
            clauses.append("EXISTS (SELECT 1 FROM claims c WHERE c.investigation_id = i.id AND c.verdict = ?)")
            params.append(verdict)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.db.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT i.*, (SELECT COUNT(*) FROM citations cit WHERE cit.investigation_id = i.id) AS citation_count
                FROM investigations i
                {where_sql}
                ORDER BY i.created_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [self._row_to_summary(r, int(r["citation_count"])) for r in rows]

    def get_investigation_detail(self, inv_id: str) -> Optional[InvestigationDetailOut]:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM investigations WHERE id = ?", (inv_id,)).fetchone()
            if not row:
                return None

            stage_rows = conn.execute(
                "SELECT * FROM investigation_stages WHERE investigation_id = ? ORDER BY stage_order ASC",
                (inv_id,),
            ).fetchall()
            stages = [
                InvestigationStageOut(
                    stage_key=s["stage_key"],
                    stage_label=s["stage_label"],
                    stage_order=s["stage_order"],
                    status=StageStatus(s["status"]),
                    message=s["message"],
                    started_at=s["started_at"],
                    completed_at=s["completed_at"],
                    duration_ms=s["duration_ms"],
                    details=_jload(s["details_json"], {}),
                )
                for s in stage_rows
            ]

            ev_rows = conn.execute(
                "SELECT * FROM evidence_items WHERE investigation_id = ? ORDER BY relevance_score DESC",
                (inv_id,),
            ).fetchall()
            ev_by_claim: Dict[str, List[EvidenceItemOut]] = {}
            for e in ev_rows:
                raw_checks = _jload(e["checks_json"], [])
                item = EvidenceItemOut(
                    id=e["id"],
                    claim_id=e["claim_id"],
                    source_type=e["source_type"],
                    source_id=e["source_id"],
                    source_title=e["source_title"],
                    source_url=e["source_url"],
                    page_number=e["page_number"],
                    excerpt=e["excerpt"],
                    stance=EvidenceStance(e["stance"]),
                    relevance_score=e["relevance_score"],
                    semantic_score=e["semantic_score"],
                    bm25_score=e["bm25_score"],
                    source_quality_score=e["source_quality_score"],
                    entity_overlap=e["entity_overlap"],
                    numerical_consistency=e["numerical_consistency"],
                    temporal_consistency=e["temporal_consistency"],
                    retrieval_method=e["retrieval_method"],
                    is_duplicate_source=bool(e["is_duplicate_source"]),
                    prompt_injection_flagged=bool(e["prompt_injection_flagged"]),
                    explanation=e["explanation"],
                    checks=[DeterministicCheckResult(**chk) for chk in raw_checks],
                )
                ev_by_claim.setdefault(e["claim_id"], []).append(item)

            claim_rows = conn.execute(
                "SELECT * FROM claims WHERE investigation_id = ? ORDER BY claim_index ASC",
                (inv_id,),
            ).fetchall()
            claims = [
                ClaimOut(
                    id=c["id"],
                    investigation_id=c["investigation_id"],
                    claim_index=c["claim_index"],
                    original_text=c["original_text"],
                    normalized_text=c["normalized_text"],
                    classification=ClaimClassification(c["classification"]),
                    research_queries=_jload(c["research_queries_json"], []),
                    verdict=Verdict(c["verdict"]),
                    confidence=c["confidence"],
                    reasoning=c["reasoning"],
                    limitations=_jload(c["limitations_json"], []),
                    supporting_count=c["supporting_count"],
                    contradictory_count=c["contradictory_count"],
                    neutral_count=c["neutral_count"],
                    irrelevant_count=c["irrelevant_count"],
                    source_diversity_count=c["source_diversity_count"],
                    evidence=ev_by_claim.get(c["id"], []),
                    deterministic_checks=[
                        DeterministicCheckResult(**chk) for chk in _jload(c["deterministic_checks_json"], [])
                    ],
                )
                for c in claim_rows
            ]

            cit_rows = conn.execute(
                "SELECT * FROM citations WHERE investigation_id = ?", (inv_id,)
            ).fetchall()
            citations = [
                CitationOut(
                    id=cit["id"],
                    investigation_id=cit["investigation_id"],
                    raw_text=cit["raw_text"],
                    citation_type=cit["citation_type"],
                    url=cit["url"],
                    status=CitationStatus(cit["status"]),
                    http_status=cit["http_status"],
                    accessibility_note=cit["accessibility_note"],
                    fetched_title=cit["fetched_title"],
                    relevance_score=cit["relevance_score"],
                    support_assessment=cit["support_assessment"],
                    matched_claim_ids=_jload(cit["matched_claim_ids_json"], []),
                    explanation=cit["explanation"],
                    checked_at=cit["checked_at"],
                )
                for cit in cit_rows
            ]

            doc_ids = _jload(row["document_ids_json"], [])
            return InvestigationDetailOut(
                id=row["id"],
                title=row["title"],
                question=row["question"],
                ai_answer=row["ai_answer"],
                source_urls=_jload(row["source_urls_json"], []),
                document_ids=doc_ids,
                use_library=bool(row["use_library"]),
                use_web_search=bool(row["use_web_search"]),
                check_citations=bool(row["check_citations"]),
                status=InvestigationStatus(row["status"]),
                engine_mode=row["engine_mode"],
                total_claims=row["total_claims"],
                factual_claims=row["factual_claims"],
                verdict_counts=_jload(row["verdict_counts_json"], {}),
                trust_score=row["trust_score"],
                citation_count=len(citations),
                document_count=len(doc_ids),
                warnings=_jload(row["warnings_json"], []),
                limitations=_jload(row["limitations_json"], []),
                metadata=_jload(row["metadata_json"], {}),
                is_synthetic_demo=bool(row["is_synthetic_demo"]),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                completed_at=row["completed_at"],
                stages=stages,
                claims=claims,
                citations=citations,
            )

    def delete_investigation(self, inv_id: str) -> bool:
        with self.db.connection() as conn:
            cur = conn.execute("DELETE FROM investigations WHERE id = ?", (inv_id,))
            return cur.rowcount > 0

    def list_all_citations(self, search: Optional[str] = None, status: Optional[str] = None) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if search:
            like = f"%{search.strip()}%"
            clauses.append("(cit.raw_text LIKE ? OR cit.url LIKE ? OR i.title LIKE ?)")
            params.extend([like, like, like])
        if status and status != "all":
            clauses.append("cit.status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.db.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT cit.*, i.title AS investigation_title
                FROM citations cit
                JOIN investigations i ON i.id = cit.investigation_id
                {where_sql}
                ORDER BY i.created_at DESC
                LIMIT 200
                """,
                params,
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "investigation_id": r["investigation_id"],
                    "investigation_title": r["investigation_title"],
                    "raw_text": r["raw_text"],
                    "citation_type": r["citation_type"],
                    "url": r["url"],
                    "status": r["status"],
                    "http_status": r["http_status"],
                    "accessibility_note": r["accessibility_note"],
                    "fetched_title": r["fetched_title"],
                    "relevance_score": r["relevance_score"],
                    "support_assessment": r["support_assessment"],
                    "matched_claim_ids": _jload(r["matched_claim_ids_json"], []),
                    "explanation": r["explanation"],
                    "checked_at": r["checked_at"],
                }
                for r in rows
            ]

    def get_dashboard_stats(self) -> DashboardStatsOut:
        with self.db.connection() as conn:
            total_inv = conn.execute("SELECT COUNT(*) FROM investigations").fetchone()[0]
            completed_inv = conn.execute(
                "SELECT COUNT(*) FROM investigations WHERE status IN ('completed', 'completed_with_warnings')"
            ).fetchone()[0]
            total_claims = conn.execute("SELECT COUNT(*) FROM claims").fetchone()[0]
            factual_claims = conn.execute(
                "SELECT COUNT(*) FROM claims WHERE classification = 'factual_claim'"
            ).fetchone()[0]
            total_docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            indexed_chunks = conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
            total_citations = conn.execute("SELECT COUNT(*) FROM citations").fetchone()[0]
            avg_trust = conn.execute(
                "SELECT AVG(trust_score) FROM investigations WHERE trust_score IS NOT NULL"
            ).fetchone()[0]

            verdict_rows = conn.execute(
                "SELECT verdict, COUNT(*) AS cnt FROM claims WHERE classification = 'factual_claim' GROUP BY verdict"
            ).fetchall()
            verdict_dist = {r["verdict"]: int(r["cnt"]) for r in verdict_rows}

            activity_rows = conn.execute(
                """
                SELECT SUBSTR(created_at, 1, 10) AS day,
                       COUNT(*) AS investigations,
                       COALESCE(SUM(factual_claims), 0) AS claims
                FROM investigations
                GROUP BY day
                ORDER BY day ASC
                LIMIT 14
                """
            ).fetchall()
            activity = [
                {"date": r["day"], "investigations": int(r["investigations"]), "claims": int(r["claims"])}
                for r in activity_rows
            ]

        recent = self.list_investigations(limit=6)
        return DashboardStatsOut(
            total_investigations=int(total_inv),
            completed_investigations=int(completed_inv),
            total_claims_audited=int(total_claims),
            factual_claims_audited=int(factual_claims),
            total_documents=int(total_docs),
            indexed_chunks=int(indexed_chunks),
            total_citations_audited=int(total_citations),
            average_trust_score=round(float(avg_trust), 1) if avg_trust is not None else None,
            verdict_distribution=verdict_dist,
            recent_investigations=recent,
            evidence_activity=activity,
        )

    def clear_all_data(self) -> None:
        with self.db.connection() as conn:
            conn.executescript(
                """
                DELETE FROM evidence_items;
                DELETE FROM claims;
                DELETE FROM citations;
                DELETE FROM investigation_stages;
                DELETE FROM investigations;
                DELETE FROM document_chunks;
                DELETE FROM documents;
                """
            )
