"""Strict Pydantic v2 schemas for VeriScan API and verification engine."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class ClaimClassification(str, Enum):
    FACTUAL = "factual_claim"
    OPINION = "opinion"
    PREDICTION = "prediction"
    RECOMMENDATION = "recommendation"
    QUESTION = "question"
    OTHER = "other"


class EvidenceStance(str, Enum):
    SUPPORTING = "supporting"
    CONTRADICTORY = "contradictory"
    NEUTRAL = "neutral"
    IRRELEVANT = "irrelevant"


class Verdict(str, Enum):
    SUPPORTED = "supported"
    REFUTED = "refuted"
    PARTIALLY_SUPPORTED = "partially_supported"
    MIXED_EVIDENCE = "mixed_evidence"
    MISLEADING = "misleading"
    OUTDATED = "outdated"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    NOT_INDEPENDENTLY_VERIFIABLE = "not_independently_verifiable"


class CitationStatus(str, Enum):
    VERIFIED_SUPPORTING = "verified_supporting"
    ACCESSIBLE_NOT_SUPPORTING = "accessible_not_supporting"
    INACCESSIBLE = "inaccessible"
    SUSPECTED_FABRICATED = "suspected_fabricated"
    LOCAL_REFERENCE = "local_reference"
    BLOCKED_SECURITY = "blocked_security"
    UNCHECKED = "unchecked"


class StageStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class DocumentStatus(str, Enum):
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class InvestigationStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    COMPLETED_WITH_WARNINGS = "completed_with_warnings"
    FAILED = "failed"


# --- Documents ---

class DocumentChunkOut(BaseModel):
    id: str
    document_id: str
    document_title: str
    chunk_index: int
    page_number: Optional[int] = None
    content: str
    char_count: int
    score: Optional[float] = None
    retrieval_method: Optional[str] = None
    prompt_injection_flagged: bool = False


class DocumentOut(BaseModel):
    id: str
    filename: str
    original_filename: str
    file_type: str
    file_size_bytes: int
    page_count: int
    chunk_count: int
    status: DocumentStatus
    error_message: Optional[str] = None
    sha256: str
    is_synthetic_demo: bool = False
    created_at: str
    updated_at: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=8, ge=1, le=30)
    document_ids: Optional[List[str]] = None


class DocumentSearchResponse(BaseModel):
    query: str
    method: str
    total_hits: int
    hits: List[DocumentChunkOut]


# --- Investigations ---

class InvestigationCreateRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=4000)
    ai_answer: str = Field(..., min_length=5, max_length=50000)
    document_ids: List[str] = Field(default_factory=list)
    source_urls: List[str] = Field(default_factory=list)
    use_library: bool = True
    use_web_search: bool = False
    check_citations: bool = True
    title: Optional[str] = Field(default=None, max_length=200)
    mode_preference: str = Field(default="auto")  # auto | local | gemini

    @field_validator("question", "ai_answer")
    @classmethod
    def non_empty_trimmed(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Field cannot be empty or whitespace only.")
        return s

    @field_validator("source_urls")
    @classmethod
    def clean_urls(cls, urls: List[str]) -> List[str]:
        cleaned: List[str] = []
        seen = set()
        for u in urls:
            s = (u or "").strip()
            if s and s not in seen:
                seen.add(s)
                cleaned.append(s)
        return cleaned[:25]


class InvestigationStageOut(BaseModel):
    stage_key: str
    stage_label: str
    stage_order: int
    status: StageStatus
    message: str = ""
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_ms: Optional[int] = None
    details: Dict[str, Any] = Field(default_factory=dict)


class DeterministicCheckResult(BaseModel):
    check_type: str  # date | percentage | number | comparison | entity | temporal_staleness
    status: str      # consistent | mismatch | warning | not_applicable
    claim_value: str
    evidence_value: str = ""
    explanation: str


class EvidenceItemOut(BaseModel):
    id: str
    claim_id: str
    source_type: str  # uploaded_doc | library_doc | web_search | cited_url
    source_id: Optional[str] = None
    source_title: str
    source_url: Optional[str] = None
    page_number: Optional[int] = None
    excerpt: str
    stance: EvidenceStance
    relevance_score: float = Field(ge=0.0, le=1.0)
    semantic_score: float = Field(default=0.0, ge=0.0, le=1.0)
    bm25_score: float = Field(default=0.0, ge=0.0)
    source_quality_score: float = Field(default=0.5, ge=0.0, le=1.0)
    entity_overlap: float = Field(default=0.0, ge=0.0, le=1.0)
    numerical_consistency: str = "not_applicable"
    temporal_consistency: str = "not_applicable"
    retrieval_method: str = "hybrid"
    is_duplicate_source: bool = False
    prompt_injection_flagged: bool = False
    explanation: str = ""
    checks: List[DeterministicCheckResult] = Field(default_factory=list)


class CitationOut(BaseModel):
    id: str
    investigation_id: str
    raw_text: str
    citation_type: str  # url | inline_bracket | author_year | document_ref | doi
    url: Optional[str] = None
    status: CitationStatus
    http_status: Optional[int] = None
    accessibility_note: str = ""
    fetched_title: Optional[str] = None
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)
    support_assessment: str = "unchecked"
    matched_claim_ids: List[str] = Field(default_factory=list)
    explanation: str = ""
    checked_at: Optional[str] = None


class ClaimOut(BaseModel):
    id: str
    investigation_id: str
    claim_index: int
    original_text: str
    normalized_text: str
    classification: ClaimClassification
    research_queries: List[str] = Field(default_factory=list)
    verdict: Verdict
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    limitations: List[str] = Field(default_factory=list)
    supporting_count: int = 0
    contradictory_count: int = 0
    neutral_count: int = 0
    irrelevant_count: int = 0
    source_diversity_count: int = 0
    evidence: List[EvidenceItemOut] = Field(default_factory=list)
    deterministic_checks: List[DeterministicCheckResult] = Field(default_factory=list)


class InvestigationSummaryOut(BaseModel):
    id: str
    title: str
    question: str
    status: InvestigationStatus
    engine_mode: str  # local_deterministic | gemini_assisted | hybrid_fallback
    total_claims: int
    factual_claims: int
    verdict_counts: Dict[str, int] = Field(default_factory=dict)
    trust_score: Optional[float] = None
    citation_count: int = 0
    document_count: int = 0
    warnings: List[str] = Field(default_factory=list)
    is_synthetic_demo: bool = False
    created_at: str
    updated_at: str
    completed_at: Optional[str] = None


class InvestigationDetailOut(InvestigationSummaryOut):
    ai_answer: str
    source_urls: List[str] = Field(default_factory=list)
    document_ids: List[str] = Field(default_factory=list)
    use_library: bool = True
    use_web_search: bool = False
    check_citations: bool = True
    limitations: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    stages: List[InvestigationStageOut] = Field(default_factory=list)
    claims: List[ClaimOut] = Field(default_factory=list)
    citations: List[CitationOut] = Field(default_factory=list)


# --- Health / Stats / Settings ---

class ServiceStatusOut(BaseModel):
    name: str
    configured: bool
    available: bool
    mode: str
    detail: str


class HealthOut(BaseModel):
    status: str
    app_name: str
    version: str
    uptime_seconds: float
    database_ok: bool
    vector_store_backend: str
    embedding_backend: str
    embedding_model: str
    gemini: ServiceStatusOut
    tavily: ServiceStatusOut
    storage_bytes: int


class DashboardStatsOut(BaseModel):
    total_investigations: int
    completed_investigations: int
    total_claims_audited: int
    factual_claims_audited: int
    total_documents: int
    indexed_chunks: int
    total_citations_audited: int
    average_trust_score: Optional[float] = None
    verdict_distribution: Dict[str, int] = Field(default_factory=dict)
    recent_investigations: List[InvestigationSummaryOut] = Field(default_factory=list)
    evidence_activity: List[Dict[str, Any]] = Field(default_factory=list)


class SettingsUpdateRequest(BaseModel):
    gemini_model: Optional[str] = None
    enable_url_checks: Optional[bool] = None
    embedding_backend: Optional[str] = None


class SettingsOut(BaseModel):
    gemini_configured: bool
    gemini_model: str
    available_gemini_models: List[str]
    tavily_configured: bool
    embedding_backend: str
    active_embedding_backend: str
    embedding_model: str
    vector_store_backend: str
    enable_url_checks: bool
    max_upload_size_mb: int
    max_claims_per_investigation: int
    data_dir: str
    db_path: str
    storage_bytes: int
    document_count: int
    investigation_count: int
