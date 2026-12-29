"""7-stage Investigation Pipeline orchestrator with live persisted stage telemetry."""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import Any, Dict, List, Optional

from app.config import Settings
from app.db.repository import Repository, new_id, utc_now_iso
from app.models.schemas import (
    CitationOut,
    ClaimClassification,
    ClaimOut,
    EvidenceStance,
    InvestigationStatus,
    StageStatus,
)
from app.security import sanitize_text
from app.services.citation_auditor import audit_citations
from app.services.claim_extractor import extract_claims, generate_research_queries
from app.services.evidence_analyzer import analyze_claim_evidence
from app.services.llm_client import GeminiClient
from app.services.retrieval import HybridRetriever
from app.services.verdict_engine import compute_claim_verdict, compute_trust_score
from app.services.web_research import WebResearchClient, WebResearchError

logger = logging.getLogger(__name__)

PIPELINE_STAGES = [
    ("input_validation", "Input Validation", 1),
    ("claim_extraction", "Claim Extraction", 2),
    ("query_generation", "Research Query Generation", 3),
    ("evidence_retrieval", "Evidence Retrieval", 4),
    ("evidence_classification", "Evidence Classification", 5),
    ("citation_auditing", "Citation Auditing", 6),
    ("verdict_generation", "Verdict Generation", 7),
]


class InvestigationRunner:
    """Executes the full VeriScan verification workflow while persisting real stage progress."""

    def __init__(
        self,
        settings: Settings,
        repo: Repository,
        retriever: HybridRetriever,
        gemini: GeminiClient,
        web_client: WebResearchClient,
    ):
        self.settings = settings
        self.repo = repo
        self.retriever = retriever
        self.gemini = gemini
        self.web_client = web_client

    def _start_stage(self, inv_id: str, key: str, msg: str) -> float:
        self.repo.update_stage(inv_id, key, StageStatus.RUNNING, message=msg, started_at=utc_now_iso())
        return time.perf_counter()

    def _finish_stage(self, inv_id: str, key: str, start_t: float, msg: str, details: Optional[Dict[str, Any]] = None) -> None:
        dur = int((time.perf_counter() - start_t) * 1000)
        self.repo.update_stage(
            inv_id, key, StageStatus.COMPLETED, message=msg, completed_at=utc_now_iso(), duration_ms=dur, details=details
        )

    def _fail_stage(self, inv_id: str, key: str, start_t: float, msg: str) -> None:
        dur = int((time.perf_counter() - start_t) * 1000)
        self.repo.update_stage(
            inv_id, key, StageStatus.FAILED, message=msg, completed_at=utc_now_iso(), duration_ms=dur
        )

    async def run(self, inv_id: str, mode_preference: str = "auto") -> None:
        warnings: List[str] = []
        limitations: List[str] = []
        engine_mode = "local_deterministic"

        inv = self.repo.get_investigation_detail(inv_id)
        if not inv:
            logger.error("Investigation %s not found.", inv_id)
            return

        self.repo.update_investigation(inv_id, status=InvestigationStatus.RUNNING)

        try:
            # --- Stage 1: Input Validation ---
            t1 = self._start_stage(inv_id, "input_validation", "Sanitizing question, answer, documents, and URLs...")
            question = sanitize_text(inv.question, max_length=4000)
            ai_answer = sanitize_text(inv.ai_answer, max_length=50_000)
            if len(question) < 3 or len(ai_answer) < 5:
                self._fail_stage(inv_id, "input_validation", t1, "Question or AI answer is too short after sanitization.")
                self.repo.update_investigation(
                    inv_id,
                    status=InvestigationStatus.FAILED,
                    warnings=["Input validation failed: insufficient text content."],
                )
                return

            all_docs = self.repo.list_documents()
            indexed_docs = [d for d in all_docs if d.status.value == "indexed"]
            indexed_doc_map = {d.id: d for d in indexed_docs}
            selected_doc_ids = [did for did in inv.document_ids if did in indexed_doc_map]
            missing_doc_ids = [did for did in inv.document_ids if did not in indexed_doc_map]
            if missing_doc_ids:
                warnings.append(f"{len(missing_doc_ids)} selected document(s) were missing or not yet indexed and were excluded.")

            search_doc_ids: Optional[List[str]] = None
            if inv.use_library:
                search_doc_ids = None  # Search entire indexed library + uploaded docs
            elif selected_doc_ids:
                search_doc_ids = selected_doc_ids
            else:
                search_doc_ids = []

            self._finish_stage(
                inv_id,
                "input_validation",
                t1,
                f"Validated input ({len(ai_answer)} chars) and {len(indexed_docs)} indexed document(s) available.",
                {
                    "answer_chars": len(ai_answer),
                    "selected_docs": len(selected_doc_ids),
                    "library_docs_available": len(indexed_docs),
                    "supplied_urls": len(inv.source_urls),
                },
            )

            # --- Stage 2: Claim Extraction ---
            t2 = self._start_stage(inv_id, "claim_extraction", "Extracting and classifying atomic claims...")
            extracted, mode_used, ext_warn = await extract_claims(
                question,
                ai_answer,
                gemini=self.gemini,
                mode_preference=mode_preference,
                max_claims=self.settings.max_claims_per_investigation,
            )
            engine_mode = mode_used
            if ext_warn:
                warnings.append(ext_warn)
            if not extracted:
                self._fail_stage(inv_id, "claim_extraction", t2, "No verifiable statements could be extracted.")
                self.repo.update_investigation(
                    inv_id,
                    status=InvestigationStatus.COMPLETED_WITH_WARNINGS,
                    engine_mode=engine_mode,
                    warnings=warnings + ["No statements met minimum length for claim extraction."],
                    completed_at=utc_now_iso(),
                )
                return

            factual_count = sum(1 for c in extracted if c.classification == ClaimClassification.FACTUAL)
            self._finish_stage(
                inv_id,
                "claim_extraction",
                t2,
                f"Extracted {len(extracted)} unique statement(s) ({factual_count} factual claim(s)) using {mode_used}.",
                {"total_claims": len(extracted), "factual_claims": factual_count, "mode": mode_used},
            )

            # --- Stage 3: Research Query Generation ---
            t3 = self._start_stage(inv_id, "query_generation", "Building targeted retrieval queries for factual claims...")
            total_queries = 0
            for c in extracted:
                if c.classification == ClaimClassification.FACTUAL and not c.research_queries:
                    c.research_queries = generate_research_queries(c.normalized_text, question)
                total_queries += len(c.research_queries)
            self._finish_stage(
                inv_id,
                "query_generation",
                t3,
                f"Prepared {total_queries} targeted verification quer{'y' if total_queries == 1 else 'ies'}.",
                {"query_count": total_queries},
            )

            # --- Stage 4: Evidence Retrieval ---
            t4 = self._start_stage(inv_id, "evidence_retrieval", "Running hybrid BM25 + vector retrieval across available evidence...")
            candidates_by_idx: Dict[int, List[Dict[str, Any]]] = {}
            total_passages = 0
            web_hits_total = 0
            tavily_failed = False

            # First build placeholder ClaimOut objects so citation checks can match them later
            for idx, ext in enumerate(extracted):
                if ext.classification != ClaimClassification.FACTUAL:
                    candidates_by_idx[idx] = []
                    continue

                seen_chunk_ids = set()
                cands: List[Dict[str, Any]] = []

                # Local hybrid retrieval (Qdrant + BM25)
                if search_doc_ids is None or len(search_doc_ids) > 0:
                    queries_to_run = ext.research_queries[:2] if ext.research_queries else [ext.normalized_text]
                    for q_text in queries_to_run:
                        passages = self.retriever.retrieve(q_text, top_k=5, document_ids=search_doc_ids)
                        for p in passages:
                            if p.chunk.id in seen_chunk_ids:
                                continue
                            seen_chunk_ids.add(p.chunk.id)
                            src_type = "uploaded_doc" if p.chunk.document_id in selected_doc_ids else "library_doc"
                            cands.append(
                                {
                                    "source_type": src_type,
                                    "source_id": p.chunk.document_id,
                                    "source_title": p.chunk.document_title,
                                    "source_url": None,
                                    "page_number": p.chunk.page_number,
                                    "excerpt": p.chunk.content,
                                    "relevance_score": p.hybrid_score,
                                    "semantic_score": p.semantic_score,
                                    "bm25_score": p.bm25_score,
                                    "retrieval_method": p.retrieval_method,
                                    "prompt_injection_flagged": p.chunk.prompt_injection_flagged,
                                }
                            )

                # Optional Tavily web search
                if inv.use_web_search and not tavily_failed:
                    if not self.web_client.tavily_configured:
                        tavily_failed = True
                        warnings.append("Web search was requested, but TAVILY_API_KEY is not configured. Using local evidence only.")
                    else:
                        try:
                            q_web = ext.research_queries[0] if ext.research_queries else ext.normalized_text
                            web_results = await self.web_client.search_tavily(q_web, max_results=4)
                            for wr in web_results:
                                web_hits_total += 1
                                cands.append(
                                    {
                                        "source_type": "web_search",
                                        "source_id": None,
                                        "source_title": wr.title,
                                        "source_url": wr.url,
                                        "page_number": None,
                                        "excerpt": wr.content,
                                        "relevance_score": min(1.0, max(0.25, wr.score)),
                                        "semantic_score": min(1.0, wr.score),
                                        "bm25_score": 0.0,
                                        "retrieval_method": "tavily_web",
                                        "prompt_injection_flagged": wr.prompt_injection_flagged,
                                    }
                                )
                        except WebResearchError as exc:
                            tavily_failed = True
                            warnings.append(f"Tavily web search failed ({exc}). Continued with local evidence.")
                            logger.warning("Tavily failed during investigation %s: %s", inv_id, exc)

                cands.sort(key=lambda c: c["relevance_score"], reverse=True)
                candidates_by_idx[idx] = cands[:6]
                total_passages += len(candidates_by_idx[idx])

            if not indexed_docs and not (inv.use_web_search and self.web_client.tavily_configured):
                limitations.append(
                    "No indexed local documents or live web search were available during retrieval; factual claims cannot be corroborated without evidence."
                )

            self._finish_stage(
                inv_id,
                "evidence_retrieval",
                t4,
                f"Retrieved {total_passages} candidate passage(s) ({web_hits_total} from web search).",
                {
                    "local_vector_backend": self.retriever.vector_store.backend,
                    "embedding_backend": self.retriever.embedder.active_backend,
                    "passages_retrieved": total_passages,
                    "web_results": web_hits_total,
                },
            )

            # --- Stage 5: Citation Auditing (pre-claim-link check allows fetched URLs to enrich evidence) ---
            t6 = self._start_stage(inv_id, "citation_auditing", "Extracting and auditing inline & supplied citations...")
            # Build temporary claim shells for citation matching
            claim_ids = [new_id("clm") for _ in extracted]
            temp_claims = [
                ClaimOut(
                    id=claim_ids[i],
                    investigation_id=inv_id,
                    claim_index=i + 1,
                    original_text=ext.original_text,
                    normalized_text=ext.normalized_text,
                    classification=ext.classification,
                    research_queries=ext.research_queries,
                    verdict="insufficient_evidence",  # type: ignore[arg-type]
                    confidence=0.0,
                    reasoning="",
                )
                for i, ext in enumerate(extracted)
            ]

            enable_url_checks = bool(self.repo.get_setting("enable_url_checks", self.settings.enable_url_checks))
            citations: List[CitationOut] = []
            fetched_urls = {}
            if inv.check_citations:
                citations, fetched_urls = await audit_citations(
                    inv_id,
                    ai_answer,
                    temp_claims,
                    inv.source_urls,
                    self.web_client,
                    indexed_doc_names=[d.original_filename for d in indexed_docs],
                    enable_url_checks=enable_url_checks,
                )
                # Inject accessible fetched URL content as candidate evidence for matching claims
                for cit in citations:
                    if cit.url and cit.url in fetched_urls:
                        page = fetched_urls[cit.url]
                        if not page.content_excerpt:
                            continue
                        for i, cid in enumerate(claim_ids):
                            if cid in cit.matched_claim_ids and extracted[i].classification == ClaimClassification.FACTUAL:
                                candidates_by_idx[i].append(
                                    {
                                        "source_type": "cited_url",
                                        "source_id": cit.id,
                                        "source_title": page.title or cit.url,
                                        "source_url": cit.url,
                                        "page_number": None,
                                        "excerpt": page.content_excerpt[:1800],
                                        "relevance_score": max(0.35, cit.relevance_score),
                                        "semantic_score": cit.relevance_score,
                                        "bm25_score": 0.0,
                                        "retrieval_method": "cited_url_fetch",
                                        "prompt_injection_flagged": page.prompt_injection_flagged,
                                    }
                                )
                self._finish_stage(
                    inv_id,
                    "citation_auditing",
                    t6,
                    f"Audited {len(citations)} citation(s) ({len(fetched_urls)} URL(s) retrieved).",
                    {"citation_count": len(citations), "accessible_urls": len(fetched_urls)},
                )
            else:
                self.repo.update_stage(
                    inv_id, "citation_auditing", StageStatus.SKIPPED, message="Citation auditing disabled for this run."
                )

            # --- Stage 6 (Stage 5 label): Evidence Classification ---
            t5 = self._start_stage(inv_id, "evidence_classification", "Analyzing stance, entity match, dates, and numeric consistency...")
            use_gemini_ev = engine_mode == "gemini_assisted" and self.gemini.configured
            evidence_by_idx: Dict[int, list] = {}
            sup_total = con_total = neu_total = 0

            for idx, ext in enumerate(extracted):
                if ext.classification != ClaimClassification.FACTUAL:
                    evidence_by_idx[idx] = []
                    continue
                ev_items, ev_warn = await analyze_claim_evidence(
                    claim_ids[idx],
                    ext.normalized_text,
                    candidates_by_idx.get(idx, []),
                    gemini=self.gemini,
                    use_gemini=use_gemini_ev,
                )
                if ev_warn and ev_warn not in warnings:
                    warnings.append(ev_warn)
                    engine_mode = "hybrid_fallback"
                    use_gemini_ev = False  # Don't hammer failing API for every claim
                evidence_by_idx[idx] = ev_items
                sup_total += sum(1 for e in ev_items if e.stance == EvidenceStance.SUPPORTING)
                con_total += sum(1 for e in ev_items if e.stance == EvidenceStance.CONTRADICTORY)
                neu_total += sum(1 for e in ev_items if e.stance == EvidenceStance.NEUTRAL)

            self._finish_stage(
                inv_id,
                "evidence_classification",
                t5,
                f"Classified evidence: {sup_total} supporting, {con_total} contradictory, {neu_total} neutral.",
                {"supporting": sup_total, "contradictory": con_total, "neutral": neu_total},
            )

            # --- Stage 7: Verdict Generation ---
            t7 = self._start_stage(inv_id, "verdict_generation", "Computing calibrated verdicts and trust score...")
            final_claims: List[ClaimOut] = []
            verdict_counter: Counter = Counter()
            had_warn = bool(warnings)

            for idx, ext in enumerate(extracted):
                ev_list = evidence_by_idx.get(idx, [])
                verdict, conf, reasoning, claim_lims, det_checks = compute_claim_verdict(
                    ext.classification,
                    ext.normalized_text,
                    ev_list,
                    had_external_warning=had_warn,
                )
                verdict_counter[verdict.value] += 1
                unique_src = {e.source_title.lower() for e in ev_list if e.stance != EvidenceStance.IRRELEVANT}
                final_claims.append(
                    ClaimOut(
                        id=claim_ids[idx],
                        investigation_id=inv_id,
                        claim_index=idx + 1,
                        original_text=ext.original_text,
                        normalized_text=ext.normalized_text,
                        classification=ext.classification,
                        research_queries=ext.research_queries,
                        verdict=verdict,
                        confidence=conf,
                        reasoning=reasoning,
                        limitations=claim_lims,
                        supporting_count=sum(1 for e in ev_list if e.stance == EvidenceStance.SUPPORTING),
                        contradictory_count=sum(1 for e in ev_list if e.stance == EvidenceStance.CONTRADICTORY),
                        neutral_count=sum(1 for e in ev_list if e.stance == EvidenceStance.NEUTRAL),
                        irrelevant_count=sum(1 for e in ev_list if e.stance == EvidenceStance.IRRELEVANT),
                        source_diversity_count=len(unique_src),
                        evidence=ev_list,
                        deterministic_checks=det_checks,
                    )
                )

            verdict_counts = dict(verdict_counter)
            trust_score = compute_trust_score(verdict_counts, factual_count)

            if engine_mode == "local_deterministic":
                limitations.append(
                    "Executed in local deterministic verification mode (no external LLM calls). Complex paraphrases or implicit contradictions may require human review or Gemini-assisted analysis."
                )

            self.repo.save_investigation_results(inv_id, final_claims, citations)
            final_status = InvestigationStatus.COMPLETED_WITH_WARNINGS if warnings else InvestigationStatus.COMPLETED

            self.repo.update_investigation(
                inv_id,
                status=final_status,
                engine_mode=engine_mode,
                total_claims=len(final_claims),
                factual_claims=factual_count,
                verdict_counts=verdict_counts,
                trust_score=trust_score,
                warnings=warnings,
                limitations=limitations,
                metadata={
                    "embedding_backend": self.retriever.embedder.active_backend,
                    "vector_store_backend": self.retriever.vector_store.backend,
                    "gemini_model": self.settings.gemini_model if engine_mode == "gemini_assisted" else None,
                    "web_search_enabled": inv.use_web_search,
                    "url_checks_enabled": enable_url_checks,
                },
                completed_at=utc_now_iso(),
            )
            self._finish_stage(
                inv_id,
                "verdict_generation",
                t7,
                f"Completed {len(final_claims)} verdicts"
                + (f" • Trust Score {trust_score:.1f}/100" if trust_score is not None else "."),
                {"trust_score": trust_score, "verdict_counts": verdict_counts},
            )
        except Exception as exc:
            logger.exception("Investigation %s failed unexpectedly", inv_id)
            # Mark any running stage as failed
            current = self.repo.get_investigation_detail(inv_id)
            if current:
                for st in current.stages:
                    if st.status == StageStatus.RUNNING:
                        self.repo.update_stage(
                            inv_id, st.stage_key, StageStatus.FAILED, message=f"Internal error: {type(exc).__name__}", completed_at=utc_now_iso()
                        )
            self.repo.update_investigation(
                inv_id,
                status=InvestigationStatus.FAILED,
                warnings=warnings + [f"Investigation failed due to internal error ({type(exc).__name__}). Data has been preserved."],
                completed_at=utc_now_iso(),
            )
