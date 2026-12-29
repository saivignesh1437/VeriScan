"""Hybrid retrieval engine combining vector search (Qdrant) and BM25 via Reciprocal Rank Fusion."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

from app.db.repository import Repository
from app.models.schemas import DocumentChunkOut
from app.services.bm25_index import BM25Index
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class RetrievedPassage:
    chunk: DocumentChunkOut
    hybrid_score: float
    semantic_score: float
    bm25_score: float
    retrieval_method: str
    is_duplicate: bool = False


class HybridRetriever:
    """Performs hybrid semantic + keyword retrieval with provenance and deduplication."""

    def __init__(self, repo: Repository, embedder: EmbeddingService, vector_store: VectorStore):
        self.repo = repo
        self.embedder = embedder
        self.vector_store = vector_store

    def index_document_chunks(self, document_id: str, chunks: List[dict], title: str) -> None:
        if not chunks:
            return
        texts = [c["content"] for c in chunks]
        vectors = self.embedder.embed_texts(texts)
        ids = [c["id"] for c in chunks]
        payloads = [
            {
                "document_id": document_id,
                "document_title": title,
                "chunk_index": c["chunk_index"],
                "page_number": c.get("page_number"),
            }
            for c in chunks
        ]
        self.vector_store.upsert_chunks(ids, document_id, vectors, payloads)

    def delete_document(self, document_id: str) -> None:
        self.vector_store.delete_document(document_id)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 6,
        document_ids: Optional[List[str]] = None,
        rrf_k: int = 60,
    ) -> List[RetrievedPassage]:
        chunks = self.repo.get_all_chunks(document_ids)
        if not chunks:
            return []

        chunk_map: Dict[str, DocumentChunkOut] = {c.id: c for c in chunks}

        # 1. BM25 lexical search
        bm25 = BM25Index()
        bm25.build([(c.id, c.content) for c in chunks])
        bm25_hits = bm25.search(query, top_k=max(top_k * 3, 15))
        bm25_scores: Dict[str, float] = {h.chunk_id: h.score for h in bm25_hits}
        bm25_ranks: Dict[str, int] = {h.chunk_id: rank + 1 for rank, h in enumerate(bm25_hits)}

        # 2. Vector semantic search (Qdrant local or memory fallback)
        q_vec = self.embedder.embed_query(query)
        vec_hits = self.vector_store.search(q_vec, top_k=max(top_k * 3, 15), document_ids=document_ids)
        # Filter to existing chunks in SQLite (guards against stale vectors)
        vec_hits = [h for h in vec_hits if h.chunk_id in chunk_map]
        vec_scores: Dict[str, float] = {h.chunk_id: h.score for h in vec_hits}
        vec_ranks: Dict[str, int] = {h.chunk_id: rank + 1 for rank, h in enumerate(vec_hits)}

        candidate_ids = set(bm25_ranks.keys()) | set(vec_ranks.keys())
        if not candidate_ids:
            return []

        # 3. Reciprocal Rank Fusion + calibrated blend score
        max_bm25 = max(bm25_scores.values()) if bm25_scores else 1.0
        combined: List[RetrievedPassage] = []
        for cid in candidate_ids:
            chunk = chunk_map[cid]
            rrf = 0.0
            if cid in bm25_ranks:
                rrf += 1.0 / (rrf_k + bm25_ranks[cid])
            if cid in vec_ranks:
                rrf += 1.0 / (rrf_k + vec_ranks[cid])

            sem = vec_scores.get(cid, 0.0)
            bm_raw = bm25_scores.get(cid, 0.0)
            bm_norm = (bm_raw / max_bm25) if max_bm25 > 0 else 0.0

            if cid in bm25_ranks and cid in vec_ranks:
                method = "hybrid"
            elif cid in bm25_ranks:
                method = "bm25"
            else:
                method = "vector"

            # Blend normalized similarity & BM25 strength so relevance reflects actual match quality
            hybrid_score = min(1.0, max(0.0, 0.50 * sem + 0.35 * bm_norm + 0.15 * min(1.0, rrf * rrf_k / 2.0)))
            combined.append(
                RetrievedPassage(
                    chunk=chunk,
                    hybrid_score=round(hybrid_score, 4),
                    semantic_score=round(sem, 4),
                    bm25_score=round(bm_raw, 4),
                    retrieval_method=method,
                )
            )

        combined.sort(key=lambda p: p.hybrid_score, reverse=True)

        # 4. Near-duplicate detection based on normalized content prefix fingerprint
        seen_fps = set()
        results: List[RetrievedPassage] = []
        for item in combined:
            fp = " ".join(item.chunk.content.lower().split()[:24])
            if fp in seen_fps:
                item.is_duplicate = True
                # Keep duplicate flagged only if room remains; prefer unique passages first
                continue
            seen_fps.add(fp)
            results.append(item)
            if len(results) >= top_k:
                break

        return results
