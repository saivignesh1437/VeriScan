"""Unit tests for BM25, local embeddings, Qdrant vector store, and hybrid RRF retrieval."""

from pathlib import Path

from app.db.database import Database
from app.db.repository import Repository, new_id
from app.models.schemas import DocumentStatus
from app.services.bm25_index import BM25Index
from app.services.document_parser import chunk_pages, PageText
from app.services.embeddings import EmbeddingService
from app.services.retrieval import HybridRetriever
from app.services.vector_store import VectorStore


def test_bm25_ranks_relevant_passage_first():
    idx = BM25Index()
    idx.build([
        ("c1", "The Eiffel Tower is located in Paris, France and opened in 1889."),
        ("c2", "Global solar photovoltaic installations accounted for 73% of renewable additions in 2024."),
        ("c3", "Quantum computers manipulate qubits using superposition and entanglement."),
    ])
    hits = idx.search("solar photovoltaic 2024 renewable", top_k=2)
    assert hits
    assert hits[0].chunk_id == "c2"


def test_hybrid_retriever_qdrant_local_persistence(tmp_path: Path):
    db = Database(tmp_path / "r.db")
    repo = Repository(db)
    embedder = EmbeddingService(backend="local-tfidf")
    vstore = VectorStore(tmp_path / "qdrant", dimension=embedder.dimension)
    try:
        retriever = HybridRetriever(repo, embedder, vstore)
        doc_id = new_id("doc")
        repo.create_document(
            doc_id=doc_id,
            filename="energy.txt",
            original_filename="energy.txt",
            file_path="energy.txt",
            file_type="txt",
            file_size_bytes=100,
            sha256="abc123",
            status=DocumentStatus.INDEXED,
        )
        chunks = chunk_pages([
            PageText(1, "In 2024, India added 24.5 GW of solar capacity, surpassing its prior annual record."),
            PageText(2, "NIST AI Risk Management Framework was released in January 2023."),
        ])
        repo.replace_document_chunks(doc_id, chunks)
        repo.update_document_status(doc_id, DocumentStatus.INDEXED, page_count=2, chunk_count=len(chunks))
        retriever.index_document_chunks(doc_id, chunks, "energy.txt")

        results = retriever.retrieve("India 24.5 GW solar capacity 2024", top_k=2)
        assert results
        assert "24.5 GW" in results[0].chunk.content
        assert results[0].chunk.page_number == 1
        assert results[0].retrieval_method == "hybrid"
    finally:
        vstore.close()
