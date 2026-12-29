"""Integration tests covering SQLite repository transactions and the full 7-stage pipeline."""

from pathlib import Path

import pytest

from app.db.database import Database
from app.db.repository import Repository, new_id
from app.models.schemas import InvestigationStatus, StageStatus, Verdict
from app.services.document_parser import chunk_pages, parse_document
from app.services.embeddings import EmbeddingService
from app.services.investigation_runner import InvestigationRunner, PIPELINE_STAGES
from app.services.llm_client import GeminiClient
from app.services.retrieval import HybridRetriever
from app.services.vector_store import VectorStore
from app.services.web_research import WebResearchClient
from conftest import make_simple_pdf_bytes


def test_database_cascade_delete_and_settings(tmp_path: Path):
    db = Database(tmp_path / "int.db")
    repo = Repository(db)
    repo.set_setting("gemini_model", "gemini-2.5-pro")
    assert repo.get_setting("gemini_model") == "gemini-2.5-pro"

    inv_id = new_id("inv")
    repo.create_investigation(
        inv_id=inv_id,
        title="Cascade Test",
        question="Test?",
        ai_answer="Answer is 42.",
        source_urls=[],
        document_ids=[],
        use_library=True,
        use_web_search=False,
        check_citations=False,
        stage_defs=PIPELINE_STAGES,
    )
    assert repo.get_investigation_detail(inv_id) is not None
    assert repo.delete_investigation(inv_id) is True
    assert repo.get_investigation_detail(inv_id) is None


@pytest.mark.asyncio
async def test_full_pdf_to_verdict_pipeline_integration(test_settings, tmp_path: Path):
    db = Database(test_settings.db_path)
    repo = Repository(db)
    embedder = EmbeddingService(backend="local-tfidf")
    vstore = VectorStore(test_settings.qdrant_path, dimension=embedder.dimension)
    try:
        retriever = HybridRetriever(repo, embedder, vstore)
        gemini = GeminiClient(test_settings)
        web = WebResearchClient(test_settings)
        runner = InvestigationRunner(test_settings, repo, retriever, gemini, web)

        # Ingest real PDF
        pdf_path = tmp_path / "evidence.pdf"
        pdf_path.write_bytes(
            make_simple_pdf_bytes([
                "In 2024, global renewable electricity capacity reached 3,870 GW, up 13.8% compared to 2023. "
                "Solar PV accounted for 73% of net additions in 2024."
            ])
        )
        pages, _ = parse_document(pdf_path, "pdf")
        chunks = chunk_pages(pages)
        doc_id = new_id("doc")
        from app.models.schemas import DocumentStatus

        repo.create_document(
            doc_id=doc_id,
            filename="evidence.pdf",
            original_filename="evidence.pdf",
            file_path=str(pdf_path),
            file_type="pdf",
            file_size_bytes=pdf_path.stat().st_size,
            sha256="deadbeef",
            status=DocumentStatus.INDEXED,
        )
        repo.replace_document_chunks(doc_id, chunks)
        repo.update_document_status(doc_id, DocumentStatus.INDEXED, page_count=1, chunk_count=len(chunks))
        retriever.index_document_chunks(doc_id, chunks, "evidence.pdf")

        # Run full pipeline
        inv_id = new_id("inv")
        repo.create_investigation(
            inv_id=inv_id,
            title="Integration Audit",
            question="How much renewable capacity was there in 2024?",
            ai_answer=(
                "In 2024, global renewable electricity capacity reached 3,870 GW. "
                "Solar PV accounted for 95% of net additions in 2024. "
                "In my opinion, solar is the finest technology ever built."
            ),
            source_urls=[],
            document_ids=[doc_id],
            use_library=True,
            use_web_search=False,
            check_citations=True,
            stage_defs=PIPELINE_STAGES,
        )
        await runner.run(inv_id, mode_preference="local")
        detail = repo.get_investigation_detail(inv_id)
        assert detail is not None
        assert detail.status == InvestigationStatus.COMPLETED
        assert all(st.status in {StageStatus.COMPLETED, StageStatus.SKIPPED} for st in detail.stages)
        assert detail.total_claims == 3
        verdicts = [c.verdict for c in detail.claims]
        assert Verdict.SUPPORTED in verdicts
        assert Verdict.REFUTED in verdicts
        assert Verdict.NOT_INDEPENDENTLY_VERIFIABLE in verdicts
    finally:
        vstore.close()
