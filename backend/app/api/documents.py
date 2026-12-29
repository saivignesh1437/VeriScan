"""Document upload, processing, indexing, search, and management endpoints."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from app.db.repository import new_id
from app.models.schemas import (
    DocumentChunkOut,
    DocumentOut,
    DocumentSearchRequest,
    DocumentSearchResponse,
    DocumentStatus,
)
from app.security import ensure_within_directory, sanitize_filename, validate_upload_extension
from app.services.document_parser import DocumentParseError, chunk_pages, compute_sha256, parse_document

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/documents", tags=["documents"])


def ingest_bytes_as_document(
    state,
    *,
    raw_bytes: bytes,
    original_filename: str,
    is_synthetic_demo: bool = False,
) -> DocumentOut:
    """Safely persist, parse, chunk, store in SQLite, and vector-index a document."""
    settings = state.settings
    repo = state.repo
    retriever = state.retriever

    safe_name = sanitize_filename(original_filename)
    ok, ext_or_err = validate_upload_extension(safe_name)
    if not ok:
        raise HTTPException(status_code=400, detail=ext_or_err)

    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail=f"Uploaded file '{safe_name}' is empty (0 bytes).")
    if len(raw_bytes) > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File '{safe_name}' exceeds maximum size limit of {settings.max_upload_size_mb} MB.",
        )

    sha = compute_sha256(raw_bytes)
    existing = repo.find_document_by_sha256(sha)
    if existing is not None:
        return existing

    doc_id = new_id("doc")
    stored_name = f"{doc_id}_{safe_name}"
    target_path = ensure_within_directory(settings.upload_dir, settings.upload_dir / stored_name)
    target_path.write_bytes(raw_bytes)

    file_type = ext_or_err.lstrip(".")
    repo.create_document(
        doc_id=doc_id,
        filename=stored_name,
        original_filename=safe_name,
        file_path=str(target_path),
        file_type=file_type,
        file_size_bytes=len(raw_bytes),
        sha256=sha,
        status=DocumentStatus.PROCESSING,
        is_synthetic_demo=is_synthetic_demo,
    )

    try:
        pages, meta = parse_document(target_path, file_type)
        chunks = chunk_pages(pages)
        if not chunks:
            raise DocumentParseError("Document produced zero indexable text chunks.")
        repo.replace_document_chunks(doc_id, chunks)
        retriever.index_document_chunks(doc_id, chunks, safe_name)
        meta["prompt_injection_chunks"] = sum(1 for c in chunks if c.get("prompt_injection_flagged"))
        repo.update_document_status(
            doc_id,
            DocumentStatus.INDEXED,
            page_count=len(pages),
            chunk_count=len(chunks),
            metadata=meta,
        )
    except DocumentParseError as exc:
        repo.update_document_status(doc_id, DocumentStatus.FAILED, error_message=str(exc))
        doc = repo.get_document(doc_id)
        assert doc is not None
        return doc
    except Exception as exc:
        logger.exception("Unexpected error ingesting document %s", doc_id)
        repo.update_document_status(doc_id, DocumentStatus.FAILED, error_message=f"Processing error: {type(exc).__name__}")
        doc = repo.get_document(doc_id)
        assert doc is not None
        return doc

    doc = repo.get_document(doc_id)
    assert doc is not None
    return doc


@router.post("/upload", response_model=List[DocumentOut])
async def upload_documents(request: Request, files: List[UploadFile] = File(...)) -> List[DocumentOut]:
    state = request.app.state
    max_docs = state.settings.max_documents_per_request
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    if len(files) > max_docs:
        raise HTTPException(status_code=400, detail=f"Maximum {max_docs} documents per upload request.")

    uploaded: List[DocumentOut] = []
    for f in files:
        raw = await f.read(state.settings.max_upload_size_bytes + 1)
        doc = ingest_bytes_as_document(state, raw_bytes=raw, original_filename=f.filename or "document.txt")
        uploaded.append(doc)
    return uploaded


@router.get("", response_model=List[DocumentOut])
async def list_documents(request: Request, search: Optional[str] = Query(default=None, max_length=200)) -> List[DocumentOut]:
    return request.app.state.repo.list_documents(search=search)


@router.get("/{doc_id}", response_model=DocumentOut)
async def get_document(doc_id: str, request: Request) -> DocumentOut:
    doc = request.app.state.repo.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return doc


@router.get("/{doc_id}/chunks", response_model=List[DocumentChunkOut])
async def get_document_chunks(doc_id: str, request: Request) -> List[DocumentChunkOut]:
    doc = request.app.state.repo.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return request.app.state.repo.get_document_chunks(doc_id)


@router.post("/search", response_model=DocumentSearchResponse)
async def search_documents(payload: DocumentSearchRequest, request: Request) -> DocumentSearchResponse:
    state = request.app.state
    passages = state.retriever.retrieve(payload.query, top_k=payload.top_k, document_ids=payload.document_ids)
    hits: List[DocumentChunkOut] = []
    for p in passages:
        item = p.chunk.model_copy(update={"score": p.hybrid_score, "retrieval_method": p.retrieval_method})
        hits.append(item)
    return DocumentSearchResponse(
        query=payload.query,
        method=f"hybrid_rrf ({state.vector_store.backend} + bm25)",
        total_hits=len(hits),
        hits=hits,
    )


@router.delete("/{doc_id}")
async def delete_document(doc_id: str, request: Request):
    state = request.app.state
    file_path_str = state.repo.get_document_file_path(doc_id)
    deleted = state.repo.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    state.retriever.delete_document(doc_id)
    if file_path_str:
        p = Path(file_path_str)
        try:
            safe_p = ensure_within_directory(state.settings.upload_dir, p)
            if safe_p.exists():
                safe_p.unlink()
        except Exception:
            pass
    return {"status": "deleted", "id": doc_id}
