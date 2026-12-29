"""Investigation CRUD, execution, citation listing, and PDF/JSON report export endpoints."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response

from app.db.repository import new_id
from app.models.schemas import (
    InvestigationCreateRequest,
    InvestigationDetailOut,
    InvestigationSummaryOut,
)
from app.services.investigation_runner import PIPELINE_STAGES
from app.services.report_generator import generate_json_report, generate_pdf_report

router = APIRouter(prefix="/api", tags=["investigations"])


def _derive_title(question: str, provided: Optional[str]) -> str:
    if provided and provided.strip():
        return provided.strip()[:160]
    cleaned = " ".join(question.strip().split())
    return cleaned[:92] + ("…" if len(cleaned) > 92 else "")


@router.post("/investigations", response_model=InvestigationDetailOut)
async def create_investigation(payload: InvestigationCreateRequest, request: Request) -> InvestigationDetailOut:
    """Create and execute a new investigation asynchronously (returning immediately for live stage polling)."""
    state = request.app.state
    inv_id = new_id("inv")
    title = _derive_title(payload.question, payload.title)
    state.repo.create_investigation(
        inv_id=inv_id,
        title=title,
        question=payload.question,
        ai_answer=payload.ai_answer,
        source_urls=payload.source_urls,
        document_ids=payload.document_ids,
        use_library=payload.use_library,
        use_web_search=payload.use_web_search,
        check_citations=payload.check_citations,
        stage_defs=PIPELINE_STAGES,
    )

    # Launch pipeline task cleanly on the active event loop
    task = asyncio.create_task(state.runner.run(inv_id, mode_preference=payload.mode_preference))
    state.active_tasks.add(task)
    task.add_done_callback(state.active_tasks.discard)

    detail = state.repo.get_investigation_detail(inv_id)
    assert detail is not None
    return detail


@router.post("/investigations/sync", response_model=InvestigationDetailOut)
async def create_investigation_sync(payload: InvestigationCreateRequest, request: Request) -> InvestigationDetailOut:
    """Create and run an investigation synchronously until completion (useful for API/script automation)."""
    state = request.app.state
    inv_id = new_id("inv")
    title = _derive_title(payload.question, payload.title)
    state.repo.create_investigation(
        inv_id=inv_id,
        title=title,
        question=payload.question,
        ai_answer=payload.ai_answer,
        source_urls=payload.source_urls,
        document_ids=payload.document_ids,
        use_library=payload.use_library,
        use_web_search=payload.use_web_search,
        check_citations=payload.check_citations,
        stage_defs=PIPELINE_STAGES,
    )
    await state.runner.run(inv_id, mode_preference=payload.mode_preference)
    detail = state.repo.get_investigation_detail(inv_id)
    assert detail is not None
    return detail


@router.get("/investigations", response_model=List[InvestigationSummaryOut])
async def list_investigations(
    request: Request,
    search: Optional[str] = Query(default=None, max_length=200),
    status: Optional[str] = Query(default=None, max_length=40),
    verdict: Optional[str] = Query(default=None, max_length=40),
    limit: int = Query(default=100, ge=1, le=500),
) -> List[InvestigationSummaryOut]:
    return request.app.state.repo.list_investigations(search=search, status=status, verdict=verdict, limit=limit)


@router.get("/investigations/{inv_id}", response_model=InvestigationDetailOut)
async def get_investigation(inv_id: str, request: Request) -> InvestigationDetailOut:
    detail = request.app.state.repo.get_investigation_detail(inv_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Investigation not found.")
    return detail


@router.delete("/investigations/{inv_id}")
async def delete_investigation(inv_id: str, request: Request):
    deleted = request.app.state.repo.delete_investigation(inv_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Investigation not found.")
    return {"status": "deleted", "id": inv_id}


@router.get("/investigations/{inv_id}/export/json")
async def export_investigation_json(inv_id: str, request: Request) -> Response:
    detail = request.app.state.repo.get_investigation_detail(inv_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Investigation not found.")
    body = generate_json_report(detail)
    return Response(
        content=body,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="veriscan_report_{inv_id}.json"'},
    )


@router.get("/investigations/{inv_id}/export/pdf")
async def export_investigation_pdf(inv_id: str, request: Request) -> Response:
    detail = request.app.state.repo.get_investigation_detail(inv_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Investigation not found.")
    pdf_bytes = generate_pdf_report(detail)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="veriscan_report_{inv_id}.pdf"'},
    )


@router.get("/citations", response_model=List[Dict[str, Any]])
async def list_citations(
    request: Request,
    search: Optional[str] = Query(default=None, max_length=200),
    status: Optional[str] = Query(default=None, max_length=40),
) -> List[Dict[str, Any]]:
    return request.app.state.repo.list_all_citations(search=search, status=status)
