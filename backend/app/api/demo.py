"""Endpoint to load clearly labeled synthetic demo documents and investigation."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.api.documents import ingest_bytes_as_document
from app.db.repository import new_id
from app.demo_data.synthetic_seed import SYNTHETIC_DOCUMENTS, SYNTHETIC_INVESTIGATION
from app.services.investigation_runner import PIPELINE_STAGES

router = APIRouter(prefix="/api/demo", tags=["demo"])


@router.post("/seed")
async def seed_synthetic_demo(request: Request):
    """Ingest synthetic demo documents and run one labeled sample investigation."""
    state = request.app.state
    docs = []
    for item in SYNTHETIC_DOCUMENTS:
        doc = ingest_bytes_as_document(
            state,
            raw_bytes=item["content"].encode("utf-8"),
            original_filename=item["filename"],
            is_synthetic_demo=True,
        )
        docs.append(doc)

    # Check if synthetic investigation already exists
    existing = [i for i in state.repo.list_investigations(limit=100) if i.is_synthetic_demo]
    if existing:
        detail = state.repo.get_investigation_detail(existing[0].id)
        return {
            "status": "already_seeded",
            "label": "SYNTHETIC DEMO DATA",
            "documents": docs,
            "investigation": detail,
        }

    inv_id = new_id("inv")
    state.repo.create_investigation(
        inv_id=inv_id,
        title=SYNTHETIC_INVESTIGATION.title or "[SYNTHETIC DEMO] Audit",
        question=SYNTHETIC_INVESTIGATION.question,
        ai_answer=SYNTHETIC_INVESTIGATION.ai_answer,
        source_urls=SYNTHETIC_INVESTIGATION.source_urls,
        document_ids=[d.id for d in docs],
        use_library=True,
        use_web_search=False,
        check_citations=True,
        stage_defs=PIPELINE_STAGES,
        is_synthetic_demo=True,
    )
    await state.runner.run(inv_id, mode_preference="local")
    detail = state.repo.get_investigation_detail(inv_id)
    return {
        "status": "seeded",
        "label": "SYNTHETIC DEMO DATA",
        "documents": docs,
        "investigation": detail,
    }
