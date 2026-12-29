"""VeriScan FastAPI application entrypoint."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api import demo, documents, health, investigations, verify
from app.config import PROJECT_ROOT, Settings, get_settings
from app.db.database import Database
from app.db.repository import Repository
from app.logging_config import configure_logging
from app.services.ai_providers import AIProviderManager
from app.services.embeddings import EmbeddingService
from app.services.evidence_retriever import OnlineEvidenceRetriever
from app.services.investigation_runner import InvestigationRunner
from app.services.llm_client import GeminiClient
from app.services.retrieval import HybridRetriever
from app.services.vector_store import VectorStore
from app.services.verifier import VerificationEngine
from app.services.web_research import WebResearchClient

logger = logging.getLogger(__name__)


def create_app(custom_settings: Optional[Settings] = None) -> FastAPI:
    settings = custom_settings or get_settings()
    settings.ensure_directories()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.started_at = time.time()
        app.state.settings = settings
        app.state.db = Database(settings.db_path)
        app.state.repo = Repository(app.state.db)
        app.state.embedder = EmbeddingService(
            backend=settings.embedding_backend,
            model_name=settings.embedding_model,
            allow_download=settings.allow_model_download,
        )
        app.state.vector_store = VectorStore(
            storage_path=settings.qdrant_path,
            dimension=app.state.embedder.dimension,
        )
        app.state.retriever = HybridRetriever(
            repo=app.state.repo,
            embedder=app.state.embedder,
            vector_store=app.state.vector_store,
        )
        app.state.gemini = GeminiClient(settings)
        app.state.providers = AIProviderManager(settings)
        app.state.web_client = WebResearchClient(settings)
        app.state.online_retriever = OnlineEvidenceRetriever(settings, app.state.web_client)
        app.state.verifier = VerificationEngine(
            settings=settings,
            repo=app.state.repo,
            providers=app.state.providers,
            online_retriever=app.state.online_retriever,
            local_retriever=app.state.retriever,
        )
        app.state.runner = InvestigationRunner(
            settings=settings,
            repo=app.state.repo,
            retriever=app.state.retriever,
            gemini=app.state.gemini,
            web_client=app.state.web_client,
        )
        app.state.active_tasks = set()
        # Apply saved runtime settings overrides
        saved_provider = app.state.repo.get_setting("ai_provider")
        if saved_provider in {"gemini", "groq"}:
            settings.ai_provider = saved_provider
        saved_model = app.state.repo.get_setting("gemini_model")
        if saved_model:
            settings.gemini_model = saved_model
        saved_groq = app.state.repo.get_setting("groq_model")
        if saved_groq:
            settings.groq_model = saved_groq
        saved_online = app.state.repo.get_setting("enable_online_search")
        if isinstance(saved_online, bool):
            settings.enable_online_search = saved_online

        logger.info(
            "VeriScan v2 started (provider=%s, gemini=%s, groq=%s, online_search=%s, tavily=%s)",
            settings.ai_provider,
            settings.gemini_configured,
            settings.groq_configured,
            settings.enable_online_search,
            settings.tavily_configured,
        )
        try:
            yield
        finally:
            for task in list(app.state.active_tasks):
                task.cancel()
            app.state.vector_store.close()
            logger.info("VeriScan shutdown complete.")

    app = FastAPI(
        title="VeriScan API",
        version=settings.app_version,
        description=settings.app_tagline,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def safe_global_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred. Please check server logs."},
        )

    app.include_router(health.router)
    app.include_router(verify.router)
    app.include_router(documents.router)
    app.include_router(investigations.router)
    app.include_router(demo.router)

    # Serve built React frontend in single-port mode if available
    dist_dir = PROJECT_ROOT / "frontend" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                return JSONResponse(status_code=404, content={"detail": "API endpoint not found."})
            candidate = (dist_dir / full_path).resolve()
            try:
                candidate.relative_to(dist_dir.resolve())
                if candidate.is_file():
                    return FileResponse(str(candidate))
            except ValueError:
                pass
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()
