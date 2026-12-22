"""FastAPI application factory and routes.

Error contract: every error response is ``{"error": {"code", "message", "details"}}`` with a
stable ``code`` (see policylens.errors). Internal exceptions never leak stack traces.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import date
from pathlib import PurePath
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from policylens.api.schemas import (
    CompareRequest,
    CompareResponse,
    DocumentDetail,
    ErrorResponse,
    MetaResponse,
    QueryRequest,
    ReadyResponse,
)
from policylens.config import Settings, get_settings
from policylens.domain.models import DocumentVersionInfo, Role, RunResult
from policylens.errors import (
    InvalidInputError,
    NotFoundError,
    PayloadTooLargeError,
    PolicyLensError,
    ProviderError,
)
from policylens.ingestion.index import IngestResult
from policylens.ingestion.parser import parse_document
from policylens.services.container import Services, build_services

log = logging.getLogger("policylens.api")

_DOC_ID_RE = re.compile(r"^[A-Z]{2,4}-\d{3}@v\d{1,3}$")
_RUN_ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_EVAL_ID_RE = re.compile(r"^eval-\d{8}T\d{6}Z-[0-9a-f]{6}$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]")


def get_services(request: Request) -> Services:
    svc: Services = request.app.state.services
    return svc


Svc = Annotated[Services, Depends(get_services)]


class ServerBusyError(PolicyLensError):
    code = "server_busy"
    http_status = 503


def _error(
    status: int, code: str, message: str, details: dict[str, Any] | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "details": details or {}}},
    )


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    settings = settings or get_settings()
    query_slots = threading.BoundedSemaphore(settings.max_concurrent_queries)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned = services is None
        app.state.services = services or build_services(settings)
        try:
            yield
        finally:
            if owned:
                app.state.services.close()

    app = FastAPI(
        title="PolicyLens API",
        version="0.1.0",
        description=(
            "Grounded, version-aware answers over a fictional policy corpus. "
            "Roles are simulated for the demo; there is no authentication."
        ),
        lifespan=lifespan,
        responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    )

    @app.exception_handler(PolicyLensError)
    async def _domain_error(_: Request, exc: PolicyLensError) -> JSONResponse:
        if isinstance(exc, ProviderError):
            log.warning("provider error: %s", exc.message)
        return _error(exc.http_status, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        fields = [{"loc": [str(p) for p in e["loc"]], "msg": e["msg"]} for e in exc.errors()]
        return _error(422, "invalid_input", "request validation failed", {"fields": fields})

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        # Framework errors (unknown route, wrong method) use the same envelope as ours.
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return _error(exc.status_code, code, str(exc.detail))

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error")
        return _error(500, "internal_error", "unexpected server error")

    @contextmanager
    def query_slot() -> Iterator[None]:
        # Bound concurrent pipeline runs (each may make several provider calls in live mode).
        if not query_slots.acquire(timeout=10):
            raise ServerBusyError("too many concurrent questions; retry shortly")
        try:
            yield
        finally:
            query_slots.release()

    # --- probes ------------------------------------------------------------------------------

    @app.get("/healthz", tags=["ops"])
    def healthz() -> dict[str, str]:
        """Liveness: the process is up. Does not touch storage."""
        return {"status": "ok"}

    @app.get("/readyz", tags=["ops"], response_model=ReadyResponse)
    def readyz(svc: Svc) -> JSONResponse:
        """Readiness: index seeded and vector index consistent with the SQLite catalog."""
        chunks = svc.repo.count_chunks()
        vectors = svc.index.vectors.count()
        problems = []
        if chunks == 0:
            problems.append("index is empty: run `policylens seed`")
        if vectors != chunks:
            problems.append(
                f"vector index out of sync ({vectors} vs {chunks}): run `policylens sync`"
            )
        body = ReadyResponse(
            ready=not problems,
            mode=settings.execution_mode,
            generator=svc.generator.label,
            embedder=svc.index.embedder.model_id,
            reranker=svc.query.reranker_name,
            documents=len(svc.repo.list_documents()),
            chunks=chunks,
            vectors=vectors,
            scenario_date=settings.scenario_date,
            problems=problems,
        )
        return JSONResponse(
            status_code=200 if body.ready else 503, content=body.model_dump(mode="json")
        )

    @app.get("/meta", tags=["ops"], response_model=MetaResponse)
    def meta(svc: Svc) -> MetaResponse:
        return MetaResponse(
            mode=settings.execution_mode,
            scenario_date=settings.scenario_date,
            roles=[r.value for r in Role],
            max_question_chars=settings.max_question_chars,
            max_rewrites=settings.max_rewrites,
            allow_uploads=settings.allow_uploads,
            max_upload_bytes=settings.max_upload_bytes,
            config=svc.query.config_snapshot("advanced"),
        )

    # --- documents ---------------------------------------------------------------------------

    @app.get("/documents", tags=["documents"], response_model=list[DocumentVersionInfo])
    def list_documents(
        svc: Svc, as_of: Annotated[date | None, Query()] = None
    ) -> list[DocumentVersionInfo]:
        return svc.index.catalog(as_of or settings.scenario_date)

    @app.get("/documents/{doc_version_id}", tags=["documents"], response_model=DocumentDetail)
    def get_document(
        doc_version_id: str, svc: Svc, as_of: Annotated[date | None, Query()] = None
    ) -> DocumentDetail:
        if not _DOC_ID_RE.match(doc_version_id):
            raise InvalidInputError("document id must look like LV-100@v2")
        info = next(
            (
                d
                for d in svc.index.catalog(as_of or settings.scenario_date)
                if d.doc_version_id == doc_version_id
            ),
            None,
        )
        if info is None:
            raise NotFoundError(f"document {doc_version_id} not found")
        return DocumentDetail(document=info, chunks=svc.repo.list_chunks(doc_version_id))

    @app.post("/ingest", tags=["documents"], response_model=IngestResult)
    async def ingest(svc: Svc, file: Annotated[UploadFile, File()]) -> IngestResult:
        """Ingest one .md/.txt/.pdf policy (local demo only). Idempotent per content hash."""
        if not settings.allow_uploads:
            raise InvalidInputError("uploads are disabled (POLICYLENS_ALLOW_UPLOADS=false)")
        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise PayloadTooLargeError(
                f"file exceeds {settings.max_upload_bytes} bytes",
                details={"max_bytes": settings.max_upload_bytes},
            )
        if not data:
            raise InvalidInputError("uploaded file is empty")
        # Keep only a safe basename: the name is used for display and type sniffing, never as a
        # filesystem path, so traversal sequences are stripped rather than interpreted.
        name = _SAFE_NAME_RE.sub("_", PurePath(file.filename or "upload").name)[:120]
        doc = parse_document(data, name)
        return svc.index.ingest(doc)

    # --- questions -----------------------------------------------------------------------------

    @app.post("/query", tags=["questions"], response_model=RunResult)
    def query(req: QueryRequest, svc: Svc) -> RunResult:
        with query_slot():
            return svc.query.ask(
                req.question, role=req.role, as_of=req.as_of, pipeline=req.pipeline
            )

    @app.post("/compare", tags=["questions"], response_model=CompareResponse)
    def compare(req: CompareRequest, svc: Svc) -> CompareResponse:
        with query_slot():
            runs = svc.query.compare(req.question, role=req.role, as_of=req.as_of)
        return CompareResponse(baseline=runs["baseline"], advanced=runs["advanced"])

    @app.get("/runs", tags=["questions"])
    def list_runs(
        svc: Svc, limit: Annotated[int, Query(ge=1, le=100)] = 20
    ) -> list[dict[str, str]]:
        return svc.repo.list_runs(limit)

    @app.get("/runs/{run_id}", tags=["questions"], response_model=RunResult)
    def get_run(run_id: str, svc: Svc) -> RunResult:
        if not _RUN_ID_RE.match(run_id):
            raise InvalidInputError("run id must be a UUID")
        run = svc.repo.get_run(run_id)
        if run is None:
            raise NotFoundError(f"run {run_id} not found")
        return run

    # --- evaluation ----------------------------------------------------------------------------

    @app.get("/eval-runs", tags=["evaluation"])
    def list_eval_runs(svc: Svc) -> list[dict[str, str]]:
        return svc.repo.list_eval_runs()

    @app.get("/eval-runs/{eval_id}", tags=["evaluation"])
    def get_eval_run(eval_id: str, svc: Svc) -> dict[str, object]:
        if not _EVAL_ID_RE.match(eval_id):
            raise InvalidInputError("invalid evaluation id")
        report = svc.repo.get_eval_run(eval_id)
        if report is None:
            raise NotFoundError(f"evaluation {eval_id} not found")
        return report

    return app
