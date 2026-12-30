import logging
from contextlib import asynccontextmanager
from math import ceil
from time import perf_counter
from uuid import uuid4

from backend.app.database.migrations import migration_runner

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.agents.graph.checkpoint import checkpoint_manager
from backend.app.api.agent import router as agent_router
from backend.app.api.chat import router as chat_router
from backend.app.api.rag import router as rag_router
from backend.app.core.api_errors import (
    http_exception_handler,
    unhandled_exception_handler,
    validation_exception_handler,
)
from backend.app.core.config import settings
from backend.app.core.health_checks import readiness_report
from backend.app.core.observability import (
    METRICS_REGISTRY,
    configure_logging,
    record_http_request,
    request_id_context,
)
from backend.app.core.rate_limiter import (
    RATE_LIMITS,
    classify_request,
    rate_limiter,
)
from backend.app.database.connection import database
from backend.app.services.embedding_service import embedding_service
from backend.app.services.llm_service import (
    agent_llm_service,
    llm_service,
)


configure_logging()

logger = logging.getLogger("nexusai.http")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await database.connect()
        await migration_runner.run()
        if settings.AGENT_ENGINE == "langgraph":
            await checkpoint_manager.connect()
        yield
    finally:
        try:
            await checkpoint_manager.close()
        finally:
            try:
                await database.close()
            finally:
                try:
                    await embedding_service.close()
                finally:
                    try:
                        await llm_service.close()
                    finally:
                        await agent_llm_service.close()


app = FastAPI(
    title="NexusAI",
    description="Agentic RAG and AI Automation Platform",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_exception_handler(
    StarletteHTTPException,
    http_exception_handler,
)
app.add_exception_handler(
    RequestValidationError,
    validation_exception_handler,
)
app.add_exception_handler(
    Exception,
    unhandled_exception_handler,
)


def security_error(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)

    response_headers = headers or {}
    if request_id:
        response_headers["X-Request-ID"] = request_id

    return JSONResponse(
        status_code=status_code,
        headers=response_headers,
        content={
            "error": {
                "code": code,
                "message": message,
                "details": [],
                "request_id": request_id,
            }
        },
    )


@app.middleware("http")
async def request_context_middleware(
    request: Request,
    call_next,
):
    request_id = str(uuid4())
    request.state.request_id = request_id

    context_token = request_id_context.set(request_id)
    started_at = perf_counter()
    status_code = 500

    try:
        path = request.url.path
        method = request.method

        # Do not expose operational metrics publicly in production.
        if (
            settings.ENVIRONMENT == "production"
            and path == "/metrics"
        ):
            response = security_error(
                request,
                404,
                "NOT_FOUND",
                "Not found",
            )
            status_code = response.status_code
            return response

        # The public demo uses a preloaded shared knowledge base.
        # Document mutations require a future authenticated admin path.
        protected_mutations = {
            ("POST", "/api/v1/rag/ingest"),
            ("DELETE", "/api/v1/rag/index"),
        }

        is_document_delete = (
            method == "DELETE"
            and path.startswith("/api/v1/rag/documents/")
        )

        if (
            settings.ENVIRONMENT == "production"
            and (
                (method, path) in protected_mutations
                or is_document_delete
            )
        ):
            response = security_error(
                request,
                403,
                "FORBIDDEN",
                "This operation is disabled in production.",
            )
            status_code = response.status_code
            return response

        # Apply endpoint-specific limits to expensive operations.
        category = classify_request(method, path)

        if category:
            limit, window_seconds = RATE_LIMITS[category]
            client_ip = (
                request.client.host
                if request.client
                else "unknown"
            )

            allowed, retry_after = rate_limiter.check(
                key=(client_ip, category),
                limit=limit,
                window_seconds=window_seconds,
            )

            if not allowed:
                response = security_error(
                    request,
                    429,
                    "RATE_LIMITED",
                    "Too many requests. Please try again later.",
                    headers={"Retry-After": str(retry_after)},
                )
                status_code = response.status_code
                return response

        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response

    finally:
        duration_seconds = perf_counter() - started_at
        duration_ms = round(duration_seconds * 1000, 2)

        route_object = request.scope.get("route")
        route = getattr(route_object, "path", "unmatched")

        try:
            record_http_request(
                method=request.method,
                route=route,
                status_code=status_code,
                duration_seconds=duration_seconds,
            )

            logger.info(
                "HTTP request completed",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                },
            )
        finally:
            request_id_context.reset(context_token)


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Accept", "Content-Type", "X-Request-ID"],
    expose_headers=["X-Request-ID", "Retry-After"],
)


app.include_router(chat_router)
app.include_router(rag_router)
app.include_router(agent_router)


@app.get("/health")
@app.get("/health/live")
async def health_check():
    """Liveness: confirms the API process is running."""
    return {
        "status": "UP",
        "application": "NexusAI",
        "version": "0.1.0",
    }


@app.get("/health/ready")
async def readiness_check():
    """Readiness: verifies critical application dependencies."""
    report = await readiness_report()
    status_code = 200 if report["status"] == "UP" else 503

    return JSONResponse(
        status_code=status_code,
        content=report,
    )


@app.get("/metrics", include_in_schema=False)
async def metrics():
    """Expose Prometheus metrics in development environments."""
    return Response(
        content=generate_latest(METRICS_REGISTRY),
        media_type=CONTENT_TYPE_LATEST,
    )
