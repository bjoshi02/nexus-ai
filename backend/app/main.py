import logging

from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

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
from backend.app.database.connection import database
from backend.app.services.embedding_service import embedding_service
from backend.app.services.llm_service import llm_service


configure_logging()

logger = logging.getLogger("nexusai.http")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await database.connect()

        if settings.AGENT_ENGINE == "langgraph":
            await checkpoint_manager.connect()

        yield

    finally:
        try:
            await checkpoint_manager.close()
        finally:
            await database.close()
            await embedding_service.close()
            await llm_service.client.close()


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
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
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

    status_code = (
        200 if report["status"] == "UP" else 503
    )

    return JSONResponse(
        status_code=status_code,
        content=report,
    )


@app.get("/metrics", include_in_schema=False)
async def metrics():
    """Expose Prometheus metrics for scraping."""
    return Response(
        content=generate_latest(METRICS_REGISTRY),
        media_type=CONTENT_TYPE_LATEST,
    )
