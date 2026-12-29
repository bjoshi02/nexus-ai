
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.api.chat import router as chat_router
from backend.app.api.rag import router as rag_router
from backend.app.api.agent import router as agent_router

from backend.app.core.api_errors import (
    http_exception_handler,
    validation_exception_handler,
    unhandled_exception_handler,
)

from backend.app.services.llm_service import llm_service
from backend.app.services.embedding_service import (
    embedding_service,
)

from backend.app.database.connection import database
from backend.app.core.config import settings

from backend.app.agents.graph.checkpoint import (
    checkpoint_manager,
)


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

    response = await call_next(request)

    response.headers["X-Request-ID"] = request_id

    return response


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
async def health_check():

    return {
        "status": "UP",
        "application": "NexusAI",
        "version": "0.1.0",
    }
