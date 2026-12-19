from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.chat import router as chat_router
from backend.app.api.rag import router as rag_router
from backend.app.api.agent import router as agent_router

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


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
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