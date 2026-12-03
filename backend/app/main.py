from contextlib import asynccontextmanager
from fastapi import FastAPI

from backend.app.api.chat import router as chat_router
from backend.app.services.llm_service import llm_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await llm_service.client.close()


app = FastAPI(
    title="NexusAI",
    description="Agentic RAG and AI Automation Platform",
    version="0.1.0",
    lifespan=lifespan
)

app.include_router(chat_router)


@app.get("/health")
async def health_check():

    return {
        "status": "UP",
        "application": "NexusAI",
        "version": "0.1.0"
    }