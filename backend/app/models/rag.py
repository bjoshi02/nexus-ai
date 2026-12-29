
from uuid import UUID
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from backend.app.core.config import settings
from backend.app.models.document import TemporalMetadata


class IngestionResponse(BaseModel):
    source: str
    documents_processed: int
    chunks_created: int
    total_vectors: int
    document_id: str | None = None
    duplicate: bool = False


class RAGQueryRequest(BaseModel):

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    question: str = Field(
        min_length=1,
        max_length=5000,
    )

    top_k: int = Field(
        default=settings.RAG_TOP_K,
        ge=1,
        le=10,
    )

    similarity_threshold: float = Field(
        default=settings.RAG_SIMILARITY_THRESHOLD,
        ge=-1.0,
        le=1.0,
    )

    source: str | None = Field(
        default=None,
        max_length=255,
    )

    file_id: UUID | None = None

    page_number: int | None = Field(
        default=None,
        ge=1,
    )


class SourceReference(TemporalMetadata):

    reference_id: int
    file_id: str | None = None
    chunk_id: str
    source: str
    page_number: int | None = None
    content: str
    similarity_score: float | None = None
    lexical_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

    ranks: dict[str, int] = Field(
        default_factory=dict,
    )


class RAGFailureCode(str, Enum):

    EMPTY_KNOWLEDGE_BASE = "empty_knowledge_base"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    TEMPORAL_RESOLUTION_FAILURE = "temporal_resolution_failure"
    INVALID_CITATIONS = "invalid_citations"


class RAGQueryResponse(BaseModel):

    question: str
    answer: str
    sources: list[SourceReference]
    model: str
    provider: str
    failure_code: RAGFailureCode | None = None
