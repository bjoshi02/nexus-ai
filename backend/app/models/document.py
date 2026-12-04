from pydantic import BaseModel, Field
from uuid import uuid4


class Document(BaseModel):

    id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    content: str
    source: str
    page_number: int | None = None


class DocumentChunk(BaseModel):

    id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    document_id: str
    content: str
    source: str
    page_number: int | None = None
    chunk_index: int

class VectorRecord(BaseModel):

    chunk: DocumentChunk
    embedding: list[float]


class SearchResult(BaseModel):

    chunk: DocumentChunk
    score: float