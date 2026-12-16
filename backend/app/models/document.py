from pydantic import BaseModel, Field
from uuid import uuid4
from datetime import datetime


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
    file_id: str | None = None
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

    @property
    def chunk_id(self) -> str:
        return self.chunk.id

    @property
    def content(self) -> str:
        return self.chunk.content

class DocumentMetadata(BaseModel):

    id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    filename: str
    content_hash: str
    file_type: str
    file_size: int
    chunk_count: int
    created_at: datetime | None = None