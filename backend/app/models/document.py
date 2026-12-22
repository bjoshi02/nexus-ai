from datetime import date, datetime
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


class TemporalMetadata(BaseModel):

    document_family: str | None = None
    version: str | None = None

    effective_from: date | None = None
    effective_to: date | None = None

    @model_validator(mode="after")
    def validate_effective_period(self):

        if self.effective_to is not None:

            if self.effective_from is None:
                raise ValueError(
                    "effective_from is required "
                    "when effective_to is provided"
                )

            if self.effective_to <= self.effective_from:
                raise ValueError(
                    "effective_to must be after "
                    "effective_from"
                )

        return self

    @property
    def is_temporal(self) -> bool:
        return self.effective_from is not None

    def is_effective_on(self, target_date: date) -> bool:

        if self.effective_from is None:
            return False

        return (
            self.effective_from <= target_date
            and (
                self.effective_to is None
                or target_date < self.effective_to
            )
        )

    def overlaps_period(
        self,
        start: date,
        end: date,
    ) -> bool:

        if end <= start:
            raise ValueError(
                "Period end must be after start"
            )

        if self.effective_from is None:
            return False

        return (
            self.effective_from < end
            and (
                self.effective_to is None
                or self.effective_to > start
            )
        )


class Document(BaseModel):

    id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    content: str
    source: str
    page_number: int | None = None


class DocumentChunk(TemporalMetadata):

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


class DocumentMetadata(TemporalMetadata):

    id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    filename: str
    content_hash: str
    file_type: str
    file_size: int
    chunk_count: int

    created_at: datetime | None = None