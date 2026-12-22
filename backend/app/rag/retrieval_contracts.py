from typing import Protocol, Sequence

from backend.app.models.document import DocumentChunk
from backend.app.rag.metadata_filters import MetadataFilters


class RetrievalResult(Protocol):

    @property
    def chunk(self) -> DocumentChunk:
        ...

    @property
    def chunk_id(self) -> str:
        ...

    @property
    def content(self) -> str:
        ...

    @property
    def score(self) -> float:
        ...


class Retriever(Protocol):

    async def search(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
        file_id: str | None = None,
        page_number: int | None = None,
        filters: MetadataFilters | None = None,
    ) -> Sequence[RetrievalResult]:
        ...


class DenseRetrieverProtocol(Retriever, Protocol):

    async def search(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
        file_id: str | None = None,
        page_number: int | None = None,
        threshold: float = -1.0,
        filters: MetadataFilters | None = None,
    ) -> Sequence[RetrievalResult]:
        ...


def resolve_filters(
    filters: MetadataFilters | None = None,
    *,
    source: str | None = None,
    file_id: str | None = None,
    page_number: int | None = None,
) -> MetadataFilters:

    values = (
        filters.model_dump()
        if filters is not None
        else {}
    )

    legacy_filters = {
        "source": source,
        "file_id": file_id,
        "page_number": page_number,
    }

    for field, value in legacy_filters.items():

        if value is None:
            continue

        existing = values.get(field)

        if existing is not None and existing != value:

            raise ValueError(
                f"Conflicting filter values for {field}"
            )

        values[field] = value

    return MetadataFilters(**values)