from backend.app.rag.metadata_filters import MetadataFilters
from abc import ABC, abstractmethod
from backend.app.models.document import DocumentMetadata
from backend.app.models.document import (
    VectorRecord,
    SearchResult
)
class VectorStore(ABC):
    @abstractmethod
    async def add(
        self,
        records: list[VectorRecord]
    ) -> None:
        pass
    @abstractmethod
    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 3,
        threshold: float = 0.0,
        source: str | None = None,
        file_id: str | None = None,
        page_number: int | None = None,
        filters: MetadataFilters | None = None,
    ) -> list[SearchResult]:
        pass
    @abstractmethod
    async def count(self) -> int:
        pass
    @abstractmethod
    async def clear(self) -> None:
        pass
class DocumentVectorStore(VectorStore):
    @abstractmethod
    async def find_document_by_hash(
        self,
        content_hash: str
    ) -> DocumentMetadata | None:
        pass
    @abstractmethod
    async def save_document(
        self,
        document: DocumentMetadata,
        records: list[VectorRecord]
    ) -> bool:
        pass
    @abstractmethod
    async def list_documents(
        self,
        limit: int = 100,
        offset: int = 0
    ) -> list[DocumentMetadata]:
        pass
    @abstractmethod
    async def delete_document(
        self,
        file_id: str
    ) -> bool:
        pass
