
from abc import ABC, abstractmethod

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
        threshold: float = 0.0
    ) -> list[SearchResult]:
        pass

    @abstractmethod
    async def count(self) -> int:
        pass

    @abstractmethod
    async def clear(self) -> None:
        pass
