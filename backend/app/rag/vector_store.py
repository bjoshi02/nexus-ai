from backend.app.rag.metadata_filters import MetadataFilters
from backend.app.rag.retrieval_contracts import resolve_filters
import numpy as np
from backend.app.models.document import (
    VectorRecord,
    SearchResult
)
from backend.app.repositories.base import VectorStore
class InMemoryVectorStore(VectorStore):
    def __init__(self):
        self._records: dict[str, VectorRecord] = {}
        self._dimension: int | None = None
    @staticmethod
    def cosine_similarity(
        vector_a: list[float],
        vector_b: list[float]
    ) -> float:
        a = np.asarray(vector_a, dtype=float)
        b = np.asarray(vector_b, dtype=float)
        if a.shape != b.shape:
            raise ValueError(
                "Vector dimensions must match"
            )
        denominator = (
            np.linalg.norm(a) * np.linalg.norm(b)
        )
        if denominator == 0:
            return 0.0
        score = np.dot(a, b) / denominator
        return float(np.clip(score, -1.0, 1.0))
    async def add(
        self,
        records: list[VectorRecord]
    ) -> None:
        if not records:
            return
        dimension = (
            self._dimension
            if self._dimension is not None
            else len(records[0].embedding)
        )
        if dimension == 0:
            raise ValueError("Empty embedding")
        for record in records:
            if len(record.embedding) != dimension:
                raise ValueError(
                    "Embedding dimension mismatch"
                )
        self._dimension = dimension
        for record in records:
            self._records[record.chunk.id] = record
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
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not -1.0 <= threshold <= 1.0:
            raise ValueError("Invalid similarity threshold")
        resolved = resolve_filters(
            filters, source=source, file_id=file_id,
            page_number=page_number,
        )
        if not self._records:
            return []
        if len(query_embedding) != self._dimension:
            raise ValueError(
                "Query embedding dimension mismatch"
            )
        results = []
        for record in self._records.values():
            if not resolved.matches(record.chunk):
                continue
            score = self.cosine_similarity(
                query_embedding,
                record.embedding
            )
            if score >= threshold:
                results.append(
                    SearchResult(
                        chunk=record.chunk,
                        score=score
                    )
                )
        results.sort(
            key=lambda result: result.score,
            reverse=True
        )
        return results[:top_k]
    async def count(self) -> int:
        return len(self._records)
    async def clear(self) -> None:
        self._records.clear()
        self._dimension = None
vector_store = InMemoryVectorStore()
