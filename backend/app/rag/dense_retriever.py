from backend.app.rag.metadata_filters import MetadataFilters
from dataclasses import dataclass
from backend.app.models.document import DocumentChunk
@dataclass(frozen=True)
class DenseResult:
    chunk: DocumentChunk
    score: float
    @property
    def chunk_id(self) -> str:
        return str(self.chunk.id)
    @property
    def content(self) -> str:
        return self.chunk.content
class DenseRetriever:
    def __init__(
        self,
        embedding_service,
        vector_store,
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
    async def search(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
        file_id: str | None = None,
        page_number: int | None = None,
        threshold: float = -1.0,
        filters: MetadataFilters | None = None,
    ) -> list[DenseResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not query.strip():
            return []
        query_embedding = (
            await self.embedding_service.embed_query(
                query
            )
        )
        results = await self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            threshold=threshold,
            **({"filters": filters} if filters is not None else {}),
            source=source,
            file_id=file_id,
            page_number=page_number,
        )
        return [
            DenseResult(
                chunk=result.chunk,
                score=result.score,
            )
            for result in results
        ]
