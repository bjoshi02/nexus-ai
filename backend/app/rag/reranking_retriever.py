from backend.app.rag.metadata_filters import MetadataFilters
import asyncio
from backend.app.rag.hybrid_retriever import (
    DenseRetrieverProtocol,
)
from backend.app.rag.reranker import (
    CrossEncoderReranker,
    RerankedResult,
)
class RerankingRetriever:
    def __init__(
        self,
        hybrid_retriever: DenseRetrieverProtocol,
        reranker: CrossEncoderReranker,
        candidate_k: int = 20,
    ):
        if candidate_k <= 0:
            raise ValueError(
                "candidate_k must be positive"
            )
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.candidate_k = candidate_k
    async def search(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
        file_id: str | None = None,
        page_number: int | None = None,
        threshold: float = -1.0,
        filters: MetadataFilters | None = None,
    ) -> list[RerankedResult]:
        if top_k <= 0:
            raise ValueError(
                "top_k must be positive"
            )
        if not -1.0 <= threshold <= 1.0:
            raise ValueError(
                "threshold must be between -1 and 1"
            )
        if not query.strip():
            return []
        candidate_k = max(
            self.candidate_k,
            top_k,
        )
        candidates = await self.hybrid_retriever.search(
            query=query,
            top_k=candidate_k,
            source=source,
            file_id=file_id,
            page_number=page_number,
            threshold=threshold,
            **({"filters": filters} if filters is not None else {}),
        )
        if not candidates:
            return []
        return await asyncio.to_thread(
            self.reranker.rerank,
            query,
            candidates,
            top_k,
        )
