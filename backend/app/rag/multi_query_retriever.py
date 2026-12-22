from backend.app.rag.metadata_filters import MetadataFilters
import asyncio
from dataclasses import dataclass
from typing import Protocol, Sequence
from backend.app.core.config import settings
from backend.app.models.document import DocumentChunk
from backend.app.rag.hybrid_retriever import (
    DenseRetrieverProtocol,
    RetrievalResult,
)
from backend.app.rag.rrf import (
    reciprocal_rank_fusion,
)
class QueryExpander(Protocol):
    async def rewrite(
        self,
        query: str,
    ) -> str:
        ...
    async def expand(
        self,
        query: str,
    ) -> Sequence[str]:
        ...
@dataclass(frozen=True)
class MultiQueryResult:
    chunk: DocumentChunk
    score: float
    ranks: dict[str, int]
    retrieval_scores: dict[str, float]
    query_scores: dict[str, float]
    query_results: dict[str, RetrievalResult]
    @property
    def chunk_id(self) -> str:
        return str(self.chunk.id)
    @property
    def content(self) -> str:
        return self.chunk.content
class MultiQueryRetriever:
    def __init__(
        self,
        retriever: DenseRetrieverProtocol,
        query_expander: QueryExpander,
        num_queries: int = 3,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ):
        if num_queries < 0:
            raise ValueError(
                "num_queries must be non-negative"
            )
        if candidate_k <= 0:
            raise ValueError(
                "candidate_k must be positive"
            )
        if rrf_k < 0:
            raise ValueError(
                "rrf_k must be non-negative"
            )
        self.retriever = retriever
        self.query_expander = query_expander
        self.num_queries = num_queries
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
    @staticmethod
    def _aggregate_retrieval_scores(
        results: dict[str, RetrievalResult],
    ) -> dict[str, float]:
        aggregated_scores: dict[str, float] = {}
        for result in results.values():
            scores = getattr(
                result,
                "retrieval_scores",
                {},
            )
            for name, score in scores.items():
                score = float(score)
                if name not in aggregated_scores:
                    aggregated_scores[name] = score
                else:
                    aggregated_scores[name] = max(
                        aggregated_scores[name],
                        score,
                    )
        return aggregated_scores
    async def _build_queries(
    self,
    query: str,
    ) -> list[str]:
        query = query.strip()
        if not query:
            return []
        queries = [query]
        seen = {query.casefold()}
        if self.num_queries == 0:
            return queries
        retrieval_query = query
        if settings.RAG_QUERY_REWRITE_ENABLED:
            retrieval_query = (
                await self.query_expander.rewrite(
                    query
                )
            )
        expanded_queries = (
            await self.query_expander.expand(
                retrieval_query
            )
        )
        candidates = [
            retrieval_query,
            *expanded_queries,
        ]
        for candidate in candidates:
            if len(queries) >= self.num_queries + 1:
                break
            candidate = candidate.strip()
            normalized = candidate.casefold()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            queries.append(candidate)
        return queries
    def _fuse_results(
    self,
    result_lists: dict[
        str, Sequence[RetrievalResult]
    ],
    top_k: int,
    ) -> list[MultiQueryResult]:
        chunks: dict[str, DocumentChunk] = {}
        retrieval_scores: dict[
            str, dict[str, float]
        ] = {}
        query_results: dict[
            str, dict[str, RetrievalResult]
        ] = {}
        ranked_lists: dict[str, list[str]] = {}
        for name, results in result_lists.items():
            ranked_lists[name] = []
            seen = set()
            for result in results:
                chunk_id = str(result.chunk_id)
                if chunk_id in seen:
                    continue
                seen.add(chunk_id)
                ranked_lists[name].append(chunk_id)
                chunks.setdefault(
                    chunk_id,
                    result.chunk,
                )
                retrieval_scores.setdefault(
                    chunk_id,
                    {},
                )[name] = float(result.score)
                query_results.setdefault(
                    chunk_id,
                    {},
                )[name] = result
        fused_results = reciprocal_rank_fusion(
            ranked_lists=ranked_lists,
            k=self.rrf_k,
            top_k=top_k,
        )
        return [
            MultiQueryResult(
                chunk=chunks[result.chunk_id],
                score=result.score,
                ranks=result.ranks,
                retrieval_scores=(
                    self._aggregate_retrieval_scores(
                        query_results[result.chunk_id]
                    )
                ),
                query_scores=retrieval_scores[
                    result.chunk_id
                ],
                query_results=query_results[
                    result.chunk_id
                ],
            )
            for result in fused_results
        ]
    async def search(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
        file_id: str | None = None,
        page_number: int | None = None,
        threshold: float = -1.0,
        filters: MetadataFilters | None = None,
    ) -> list[MultiQueryResult]:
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
        queries = await self._build_queries(query)
        candidate_k = max(
            self.candidate_k,
            top_k,
        )
        results = await asyncio.gather(
            *[
                self.retriever.search(
                    query=search_query,
                    top_k=candidate_k,
                    source=source,
                    file_id=file_id,
                    page_number=page_number,
                    threshold=threshold,
                    **({"filters": filters} if filters is not None else {}),
                )
                for search_query in queries
            ]
        )
        result_lists = {
            f"query_{index}": result
            for index, result in enumerate(results)
        }
        return self._fuse_results(
            result_lists=result_lists,
            top_k=top_k,
        )
