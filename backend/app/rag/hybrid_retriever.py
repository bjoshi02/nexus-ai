from dataclasses import dataclass
import asyncio
from typing import Protocol, Sequence

from backend.app.models.document import DocumentChunk

from backend.app.rag.rrf import (
    reciprocal_rank_fusion,
)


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
        top_k: int,
        source: str | None = None,
        file_id: str | None = None,
        page_number: int | None = None,
    ) -> Sequence[RetrievalResult]:
        ...


class DenseRetrieverProtocol(Retriever, Protocol):

    async def search(
        self,
        query: str,
        top_k: int,
        source: str | None = None,
        file_id: str | None = None,
        page_number: int | None = None,
        threshold: float = -1.0,
    ) -> Sequence[RetrievalResult]:
        ...


@dataclass(frozen=True)
class HybridResult:

    chunk: DocumentChunk
    score: float
    ranks: dict[str, int]
    retrieval_scores: dict[str, float]

    @property
    def chunk_id(self) -> str:
        return str(self.chunk.id)

    @property
    def content(self) -> str:
        return self.chunk.content


class HybridRetriever:

    def __init__(
        self,
        dense_retriever: DenseRetrieverProtocol,
        lexical_retriever: Retriever,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ):
        if candidate_k <= 0:
            raise ValueError(
                "candidate_k must be positive"
            )

        if rrf_k < 0:
            raise ValueError(
                "rrf_k must be non-negative"
            )

        self.dense_retriever = dense_retriever
        self.lexical_retriever = lexical_retriever

        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    async def search(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
        file_id: str | None = None,
        page_number: int | None = None,
        threshold: float = -1.0,
    ) -> list[HybridResult]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not -1.0 <= threshold <= 1.0:
            raise ValueError(
                "Invalid similarity threshold"
            )

        if not query.strip():
            return []

        candidate_k = max(
            self.candidate_k,
            top_k,
        )

        dense_results, lexical_results = await asyncio.gather(
            self.dense_retriever.search(
                query=query,
                top_k=candidate_k,
                source=source,
                file_id=file_id,
                page_number=page_number,
                threshold=threshold,
            ),
            self.lexical_retriever.search(
                query=query,
                top_k=candidate_k,
                source=source,
                file_id=file_id,
                page_number=page_number,
            ),
        )

        result_lists = {
            "dense": dense_results,
            "lexical": lexical_results,
        }

        chunks: dict[str, DocumentChunk] = {}

        retrieval_scores: dict[
            str, dict[str, float]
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

        fused_results = reciprocal_rank_fusion(
            ranked_lists=ranked_lists,
            k=self.rrf_k,
            top_k=top_k,
        )

        return [
            HybridResult(
                chunk=chunks[result.chunk_id],
                score=result.score,
                ranks=result.ranks,
                retrieval_scores=retrieval_scores[
                    result.chunk_id
                ],
            )
            for result in fused_results
        ]