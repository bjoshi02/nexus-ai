import asyncio

from collections import deque
from typing import Sequence

from backend.app.rag.query_decomposer import (
    QueryDecomposer,
)

from backend.app.rag.reranking_retriever import (
    RerankingRetriever,
)

from backend.app.rag.reranker import (
    RerankedResult,
)


class DecompositionRetriever:

    def __init__(
        self,
        retriever: RerankingRetriever,
        query_decomposer: QueryDecomposer,
        candidate_k: int = 5,
        max_concurrency: int = 2,
    ):
        if candidate_k <= 0:
            raise ValueError(
                "candidate_k must be positive"
            )

        if max_concurrency <= 0:
            raise ValueError(
                "max_concurrency must be positive"
            )

        self.retriever = retriever
        self.query_decomposer = query_decomposer
        self.candidate_k = candidate_k

        self.semaphore = asyncio.Semaphore(
            max_concurrency
        )

    @staticmethod
    def _merge_results(
        result_lists: Sequence[
            Sequence[RerankedResult]
        ],
        top_k: int,
    ) -> list[RerankedResult]:

        queues = [
            deque(results)
            for results in result_lists
        ]

        merged_results = []
        seen = set()

        while len(merged_results) < top_k:

            added = False

            for queue in queues:

                while queue:

                    result = queue.popleft()
                    chunk_id = str(result.chunk_id)

                    if chunk_id in seen:
                        continue

                    seen.add(chunk_id)
                    merged_results.append(result)

                    added = True
                    break

                if len(merged_results) >= top_k:
                    break

            if not added:
                break

        return merged_results

    async def search(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
        file_id: str | None = None,
        page_number: int | None = None,
        threshold: float = -1.0,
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

        subqueries = await self.query_decomposer.decompose(
            query
        )

        if not subqueries:
            return []

        # Avoid additional retrieval overhead
        # when decomposition is unnecessary.
        if len(subqueries) == 1:
            return await self.retriever.search(
                query=subqueries[0],
                top_k=top_k,
                source=source,
                file_id=file_id,
                page_number=page_number,
                threshold=threshold,
            )

        candidate_k = max(
            self.candidate_k,
            top_k,
        )

        async def retrieve_subquery(
            subquery: str,
        ) -> list[RerankedResult]:

            async with self.semaphore:

                return await self.retriever.search(
                    query=subquery,
                    top_k=candidate_k,
                    source=source,
                    file_id=file_id,
                    page_number=page_number,
                    threshold=threshold,
                )

        result_lists = await asyncio.gather(
            *[
                retrieve_subquery(subquery)
                for subquery in subqueries
            ]
        )

        return self._merge_results(
            result_lists=result_lists,
            top_k=top_k,
        )