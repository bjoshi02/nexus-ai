import logging

from collections.abc import Sequence
from typing import Protocol

from backend.app.rag.hybrid_retriever import (
    RetrievalResult,
)

from collections import Counter

from backend.app.rag.query_router import (
    QueryRouter,
    RetrievalStrategy,
)


logger = logging.getLogger(__name__)

class LexicalRetrieverProtocol(Protocol):

    async def search(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
        file_id: str | None = None,
        page_number: int | None = None,
    ) -> Sequence[RetrievalResult]:
        ...


class ThresholdRetrieverProtocol(Protocol):

    async def search(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
        file_id: str | None = None,
        page_number: int | None = None,
        threshold: float = -1.0,
    ) -> Sequence[RetrievalResult]:
        ...


class RoutingRetriever:

    def __init__(
        self,
        router: QueryRouter,
        retrievers: dict[
            RetrievalStrategy,
            LexicalRetrieverProtocol | ThresholdRetrieverProtocol,
        ],
        fallback_strategy: RetrievalStrategy = (
            RetrievalStrategy.RERANKED
        ),
    ):
        if fallback_strategy not in retrievers:
            raise ValueError(
                "Fallback retriever must be configured"
            )

        self.router = router
        self.retrievers = dict(retrievers)
        self.fallback_strategy = fallback_strategy
        self.route_counts: Counter[RetrievalStrategy] = Counter()
        self.execution_counts: Counter[RetrievalStrategy] = Counter()

        self.total_queries = 0
        self.fallback_count = 0

    async def search(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
        file_id: str | None = None,
        page_number: int | None = None,
        threshold: float = -1.0,
    ) -> list[RetrievalResult]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not -1.0 <= threshold <= 1.0:
            raise ValueError(
                "threshold must be between -1 and 1"
            )

        if not query.strip():
            return []

        decision = self.router.route(query)

        strategy = decision.strategy

        self.total_queries += 1
        self.route_counts[strategy] += 1

        if strategy not in self.retrievers:
            logger.warning(
                "Retriever %s not configured. "
                "Using fallback %s",
                strategy,
                self.fallback_strategy,
            )

            strategy = self.fallback_strategy
            self.fallback_count += 1

        logger.info(
            "Selected strategy=%s, reason=%s",
            strategy,
            decision.reason,
        )

        search_params = {
            "query": query,
            "top_k": top_k,
            "source": source,
            "file_id": file_id,
            "page_number": page_number,
        }

        if strategy != RetrievalStrategy.SPARSE:
            search_params["threshold"] = threshold

        retriever = self.retrievers[strategy]

        self.execution_counts[strategy] += 1

        results = await retriever.search(
            **search_params
        )

        if not results and strategy != self.fallback_strategy:

            logger.info(
                "No results from %s. Falling back to %s",
                strategy,
                self.fallback_strategy,
            )

            self.fallback_count += 1

            self.execution_counts[
                self.fallback_strategy
            ] += 1

            fallback_retriever = self.retrievers[
                self.fallback_strategy
            ]

            fallback_params = dict(search_params)

            if self.fallback_strategy == RetrievalStrategy.SPARSE:
                fallback_params.pop("threshold", None)
            else:
                fallback_params["threshold"] = threshold

            results = await fallback_retriever.search(
                **fallback_params
            )

        return list(results)


    def get_stats(self) -> dict:

        return {
            "total_queries": self.total_queries,

            "route_counts": {
                strategy.value: count
                for strategy, count
                in self.route_counts.items()
            },

            "execution_counts": {
                strategy.value: count
                for strategy, count
                in self.execution_counts.items()
            },

            "fallback_count": self.fallback_count,

            "fallback_rate": (
                self.fallback_count / self.total_queries
                if self.total_queries
                else 0.0
            ),
        }

    
    def reset_stats(self) -> None:

        self.route_counts.clear()
        self.execution_counts.clear()

        self.total_queries = 0
        self.fallback_count = 0