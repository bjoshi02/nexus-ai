from datetime import date
from backend.app.rag.evidence_plan import EvidenceBatch, build_evidence_batch
from backend.app.rag.metadata_filters import MetadataFilters
import logging
import re
from collections.abc import Sequence
from typing import TypeVar
from backend.app.rag.query_decomposer import (
    QueryDecomposer,
)
from backend.app.rag.reranking_retriever import (
    RerankingRetriever,
)
from backend.app.rag.hybrid_retriever import (
    RetrievalResult,
)
logger = logging.getLogger(__name__)
ResultT = TypeVar(
    "ResultT",
    bound=RetrievalResult,
)
class DecompositionRetriever:
    YEAR_PATTERN = re.compile(
        r"(?<!\d)(?:19|20)\d{2}(?!\d)"
    )
    def __init__(
        self,
        retriever: RerankingRetriever,
        query_decomposer: QueryDecomposer,
        per_query_k: int = 3,
    ):
        if per_query_k <= 0:
            raise ValueError(
                "per_query_k must be positive"
            )
        self.retriever = retriever
        self.query_decomposer = query_decomposer
        self.per_query_k = per_query_k
    @staticmethod
    def _merge_results(
        result_lists: Sequence[Sequence[ResultT]],
        top_k: int,
    ) -> list[ResultT]:
        return build_evidence_batch(result_lists, top_k)

    @classmethod
    def _prioritize_year_matches(
        cls,
        query: str,
        results: list[ResultT],
    ) -> list[ResultT]:
        years = set(
            cls.YEAR_PATTERN.findall(query)
        )
        # Only apply this heuristic when the
        # subquery targets exactly one year.
        if len(years) != 1:
            return results
        year = int(next(iter(years)))
        start = date(year, 1, 1)
        end = date(year + 1, 1, 1)
        matching = []
        remaining = []
        for result in results:
            # Explicit metadata only. A filename containing a year is not
            # proof of validity. Unknown metadata remains in retrieval order.
            effective_from = getattr(result.chunk, "effective_from", None)
            effective_to = getattr(result.chunk, "effective_to", None)
            eligible = (
                isinstance(effective_from, date)
                and effective_from < end
                and (effective_to is None or (
                    isinstance(effective_to, date) and effective_to > start
                ))
            )
            (matching if eligible else remaining).append(result)
        return matching + remaining
    async def search(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
        file_id: str | None = None,
        page_number: int | None = None,
        threshold: float = -1.0,
        filters: MetadataFilters | None = None,
    ) -> list:
        if top_k <= 0:
            raise ValueError(
                "top_k must be positive"
            )
        if not -1.0 <= threshold <= 1.0:
            raise ValueError(
                "threshold must be between -1 and 1"
            )
        query = query.strip()
        if not query:
            return []
        subqueries = (
            await self.query_decomposer.decompose(
                query
            )
        )
        original_years = set(
            self.YEAR_PATTERN.findall(query)
        )
        decomposed_years = set(
            self.YEAR_PATTERN.findall(
                " ".join(subqueries)
            )
        )
        # Prevent decomposition from silently
        # dropping or introducing policy years.
        valid_years = (
            original_years == decomposed_years
        )
        if len(subqueries) <= 1 or not valid_years:
            logger.info(
                "Decomposition unavailable. "
                "Using original query."
            )
            return await self.retriever.search(
                query=query,
                top_k=top_k,
                source=source,
                file_id=file_id,
                page_number=page_number,
                threshold=threshold,
                **({"filters": filters} if filters is not None else {}),
            )
        logger.info(
            "Decomposed query into %d subqueries",
            len(subqueries),
        )
        result_lists = []
        for index, subquery in enumerate(
            subqueries,
            start=1,
        ):
            logger.info(
                "Subquery %d: %s",
                index,
                subquery,
            )
            results = await self.retriever.search(
                query=subquery,
                top_k=max(
                    self.per_query_k,
                    top_k,
                ),
                source=source,
                file_id=file_id,
                page_number=page_number,
                threshold=threshold,
                **({"filters": filters} if filters is not None else {}),
            )
            results = list(results)
            if filters is None or not filters.has_temporal_filter:
                results = self._prioritize_year_matches(
                    query=subquery,
                    results=results,
                )
            logger.info(
                "Subquery %d retrieved %d chunks",
                index,
                len(results),
            )
            result_lists.append(results)
        merged = build_evidence_batch(
            result_lists=result_lists,
            top_k=top_k,
            labels=subqueries,
        )
        if not merged:
            logger.info(
                "Decomposition returned no results. "
                "Using original query."
            )
            fallback = await self.retriever.search(
                query=query,
                top_k=top_k,
                source=source,
                file_id=file_id,
                page_number=page_number,
                threshold=threshold,
                **({"filters": filters} if filters is not None else {}),
            )
            # Preserve compatibility for direct search callers, but do not
            # mislabel this unverified fallback as subquery coverage.
            fallback = list(fallback)
            return EvidenceBatch(
                fallback[:top_k], fallback, merged.groups, top_k,
            )
        logger.info(
            "Decomposition merged %d unique chunks",
            len(merged),
        )
        return merged
