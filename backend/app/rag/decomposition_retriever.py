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
        if top_k <= 0:
            raise ValueError(
                "top_k must be positive"
            )
        merged: list[ResultT] = []
        seen: set[str] = set()
        max_length = max(
            (len(results) for results in result_lists),
            default=0,
        )
        for rank in range(max_length):
            for results in result_lists:
                if rank >= len(results):
                    continue
                result = results[rank]
                chunk_id = str(result.chunk.id)
                if chunk_id in seen:
                    continue
                seen.add(chunk_id)
                merged.append(result)
                if len(merged) >= top_k:
                    return merged
        return merged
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
        year = next(iter(years))
        matching = []
        remaining = []
        for result in results:
            source_years = set(
                cls.YEAR_PATTERN.findall(
                    result.chunk.source or ""
                )
            )
            if source_years == {year}:
                matching.append(result)
            else:
                remaining.append(result)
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
        merged = self._merge_results(
            result_lists=result_lists,
            top_k=top_k,
        )
        if not merged:
            logger.info(
                "Decomposition returned no results. "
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
            "Decomposition merged %d unique chunks",
            len(merged),
        )
        return merged
