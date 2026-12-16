import re

from dataclasses import dataclass
from enum import StrEnum


class RetrievalStrategy(StrEnum):
    SPARSE = "sparse"
    DENSE = "dense"
    HYBRID = "hybrid"
    RERANKED = "reranked"
    MULTI_QUERY = "multi_query"


@dataclass(frozen=True)
class RoutingDecision:
    strategy: RetrievalStrategy
    reason: str


class QueryRouter:

    IDENTIFIER_PATTERN = re.compile(
        r"\b[A-Z]{2,10}-\d{2,}\b",
        re.IGNORECASE,
    )

    COMPARISON_PATTERN = re.compile(
        r"\b(compare|comparison|versus|vs\.?|"
        r"difference between|differences between)\b",
        re.IGNORECASE,
    )

    def route(self, query: str) -> RoutingDecision:

        query = query.strip()

        if not query:
            raise ValueError("Query must not be empty")

        if self.COMPARISON_PATTERN.search(query):
            return RoutingDecision(
                strategy=RetrievalStrategy.MULTI_QUERY,
                reason="Comparison query detected",
            )

        if self.IDENTIFIER_PATTERN.search(query):
            return RoutingDecision(
                strategy=RetrievalStrategy.SPARSE,
                reason="Explicit identifier detected",
            )

        return RoutingDecision(
            strategy=RetrievalStrategy.RERANKED,
            reason="Default retrieval strategy",
        )