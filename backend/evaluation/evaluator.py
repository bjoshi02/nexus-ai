import math
import time

from statistics import mean
from collections.abc import Awaitable, Callable

from backend.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    ndcg_at_k,
)


class RetrievalEvaluator:

    async def evaluate(
        self,
        retriever: Callable[
            [str, int],
            Awaitable[list[str]]
        ],
        dataset: list[dict],
        k: int = 5,
    ) -> dict:

        if not dataset:
            raise ValueError("Dataset cannot be empty")

        if k <= 0:
            raise ValueError("k must be positive")

        precisions = []
        recalls = []
        reciprocal_ranks = []
        ndcg_scores = []
        latencies = []

        for sample in dataset:

            query = sample["query"]

            relevant = {
                str(chunk_id)
                for chunk_id in sample["relevant_chunk_ids"]
            }

            if not relevant:
                raise ValueError(
                    "Each sample must have relevant chunks"
                )

            start = time.perf_counter()

            retrieved = await retriever(query, k)

            latency_ms = (
                time.perf_counter() - start
            ) * 1000

            retrieved = [
                str(chunk_id)
                for chunk_id in retrieved
            ]

            precisions.append(
                precision_at_k(retrieved, relevant, k)
            )

            recalls.append(
                recall_at_k(retrieved, relevant, k)
            )

            reciprocal_ranks.append(
                reciprocal_rank(retrieved, relevant, k)
            )

            ndcg_scores.append(
                ndcg_at_k(retrieved, relevant, k)
            )

            latencies.append(latency_ms)

        return {
            "queries": len(dataset),
            "top_k": k,
            "precision": mean(precisions),
            "recall": mean(recalls),
            "mrr": mean(reciprocal_ranks),
            "ndcg": mean(ndcg_scores),
            "avg_latency_ms": mean(latencies),
            "p50_latency_ms": self._percentile(
                latencies, 50
            ),
            "p95_latency_ms": self._percentile(
                latencies, 95
            ),
        }

    @staticmethod
    def _percentile(
        values: list[float],
        percentile: float,
    ) -> float:

        ordered = sorted(values)

        index = max(
            0,
            math.ceil(
                percentile / 100 * len(ordered)
            ) - 1,
        )

        return ordered[index]