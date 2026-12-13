import asyncio
import json

from pathlib import Path
from time import perf_counter
from statistics import mean

from backend.evaluation.metrics import (
    subquestion_coverage_at_k,
)

from backend.evaluation.benchmark import (
    dense_adapter,
    sparse_adapter,
    hybrid_adapter,
    reranked_adapter,
    rewritten_search,
    multi_query_adapter,
    decomposition_adapter,
)

from backend.app.database.connection import database

from backend.app.services.embedding_service import (
    embedding_service,
)

from backend.app.services.llm_service import (
    llm_service,
)


async def run_coverage_benchmark(
    retrievers: dict,
    k: int = 5,
) -> dict:

    dataset_path = (
        Path(__file__).parent
        / "decomposition_dataset.json"
    )

    with dataset_path.open(
        encoding="utf-8"
    ) as file:

        dataset = json.load(file)

    if not dataset:
        raise ValueError(
            "Decomposition dataset cannot be empty"
        )

    report = {}

    for name, retriever in retrievers.items():

        print(f"\nWarming up {name} retriever...")

        await retriever(
            dataset[0]["query"],
            k,
        )

        coverage_scores = []
        latencies = []
        records = []

        print(f"Evaluating {name} retriever...")

        for item in dataset:

            query = item["query"]

            relevant_groups = [
                subquestion["relevant_chunk_ids"]
                for subquestion in item["subquestions"]
            ]

            start = perf_counter()

            retrieved_ids = await retriever(
                query,
                k,
            )

            latency_ms = (
                perf_counter() - start
            ) * 1000

            coverage = subquestion_coverage_at_k(
                retrieved_ids=retrieved_ids,
                relevant_groups=relevant_groups,
                k=k,
            )

            coverage_scores.append(coverage)
            latencies.append(latency_ms)

            records.append({
                "id": item["id"],
                "query": query,
                "coverage": coverage,
                "latency_ms": latency_ms,
                "retrieved_chunk_ids": retrieved_ids,
            })

        report[name] = {
            "avg_coverage": mean(coverage_scores),

            "full_coverage_rate": (
                sum(
                    score == 1.0
                    for score in coverage_scores
                )
                / len(coverage_scores)
            ),

            "avg_latency_ms": mean(latencies),

            "records": records,
        }

    return report


def print_coverage_report(report: dict):

    print("\n" + "=" * 80)
    print("NEXUSAI COMPLEX QUERY COVERAGE BENCHMARK")
    print("=" * 80)

    print(
        f"{'Retriever':<15}"
        f"{'Coverage':>15}"
        f"{'Full Coverage':>20}"
        f"{'Avg(ms)':>15}"
    )

    print("-" * 80)

    for name, result in report.items():

        print(
            f"{name:<15}"
            f"{result['avg_coverage']:>15.4f}"
            f"{result['full_coverage_rate']:>20.4f}"
            f"{result['avg_latency_ms']:>15.2f}"
        )

    print("=" * 80)


async def main():

    try:

        await database.connect()

        report = await run_coverage_benchmark(
            retrievers={
                "Dense": dense_adapter,
                "Sparse": sparse_adapter,
                "Hybrid": hybrid_adapter,
                "Reranked": reranked_adapter,
                "Rewritten": rewritten_search,
                "MultiQuery": multi_query_adapter,
                "Decomposed": decomposition_adapter,
            },
            k=5,
        )

        print_coverage_report(report)

        output_path = (
            Path(__file__).parent
            / "coverage_results.json"
        )

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False,
            )

        print(
            f"\nCoverage results saved to: "
            f"{output_path}"
        )

    finally:

        await database.close()
        await embedding_service.close()
        await llm_service.client.close()


if __name__ == "__main__":
    asyncio.run(main())