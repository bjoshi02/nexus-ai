import asyncio
import json

from pathlib import Path

from backend.app.rag.rag_pipeline import (
    dense_retriever,
    fts_retriever,
    hybrid_retriever,
    reranking_retriever,
)

from backend.app.database.connection import database

from backend.app.services.embedding_service import (
    embedding_service,
)

from backend.app.services.llm_service import (
    llm_service,
)

from backend.app.core.config import settings

from backend.evaluation.evaluator import (
    RetrievalEvaluator,
)


# ----------------------------------------
# Retrieval adapters
# ----------------------------------------

async def dense_adapter(
    query: str,
    k: int,
) -> list[str]:

    results = await dense_retriever.search(
        query=query,
        top_k=k,
        threshold=settings.RAG_SIMILARITY_THRESHOLD,
    )

    return [
        str(result.chunk.id)
        for result in results
    ]


async def sparse_adapter(
    query: str,
    k: int,
) -> list[str]:

    results = await fts_retriever.search(
        query=query,
        top_k=k,
    )

    return [
        str(result.chunk_id)
        for result in results
    ]


async def hybrid_adapter(
    query: str,
    k: int,
) -> list[str]:

    results = await hybrid_retriever.search(
        query=query,
        top_k=k,
        threshold=settings.RAG_SIMILARITY_THRESHOLD,
    )

    return [
        str(result.chunk.id)
        for result in results
    ]


async def reranked_adapter(
    query: str,
    k: int,
) -> list[str]:

    results = await reranking_retriever.search(
        query=query,
        top_k=k,
        threshold=settings.RAG_SIMILARITY_THRESHOLD,
    )

    return [
        str(result.chunk.id)
        for result in results
    ]


# ----------------------------------------
# Benchmark runner
# ----------------------------------------

async def run_benchmark(
    retrievers: dict,
    k: int = 5,
) -> dict:

    dataset_path = (
        Path(__file__).parent / "dataset.json"
    )

    with dataset_path.open(
        encoding="utf-8"
    ) as file:

        dataset = json.load(file)

    if not dataset:
        raise ValueError("Dataset cannot be empty")

    evaluator = RetrievalEvaluator()

    report = {}

    for name, retriever in retrievers.items():

        print(f"\nWarming up {name} retriever...")

        await retriever(
            dataset[0]["query"],
            k,
        )

        print(f"Evaluating {name} retriever...")

        result = await evaluator.evaluate(
            retriever=retriever,
            dataset=dataset,
            k=k,
        )

        report[name] = result

    return report


# ----------------------------------------
# Print benchmark report
# ----------------------------------------

def print_report(report: dict):

    print("\n" + "=" * 105)
    print("NEXUSAI RETRIEVAL BENCHMARK")
    print("=" * 105)

    print(
        f"{'Retriever':<12}"
        f"{'Precision':>11}"
        f"{'Recall':>11}"
        f"{'MRR':>10}"
        f"{'NDCG':>10}"
        f"{'Avg(ms)':>12}"
        f"{'P50(ms)':>12}"
        f"{'P95(ms)':>12}"
    )

    print("-" * 105)

    for name, result in report.items():

        print(
            f"{name:<12}"
            f"{result['precision']:>11.4f}"
            f"{result['recall']:>11.4f}"
            f"{result['mrr']:>10.4f}"
            f"{result['ndcg']:>10.4f}"
            f"{result['avg_latency_ms']:>12.2f}"
            f"{result['p50_latency_ms']:>12.2f}"
            f"{result['p95_latency_ms']:>12.2f}"
        )

    print("=" * 105)


# ----------------------------------------
# Application lifecycle
# ----------------------------------------

async def main():

    try:

        await database.connect()

        report = await run_benchmark(
            retrievers={
                "Dense": dense_adapter,
                "Sparse": sparse_adapter,
                "Hybrid": hybrid_adapter,
                "Reranked": reranked_adapter,
            },
            k=5,
        )

        print_report(report)

    finally:

        await database.close()
        await embedding_service.close()
        await llm_service.client.close()


if __name__ == "__main__":

    asyncio.run(main())