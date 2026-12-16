import asyncio
import json

from pathlib import Path

from time import perf_counter

from backend.app.rag.query_router import (
    QueryRouter,
    RetrievalStrategy,
)

from backend.app.rag.routing_retriever import (
    RoutingRetriever,
)

from backend.app.rag.rag_pipeline import (
    dense_retriever,
    fts_retriever,
    hybrid_retriever,
    reranking_retriever,
    multi_query_reranking_retriever,
)

from backend.app.rag.query_decomposer import (
    QueryDecomposer,
)

from backend.app.rag.decomposition_retriever import (
    DecompositionRetriever,
)

from backend.app.database.connection import database

from backend.app.rag.rag_pipeline import query_transformer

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

rewrite_latencies: list[float] = []
rewritten_retrieval_latencies: list[float] = []
rewrite_records: list[dict] = []
multi_query_latencies: list[float] = []
multi_query_records: list[dict] = []

query_decomposer = QueryDecomposer(
    llm_service=llm_service,
    max_subqueries=4,
)

decomposition_retriever = DecompositionRetriever(
    retriever=reranking_retriever,
    query_decomposer=query_decomposer,
    candidate_k=5,
    max_concurrency=2,
)

query_router = QueryRouter()

routing_retriever = RoutingRetriever(
    router=query_router,
    retrievers={
        RetrievalStrategy.SPARSE: fts_retriever,
        RetrievalStrategy.DENSE: dense_retriever,
        RetrievalStrategy.HYBRID: hybrid_retriever,
        RetrievalStrategy.RERANKED: reranking_retriever,
        RetrievalStrategy.MULTI_QUERY: multi_query_reranking_retriever,
    },
    fallback_strategy=RetrievalStrategy.RERANKED,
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
# Query decomposition retrieval adapter
# ----------------------------------------

async def decomposition_adapter(
    query: str,
    k: int,
) -> list[str]:

    results = await decomposition_retriever.search(
        query=query,
        top_k=k,
        threshold=settings.RAG_SIMILARITY_THRESHOLD,
    )

    return [
        str(result.chunk.id)
        for result in results
    ]

# ----------------------------------------
# Rewritten search adapter
# ----------------------------------------

async def rewritten_search(
    query: str,
    k: int,
) -> list[str]:

    # Measure query rewriting latency
    start = perf_counter()

    rewritten_query = await query_transformer.rewrite(
        query
    )

    rewrite_end = perf_counter()

    # Reuse the existing reranked adapter
    chunk_ids = await reranked_adapter(
        query=rewritten_query,
        k=k,
    )

    retrieval_end = perf_counter()

    rewrite_ms = (rewrite_end - start) * 1000

    retrieval_ms = (
        retrieval_end - rewrite_end
    ) * 1000

    rewrite_latencies.append(rewrite_ms)

    rewritten_retrieval_latencies.append(
        retrieval_ms
    )

    rewrite_records.append({
        "original_query": query,
        "rewritten_query": rewritten_query,
        "rewrite_latency_ms": rewrite_ms,
        "retrieval_latency_ms": retrieval_ms,
    })

    return chunk_ids

# ----------------------------------------
# Multi-query retrieval adapter
# ----------------------------------------

async def multi_query_adapter(
    query: str,
    k: int,
) -> list[str]:

    start = perf_counter()

    results = (
        await multi_query_reranking_retriever.search(
            query=query,
            top_k=k,
            threshold=settings.RAG_SIMILARITY_THRESHOLD,
        )
    )

    latency_ms = (
        perf_counter() - start
    ) * 1000

    chunk_ids = [
        str(result.chunk.id)
        for result in results
    ]

    multi_query_latencies.append(
        latency_ms
    )

    multi_query_records.append({
        "original_query": query,
        "latency_ms": latency_ms,
        "retrieved_chunk_ids": chunk_ids,
        "results": [
            {
                "chunk_id": str(result.chunk.id),
                "source": result.chunk.source,
                "rrf_score": result.score,
                "rerank_score": result.rerank_score,
                "retrieval_scores": result.retrieval_scores,
                "ranks": result.ranks,
            }
            for result in results
        ],
    })

    return chunk_ids

# ----------------------------------------
# Intelligent routing retrieval adapter
# ----------------------------------------

async def routed_adapter(
    query: str,
    k: int,
) -> list[str]:

    results = await routing_retriever.search(
        query=query,
        top_k=k,
        threshold=settings.RAG_SIMILARITY_THRESHOLD,
    )

    return [
        str(result.chunk_id)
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

        # Exclude warm-up measurements
        if name == "Rewritten":
            rewrite_latencies.clear()
            rewritten_retrieval_latencies.clear()
            rewrite_records.clear()

        if name == "MultiQuery":
            multi_query_latencies.clear()
            multi_query_records.clear()

        if name == "Routed":
            routing_retriever.reset_stats()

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


def print_routing_report():

    stats = routing_retriever.get_stats()

    total = stats["total_queries"]

    if not total:
        return

    width = 70

    print("\n" + "=" * width)
    print("NEXUSAI ROUTING STATISTICS")
    print("=" * width)

    print(f"\nTotal queries evaluated: {total}")

    print("\nROUTE DISTRIBUTION")
    print("-" * width)

    print(
        f"{'Strategy':<25}"
        f"{'Count':>10}"
        f"{'Percentage':>15}"
    )

    print("-" * width)

    for strategy, count in sorted(
        stats["route_counts"].items()
    ):

        percentage = count / total * 100

        print(
            f"{strategy:<25}"
            f"{count:>10}"
            f"{percentage:>14.2f}%"
        )

    print("\nRETRIEVER EXECUTIONS")
    print("-" * width)

    for strategy, count in sorted(
        stats["execution_counts"].items()
    ):
        print(
            f"{strategy:<25}"
            f"{count:>10}"
        )

    total_executions = sum(
        stats["execution_counts"].values()
    )

    print("-" * width)

    print(
        f"{'Total executions:':<25}"
        f"{total_executions:>10}"
    )

    print(
        f"{'Executions per query:':<25}"
        f"{total_executions / total:>10.2f}"
    )

    print("\nFALLBACK STATISTICS")
    print("-" * width)

    print(
        f"{'Fallback count:':<25}"
        f"{stats['fallback_count']:>10}"
    )

    print(
        f"{'Fallback rate:':<25}"
        f"{stats['fallback_rate']:>10.2%}"
    )

    print("=" * width)


def print_multi_query_report():

    if not multi_query_latencies:
        return

    avg_latency = (
        sum(multi_query_latencies)
        / len(multi_query_latencies)
    )

    print("\n" + "=" * 70)

    print("MULTI-QUERY RETRIEVAL PERFORMANCE")

    print("=" * 70)

    print(
        f"Total queries evaluated: "
        f"{len(multi_query_latencies)}"
    )

    print(
        f"Average retrieval latency: "
        f"{avg_latency:.2f} ms"
    )

    print(
        f"Minimum retrieval latency: "
        f"{min(multi_query_latencies):.2f} ms"
    )

    print(
        f"Maximum retrieval latency: "
        f"{max(multi_query_latencies):.2f} ms"
    )

    print(
        f"Query rewriting enabled: "
        f"{settings.RAG_QUERY_REWRITE_ENABLED}"
    )

    print("=" * 70)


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


def print_rewrite_report():

    if not rewrite_latencies:
        return

    avg_rewrite = (
        sum(rewrite_latencies)
        / len(rewrite_latencies)
    )

    avg_retrieval = (
        sum(rewritten_retrieval_latencies)
        / len(rewritten_retrieval_latencies)
    )

    unchanged_count = sum(
        record["original_query"].strip()
        == record["rewritten_query"].strip()
        for record in rewrite_records
    )

    print("\n" + "=" * 70)
    print("QUERY REWRITING PERFORMANCE")
    print("=" * 70)

    print(
        f"Total queries evaluated: "
        f"{len(rewrite_latencies)}"
    )

    print(
        f"Average rewriting latency: "
        f"{avg_rewrite:.2f} ms"
    )

    print(
        f"Average retrieval latency: "
        f"{avg_retrieval:.2f} ms"
    )

    print(
        f"Average combined latency: "
        f"{avg_rewrite + avg_retrieval:.2f} ms"
    )

    print(
        f"Minimum rewriting latency: "
        f"{min(rewrite_latencies):.2f} ms"
    )

    print(
        f"Maximum rewriting latency: "
        f"{max(rewrite_latencies):.2f} ms"
    )

    print(f"Unchanged queries: {unchanged_count}")

    print("=" * 70)


def save_rewrite_records():

    output_path = (
        Path(__file__).parent
        / "rewrite_results.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            rewrite_records,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(
        f"\nRewrite results saved to: "
        f"{output_path}"
    )


def save_multi_query_records():

    output_path = (
        Path(__file__).parent
        / "multi_query_results.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            multi_query_records,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(
        f"\nMulti-query results saved to: "
        f"{output_path}"
    )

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
                "Rewritten": rewritten_search,
                "MultiQuery": multi_query_adapter,
                "Decomposed": decomposition_adapter,
                "Routed": routed_adapter,
            },
            k=5,
        )

        print_report(report)
        
        print_rewrite_report()
        print_multi_query_report()
        print_routing_report()

        save_rewrite_records()
        save_multi_query_records()

    finally:

        await database.close()
        await embedding_service.close()
        await llm_service.client.close()

if __name__ == "__main__":

    asyncio.run(main())