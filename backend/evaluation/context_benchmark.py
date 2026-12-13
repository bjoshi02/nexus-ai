import asyncio
import json

from pathlib import Path
from statistics import mean
from time import perf_counter

from backend.app.core.config import settings

from backend.app.rag.rag_pipeline import (
    multi_query_reranking_retriever,
    database,
    embedding_service,
    llm_service,
)

from backend.app.rag.context_optimizer import (
    ContextOptimizer,
)

from backend.app.rag.context_compressor import (
    ContextCompressor,
)

from backend.app.rag.token_counter import (
    token_counter,
)

from backend.evaluation.metrics import (
    token_reduction,
    compression_ratio,
    chunk_retention_rate,
    evidence_retention_rate,
    subquestion_coverage_at_k,
)


BASE_DIR = Path(__file__).parent

DATASET_PATHS = [
    BASE_DIR / "dataset.json",
    BASE_DIR / "decomposition_dataset.json",
]

OUTPUT_PATH = (
    BASE_DIR / "context_results.json"
)

TOP_K = 10

CONTEXT_BUDGET = (
    settings.RAG_CONTEXT_MAX_TOKENS
)


compressor = ContextCompressor(
    max_sentences=3,
    neighbor_window=1,
    min_sentences_to_compress=4,
)


optimizer = ContextOptimizer(
    token_counter=token_counter,
    max_context_tokens=CONTEXT_BUDGET,
    dedup_enabled=True,
    compression_enabled=False,
)


compressed_optimizer = ContextOptimizer(
    token_counter=token_counter,
    max_context_tokens=CONTEXT_BUDGET,
    dedup_enabled=True,
    compressor=compressor,
    compression_enabled=True,
)


def load_datasets() -> list[dict]:

    dataset = []

    for path in DATASET_PATHS:

        with path.open(
            encoding="utf-8"
        ) as file:

            items = json.load(file)

        for item in items:

            dataset.append({
                **item,
                "dataset": path.stem,
            })

    if not dataset:
        raise ValueError(
            "Evaluation dataset is empty"
        )

    return dataset


def count_context_tokens(results) -> int:

    context = "\n\n".join(
        optimizer._format_context_block(
            result,
            reference_id=index,
        )
        for index, result in enumerate(
            results,
            start=1,
        )
    )

    return token_counter.count(context)


def get_chunk_ids(results) -> list[str]:

    return [
        str(result.chunk_id)
        for result in results
    ]


def calculate_coverage(
    item: dict,
    results,
) -> float | None:

    if not item.get("subquestions"):
        return None

    relevant_groups = [
        subquestion["relevant_chunk_ids"]
        for subquestion in item["subquestions"]
    ]

    return subquestion_coverage_at_k(
        retrieved_ids=get_chunk_ids(results),
        relevant_groups=relevant_groups,
        k=TOP_K,
    )


def evaluate_configuration(
    item: dict,
    original,
    optimized,
    latency_ms: float,
) -> dict:

    original_tokens = count_context_tokens(
        original
    )

    optimized_tokens = count_context_tokens(
        optimized
    )

    original_ids = get_chunk_ids(original)

    optimized_ids = get_chunk_ids(optimized)

    relevant_ids = item["relevant_chunk_ids"]

    original_by_id = {
        str(result.chunk_id): result
        for result in original
    }

    changed_chunks = sum(
        result.content
        != original_by_id[
            str(result.chunk_id)
        ].content
        for result in optimized
    )

    return {
        "id": item["id"],
        "dataset": item["dataset"],
        "query": item["query"],

        "original_tokens": original_tokens,
        "optimized_tokens": optimized_tokens,

        "token_reduction": token_reduction(
            original_tokens,
            optimized_tokens,
        ),

        "compression_ratio": compression_ratio(
            original_tokens,
            optimized_tokens,
        ),

        "original_chunks": len(original),
        "optimized_chunks": len(optimized),

        "chunk_retention": chunk_retention_rate(
            len(original),
            len(optimized),
        ),

        "evidence_retention": (
            evidence_retention_rate(
                original_ids,
                optimized_ids,
                relevant_ids,
            )
        ),

        "coverage": calculate_coverage(
            item,
            optimized,
        ),

        "changed_chunks": changed_chunks,

        "latency_ms": latency_ms,

        "original_chunk_ids": original_ids,
        "optimized_chunk_ids": optimized_ids,

        "within_budget": (
            optimized_tokens <= CONTEXT_BUDGET
        ),

        "passages": [
            {
                "chunk_id": str(result.chunk_id),
                "source": result.chunk.source,
                "original_content": (
                    original_by_id[
                        str(result.chunk_id)
                    ].content
                ),
                "optimized_content": result.content,
            }
            for result in optimized
        ],
    }


def mean_or_none(values):

    valid = [
        value
        for value in values
        if value is not None
    ]

    return mean(valid) if valid else None


def summarize(records: list[dict]) -> dict:

    total_original = sum(
        record["original_tokens"]
        for record in records
    )

    total_optimized = sum(
        record["optimized_tokens"]
        for record in records
    )

    coverage_values = [
        record["coverage"]
        for record in records
        if record["coverage"] is not None
    ]

    return {
        "questions": len(records),

        "avg_original_tokens": mean(
            r["original_tokens"]
            for r in records
        ),

        "avg_optimized_tokens": mean(
            r["optimized_tokens"]
            for r in records
        ),

        "token_reduction": token_reduction(
            total_original,
            total_optimized,
        ),

        "compression_ratio": compression_ratio(
            total_original,
            total_optimized,
        ),

        "avg_chunk_retention": mean(
            r["chunk_retention"]
            for r in records
        ),

        "avg_evidence_retention": mean_or_none(
            r["evidence_retention"]
            for r in records
        ),

        "avg_coverage": mean_or_none(
            coverage_values
        ),

        "full_coverage_rate": (
            mean(
                value == 1.0
                for value in coverage_values
            )
            if coverage_values
            else None
        ),

        "avg_latency_ms": mean(
            r["latency_ms"]
            for r in records
        ),

        "budget_violations": sum(
            not r["within_budget"]
            for r in records
        ),

        "total_changed_chunks": sum(
            r["changed_chunks"]
            for r in records
        ),

        "empty_retrievals": sum(
            r["original_chunks"] == 0
            for r in records
        ),

        "evidence_evaluable_queries": sum(
            r["evidence_retention"] is not None
            for r in records
        ),
    }


async def run_benchmark() -> dict:

    dataset = load_datasets()

    configurations = {
        "Baseline": (
            lambda query, results: list(results)
        ),

        "Deduplicated": (
            lambda query, results:
                optimizer.deduplicate(results)
        ),

        "Budgeted": (
            lambda query, results:
                optimizer.optimize(
                    results=results,
                    query=query,
                )
        ),

        "Compressed": (
            lambda query, results:
                compressed_optimizer.optimize(
                    results=results,
                    query=query,
                )
        ),
    }

    records = {
        name: []
        for name in configurations
    }

    for index, item in enumerate(
        dataset,
        start=1,
    ):

        print(
            f"[{index}/{len(dataset)}] "
            f"{item['query']}"
        )

        # Retrieve once for a fair comparison.
        original = (
            await multi_query_reranking_retriever.search(
                query=item["query"],
                top_k=TOP_K,
                threshold=(
                    settings.RAG_SIMILARITY_THRESHOLD
                ),
            )
        )

        for name, optimize in configurations.items():

            start = perf_counter()

            optimized = optimize(
                item["query"],
                original,
            )

            latency_ms = (
                perf_counter() - start
            ) * 1000

            record = evaluate_configuration(
                item=item,
                original=original,
                optimized=optimized,
                latency_ms=latency_ms,
            )

            records[name].append(record)

    return {
        name: {
            **summarize(items),
            "records": items,
        }
        for name, items in records.items()
    }


def format_percent(value) -> str:

    if value is None:
        return "N/A"

    return f"{value * 100:.2f}%"


def print_report(report: dict):

    print("\n" + "=" * 120)

    print(
        "NEXUSAI CONTEXT OPTIMIZATION BENCHMARK"
    )

    print("=" * 120)

    print(
        f"Top-K: {TOP_K} | "
        f"Context budget: {CONTEXT_BUDGET}"
    )

    print("-" * 120)

    print(
        f"{'Configuration':<16}"
        f"{'Avg Tokens':>12}"
        f"{'Reduction':>12}"
        f"{'Retention':>12}"
        f"{'Evidence':>12}"
        f"{'Coverage':>12}"
        f"{'Avg(ms)':>12}"
        f"{'Violations':>12}"
    )

    print("-" * 120)

    for name, stats in report.items():

        print(
            f"{name:<16}"
            f"{stats['avg_optimized_tokens']:>12.2f}"
            f"{format_percent(stats['token_reduction']):>12}"
            f"{format_percent(stats['avg_chunk_retention']):>12}"
            f"{format_percent(stats['avg_evidence_retention']):>12}"
            f"{format_percent(stats['avg_coverage']):>12}"
            f"{stats['avg_latency_ms']:>12.3f}"
            f"{stats['budget_violations']:>12}"
        )

    print("=" * 120)


async def main():

    await database.connect()

    try:
        
        report = await run_benchmark()

        print_report(report)

        with OUTPUT_PATH.open(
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
            f"\nResults saved to: {OUTPUT_PATH}"
        )

    finally:

        await database.close()

        await embedding_service.close()

        await llm_service.client.close()


if __name__ == "__main__":

    asyncio.run(main())