"""Compare ordinary and evidence-aware context selection on one retrieval snapshot."""
import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from backend.app.core.config import settings
from backend.app.database.connection import database
from backend.app.rag.context_optimizer import ContextOptimizer
from backend.app.rag.evidence_plan import EvidenceBatch, chunk_key
from backend.app.rag.rag_pipeline import rag_pipeline
from backend.app.services.embedding_service import embedding_service
from backend.app.services.llm_service import llm_service
from backend.evaluation.metrics import subquestion_coverage_at_k


async def retrieve_once(query: str, top_k: int):
    resolver = rag_pipeline.temporal_query_resolver
    try:
        targets = resolver.resolve(query) if resolver is not None else ()
    except ValueError as error:
        # Match the live pipeline's fail-closed policy for unsupported dates.
        print(f"Unresolved: {query} — {error}")
        return []
    if targets:
        return await rag_pipeline._retrieve_temporal(
            question=query,
            top_k=top_k,
            threshold=settings.RAG_SIMILARITY_THRESHOLD,
            targets=targets,
        )
    # Explicitly evaluate decomposition regardless of the production router
    # feature flag, as this dataset is designed for multi-target retrieval.
    return await rag_pipeline.decomposition_retriever.search(
        query=query,
        top_k=top_k,
        threshold=settings.RAG_SIMILARITY_THRESHOLD,
    )


def summarize(records):
    tracked = [record for record in records if record["provenance_coverage"] is not None]
    return {
        "queries": len(records),
        "avg_ground_truth_coverage": mean(r["ground_truth_coverage"] for r in records),
        "full_ground_truth_rate": mean(r["ground_truth_coverage"] == 1.0 for r in records),
        "tracked_queries": len(tracked),
        "avg_provenance_coverage": (
            mean(r["provenance_coverage"] for r in tracked) if tracked else None
        ),
        "full_provenance_rate": (
            mean(r["provenance_coverage"] == 1.0 for r in tracked) if tracked else None
        ),
        "avg_context_tokens": mean(r["context_tokens"] for r in records),
        "empty_context_rate": mean(not r["selected_chunk_ids"] for r in records),
        "budget_violations": sum(r["budget_violation"] for r in records),
        "avg_optimization_ms": mean(r["optimization_ms"] for r in records),
        "records": records,
    }


async def main(args):
    dataset_path = Path(__file__).parent / "decomposition_dataset.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if args.limit is not None:
        dataset = dataset[:args.limit]
    if not dataset:
        raise ValueError("Dataset must not be empty")
    original = rag_pipeline.context_optimizer
    if original is None:
        raise RuntimeError("A context optimizer must be configured")

    optimizers = {
        budget: ContextOptimizer(
            token_counter=original.token_counter,
            max_context_tokens=budget,
            dedup_enabled=original.dedup_enabled,
            compressor=original.compressor,
            compression_enabled=original.compression_enabled,
        )
        for budget in args.budgets
    }
    records = {
        budget: {"baseline": [], "coverage_aware": []}
        for budget in args.budgets
    }
    retrieval_records = []
    try:
        await database.connect()
        for item in dataset:
            query = item["query"]
            relevant_groups = [
                [str(chunk_id) for chunk_id in sub["relevant_chunk_ids"]]
                for sub in item["subquestions"]
            ]
            start = perf_counter()
            retrieved = await retrieve_once(query, args.top_k)
            retrieval_ms = (perf_counter() - start) * 1000
            plan = retrieved if isinstance(retrieved, EvidenceBatch) else None
            baseline_candidates = (
                list(plan.candidates[:args.top_k]) if plan is not None
                else list(retrieved)[:args.top_k]
            )
            planned_input = retrieved if plan is not None else baseline_candidates
            retrieval_records.append({
                "id": item["id"],
                "query": query,
                "latency_ms": retrieval_ms,
                "candidate_count": len(plan.candidates) if plan is not None else len(retrieved),
                "baseline_top_k_ids": [chunk_key(r) for r in baseline_candidates],
                "coverage_aware_top_k_ids": [chunk_key(r) for r in retrieved],
                "required_groups": (
                    [{"label": group.label, "candidate_ids": sorted(group.candidate_ids),
                      "ranked_candidate_ids": list(group.ranked_candidate_ids)}
                     for group in plan.groups] if plan is not None else []
                ),
            })
            for budget, optimizer in optimizers.items():
                for name, values in (
                    ("baseline", baseline_candidates),
                    ("coverage_aware", planned_input),
                ):
                    start = perf_counter()
                    selected = optimizer.optimize(values, query=query)
                    elapsed_ms = (perf_counter() - start) * 1000
                    context_tokens = optimizer.context_tokens(selected)
                    ids = [chunk_key(r) for r in selected]
                    records[budget][name].append({
                        "id": item["id"],
                        "query": query,
                        "selected_chunk_ids": ids,
                        "ground_truth_coverage": subquestion_coverage_at_k(
                            retrieved_ids=ids, relevant_groups=relevant_groups, k=args.top_k,
                        ),
                        "provenance_coverage": (
                            plan.coverage(selected) if plan is not None and plan.groups else None
                        ),
                        "context_tokens": context_tokens,
                        "budget_violation": context_tokens > budget,
                        "optimization_ms": elapsed_ms,
                    })
            print(f"Evaluated {item['id']}: {query}")
    finally:
        await database.close()
        await embedding_service.close()
        await llm_service.client.close()

    report = {
        "top_k": args.top_k,
        "queries": len(dataset),
        "avg_shared_retrieval_ms": mean(r["latency_ms"] for r in retrieval_records),
        "retrieval": retrieval_records,
        "budgets": {
            str(budget): {
                name: summarize(values) for name, values in by_method.items()
            }
            for budget, by_method in records.items()
        },
    }
    print("\nNEXUSAI EVIDENCE PRESERVATION BENCHMARK")
    print(f"{'Budget':>7} {'Method':<16} {'GT cov.':>9} {'Prov. cov.':>10}"
          f" {'Full GT':>9} {'Avg tokens':>11} {'Empty':>8} {'Viol.':>6} {'Opt. ms':>9}")
    for budget, by_method in report["budgets"].items():
        for name, metrics in by_method.items():
            coverage = metrics["avg_provenance_coverage"]
            provenance = f"{coverage:.4f}" if coverage is not None else "N/A"
            print(
                f"{budget:>7} {name:<16} {metrics['avg_ground_truth_coverage']:>9.4f}"
                f" {provenance:>10} {metrics['full_ground_truth_rate']:>9.4f}"
                f" {metrics['avg_context_tokens']:>11.1f}"
                f" {metrics['empty_context_rate']:>8.2%}"
                f" {metrics['budget_violations']:>6d}"
                f" {metrics['avg_optimization_ms']:>9.3f}"
            )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Results saved: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=5, choices=range(1, 11))
    parser.add_argument("--budgets", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", default="backend/evaluation/results/day32/evidence_preservation.json")
    args = parser.parse_args()
    if any(budget <= 0 for budget in args.budgets) or (args.limit is not None and args.limit <= 0):
        parser.error("Budgets and limit must be positive")
    asyncio.run(main(args))
