import asyncio
import hashlib
import json
import uuid

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

from backend.app.core.config import settings
from backend.app.database.connection import database
from backend.app.services.embedding_service import embedding_service
from backend.app.services.llm_service import llm_service
from backend.app.rag.rag_pipeline import rag_pipeline
from backend.evaluation.answer_evaluator import AnswerEvaluator


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "answer_dataset.json"

RESULTS_DIR = BASE_DIR / "results" / "answer_benchmarks"

DATASET_VERSION = "1.1.0"

VALID_CATEGORIES = {
    "factual",
    "multi_part",
    "unanswerable",
    "adversarial",
    "temporal",
    "comparison",
}

REQUIRED_FIELDS = {
    "id",
    "question",
    "expected_answer",
    "answerable",
    "category",
}


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_dataset() -> list[dict]:
    with DATASET_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError(
            "Answer evaluation dataset must be "
            "a non-empty JSON list."
        )

    seen_ids = set()

    for index, case in enumerate(dataset):
        location = f"Dataset case at index {index}"

        if not isinstance(case, dict):
            raise ValueError(
                f"{location} must be a JSON object."
            )

        missing_fields = REQUIRED_FIELDS - case.keys()

        if missing_fields:
            raise ValueError(
                f"{location} is missing fields: "
                f"{sorted(missing_fields)}"
            )

        case_id = case["id"]

        if (
            not isinstance(case_id, str)
            or not case_id.strip()
        ):
            raise ValueError(
                f"{location} has an invalid ID."
            )

        if case_id in seen_ids:
            raise ValueError(
                f"Duplicate dataset ID: {case_id}"
            )

        seen_ids.add(case_id)

        for field in (
            "question",
            "expected_answer",
        ):
            value = case[field]

            if (
                not isinstance(value, str)
                or not value.strip()
            ):
                raise ValueError(
                    f"{case_id}: '{field}' must be "
                    "a non-empty string."
                )

        if not isinstance(case["answerable"], bool):
            raise ValueError(
                f"{case_id}: 'answerable' must be "
                "a boolean."
            )

        category = case["category"]

        if (
            not isinstance(category, str)
            or category not in VALID_CATEGORIES
        ):
            raise ValueError(
                f"{case_id}: invalid category "
                f"'{category}'. Expected one of "
                f"{sorted(VALID_CATEGORIES)}."
            )

        expected_facts = case.get("expected_facts")

        if expected_facts is not None:
            if not isinstance(expected_facts, list) or not expected_facts:
                raise ValueError(
                    f"{case_id}: 'expected_facts' must be "
                    "a non-empty list when provided."
                )

            for fact_index, fact in enumerate(expected_facts):
                location = (
                    f"{case_id}: expected_facts[{fact_index}]"
                )

                if not isinstance(fact, dict):
                    raise ValueError(
                        f"{location} must be a JSON object."
                    )

                if not isinstance(fact.get("field"), str):
                    raise ValueError(
                        f"{location}: 'field' must be a string."
                    )

                if (
                    not isinstance(fact.get("value"), (int, float))
                    or isinstance(fact.get("value"), bool)
                ):
                    raise ValueError(
                        f"{location}: 'value' must be numeric."
                    )

                is_change_fact = fact["field"].endswith("_change")

                required_fields = (
                    {"from_year", "to_year", "operation"}
                    if is_change_fact
                    else {"year"}
                )

                missing = required_fields - fact.keys()

                if missing:
                    raise ValueError(
                        f"{location}: missing fields "
                        f"{sorted(missing)}."
                    )

                for year_field in required_fields & {
                    "year", "from_year", "to_year"
                }:
                    if (
                        not isinstance(fact[year_field], int)
                        or isinstance(fact[year_field], bool)
                    ):
                        raise ValueError(
                            f"{location}: '{year_field}' "
                            "must be an integer."
                        )

                if is_change_fact and fact["operation"] not in {
                    "increase", "decrease"
                }:
                    raise ValueError(
                        f"{location}: unsupported operation."
                    )

    return dataset


def calculate_dataset_hash() -> str:
    dataset_bytes = DATASET_PATH.read_bytes()

    return hashlib.sha256(
        dataset_bytes
    ).hexdigest()


def build_run_metadata(
    run_id: str,
    started_at: str,
) -> dict:
    return {
        "run_id": run_id,
        "started_at": started_at,
        "dataset": {
            "name": DATASET_PATH.name,
            "version": DATASET_VERSION,
            "sha256": calculate_dataset_hash(),
        },
        "models": {
            "provider": llm_service.provider,
            "answer_generation_model": llm_service.model,
            "answer_generation_max_tokens": (
                llm_service.max_tokens
            ),
            "answer_generation_temperature": (
                settings.LLM_TEMPERATURE
            ),
            "embedding_model": settings.EMBEDDING_MODEL,
        },
        "evaluation_config": {
            "judge_provider": llm_service.provider,
            "judge_model": llm_service.model,
            "judge_temperature": 0.0,
            "judge_max_tokens": 1024,
            "numeric_consistency_enabled": True,
            "citation_validation_enabled": (
                settings.RAG_CITATION_VALIDATION_ENABLED
            ),
            "citations_required": (
                settings.RAG_REQUIRE_CITATIONS
            ),
            "structured_fact_scoring_enabled": True,
            "numeric_consistency_enabled": True,
        },
        "rag_config": {
            "top_k": settings.RAG_TOP_K,
            "similarity_threshold": (
                settings.RAG_SIMILARITY_THRESHOLD
            ),
            "query_rewrite_enabled": (
                settings.RAG_QUERY_REWRITE_ENABLED
            ),
            "query_decomposition_enabled": (
                settings.RAG_QUERY_DECOMPOSITION_ENABLED
            ),
            "context_optimization_enabled": (
                settings.RAG_CONTEXT_OPTIMIZATION_ENABLED
            ),
            "context_dedup_enabled": (
                settings.RAG_CONTEXT_DEDUP_ENABLED
            ),
            "context_compression_enabled": (
                settings.RAG_CONTEXT_COMPRESSION_ENABLED
            ),
            "context_max_tokens": (
                settings.RAG_CONTEXT_MAX_TOKENS
            ),
        },
        "benchmark_config": {
            "warmup_enabled": True,
            "execution_mode": "sequential",
            "dataset_case_count": None,
        },
    }


def average_metric(
    records: list[dict],
    metric: str,
) -> float | None:
    values = [
        record["evaluation"][metric]
        for record in records
        if record["evaluation"][metric] is not None
    ]

    return mean(values) if values else None


def format_score(
    value: float | None,
) -> str:
    return (
        f"{value:.2%}"
        if value is not None
        else "N/A"
    )


async def run_benchmark() -> tuple[list, list]:
    dataset = load_dataset()

    evaluator = AnswerEvaluator(
        llm_service=llm_service,
    )

    records = []
    failures = []

    print("Warming up RAG pipeline...")

    await rag_pipeline.query(
        question=dataset[0]["question"],
    )

    for index, case in enumerate(
        dataset,
        start=1,
    ):
        question = case["question"]

        print(
            f"[{index}/{len(dataset)}] "
            f"{question}"
        )

        stage = "rag_pipeline"

        try:
            start = perf_counter()

            response = await rag_pipeline.query(
                question=question,
            )

            rag_latency = (
                perf_counter() - start
            ) * 1000

            stage = "answer_evaluator"

            start = perf_counter()

            evaluation = await evaluator.evaluate(
                question=question,
                expected_answer=case["expected_answer"],
                answer=response.answer,
                sources=response.sources,
                answerable=case["answerable"],
                expected_facts=case.get("expected_facts"),
            )

            judge_latency = (
                perf_counter() - start
            ) * 1000

            records.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "question": question,
                    "expected_answer": (
                        case["expected_answer"]
                    ),
                    "answerable": case["answerable"],
                    "expected_facts": case.get("expected_facts"),
                    "generated_answer": response.answer,
                    "sources": [
                        source.model_dump(mode="json")
                        for source in response.sources
                    ],
                    "source_count": len(response.sources),
                    "rag_latency_ms": rag_latency,
                    "judge_latency_ms": judge_latency,
                    "evaluation": asdict(evaluation),
                }
            )

        except Exception as exc:
            failures.append(
                {
                    "id": case["id"],
                    "question": question,
                    "stage": stage,
                    "error": str(exc),
                }
            )

            print(
                f"Evaluation failed at {stage}: {exc}"
            )

    return records, failures


def print_report(
    records: list[dict],
    failures: list[dict],
) -> None:
    print("\n" + "=" * 80)
    print("NEXUSAI ANSWER QUALITY BENCHMARK")
    print("=" * 80)

    print(
        f"Total queries attempted: "
        f"{len(records) + len(failures)}"
    )

    print(
        f"Successfully evaluated: {len(records)}"
    )

    print(
        f"Failed evaluations: {len(failures)}"
    )

    if not records:
        print("No successful evaluations.")
        return

    print("-" * 80)

    metrics = [
        ("Faithfulness", "faithfulness"),
        ("Correctness", "correctness"),
        ("Answer relevance", "relevance"),
        ("Citation support", "citation_support"),
        ("Citation validity", "citation_validity"),
        ("Structured fact score", "structured_fact_score"),
    ]

    for label, metric in metrics:
        score = average_metric(records, metric)

        applicable = sum(
            record["evaluation"][metric] is not None
            for record in records
        )

        print(
            f"{label:<30}"
            f"{format_score(score):>10}"
            f"  ({applicable} cases)"
        )

    citation_pass_rate = mean(
        record["evaluation"]["citations_valid"]
        for record in records
    )

    missing_citation_rate = mean(
        record["evaluation"]["missing_citations"]
        for record in records
    )

    abstention_accuracy = mean(
        record["evaluation"]["abstention_correct"]
        for record in records
    )

    answerable = [
        record
        for record in records
        if record["answerable"]
    ]

    unanswerable = [
        record
        for record in records
        if not record["answerable"]
    ]

    false_abstention_rate = (
        mean(
            record["evaluation"]["abstained"]
            for record in answerable
        )
        if answerable
        else None
    )

    unanswerable_abstention_rate = (
        mean(
            record["evaluation"]["abstained"]
            for record in unanswerable
        )
        if unanswerable
        else None
    )

    print("-" * 80)

    print(
        f"{'Citation validation pass rate':<35}"
        f"{citation_pass_rate:>10.2%}"
    )

    print(
        f"{'Missing citation rate':<35}"
        f"{missing_citation_rate:>10.2%}"
    )

    print(
        f"{'Abstention accuracy':<35}"
        f"{abstention_accuracy:>10.2%}"
    )

    print(
        f"{'False abstention rate':<35}"
        f"{format_score(false_abstention_rate):>10}"
    )

    print(
        f"{'Unanswerable abstention rate':<35}"
        f"{format_score(unanswerable_abstention_rate):>10}"
    )

    print("-" * 80)

    avg_rag_latency = mean(
        record["rag_latency_ms"]
        for record in records
    )

    avg_judge_latency = mean(
        record["judge_latency_ms"]
        for record in records
    )

    avg_sources = mean(
        record["source_count"]
        for record in records
    )

    print(
        f"Average RAG latency: "
        f"{avg_rag_latency:.2f} ms"
    )

    print(
        f"Average judge latency: "
        f"{avg_judge_latency:.2f} ms"
    )

    print(
        f"Average source count: "
        f"{avg_sources:.2f}"
    )

    print("=" * 80)


def print_category_report(
    records: list[dict],
) -> None:
    print("\n" + "=" * 80)
    print("CATEGORY-WISE ANSWER EVALUATION")
    print("=" * 80)

    print(
        f"{'Category':<20}"
        f"{'Count':>7}"
        f"{'Faithfulness':>15}"
        f"{'Correctness':>15}"
        f"{'Relevance':>15}"
    )

    print("-" * 80)

    categories = sorted(
        {
            record["category"]
            for record in records
        }
    )

    for category in categories:
        group = [
            record
            for record in records
            if record["category"] == category
        ]

        faithfulness = format_score(
            average_metric(group, "faithfulness")
        )

        correctness = format_score(
            average_metric(group, "correctness")
        )

        relevance = format_score(
            average_metric(group, "relevance")
        )

        print(
            f"{category:<20}"
            f"{len(group):>7}"
            f"{faithfulness:>15}"
            f"{correctness:>15}"
            f"{relevance:>15}"
        )

    print("=" * 80)


def save_results(
    metadata: dict,
    records: list[dict],
    failures: list[dict],
) -> Path:
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata["completed_at"] = utc_timestamp()
    metadata["benchmark_config"]["dataset_case_count"] = (
        len(records) + len(failures)
    )

    payload = {
        "metadata": metadata,
        "total_attempted": len(records) + len(failures),
        "successful": len(records),
        "failed": len(failures),
        "records": records,
        "failures": failures,
    }

    results_path = (
        RESULTS_DIR
        / f"answer_benchmark_{metadata['run_id']}.json"
    )

    with results_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            payload,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"\nResults saved to: {results_path}"
    )

    return results_path


async def main():
    run_id = str(uuid.uuid4())
    started_at = utc_timestamp()

    print("=" * 80)
    print("NEXUSAI ANSWER QUALITY BENCHMARK")
    print("=" * 80)
    print(f"Run ID: {run_id}")
    print(f"Started at: {started_at}")
    print(f"Provider: {llm_service.provider}")
    print(f"Model: {llm_service.model}")

    dataset = load_dataset()

    metadata = build_run_metadata(
        run_id=run_id,
        started_at=started_at,
    )

    metadata["benchmark_config"]["dataset_case_count"] = (
        len(dataset)
    )

    await database.connect()

    try:
        records, failures = await run_benchmark()

        print_report(
            records,
            failures,
        )

        print_category_report(records)

        save_results(
            metadata,
            records,
            failures,
        )

    finally:
        await database.close()
        await embedding_service.close()
        await llm_service.client.close()


if __name__ == "__main__":
    asyncio.run(main())
