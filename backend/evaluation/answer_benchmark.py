import asyncio
import json

from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from backend.app.database.connection import (
    database,
)

from backend.app.services.embedding_service import (
    embedding_service,
)

from backend.app.services.llm_service import (
    llm_service,
)

from backend.app.rag.rag_pipeline import (
    rag_pipeline,
)

from backend.evaluation.answer_evaluator import (
    AnswerEvaluator,
)


BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "answer_dataset.json"

RESULTS_PATH = BASE_DIR / "answer_results.json"


def load_dataset() -> list[dict]:

    with DATASET_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:

        raise ValueError(
            "Answer evaluation dataset is empty "
            "or invalid"
        )

    return dataset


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
                expected_answer=(
                    case["expected_answer"]
                ),
                answer=response.answer,
                sources=response.sources,
                answerable=case["answerable"],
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
                    "generated_answer": response.answer,
                    "sources": [
                        source.model_dump(
                            mode="json"
                        )
                        for source in response.sources
                    ],
                    "source_count": len(
                        response.sources
                    ),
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
                f"Evaluation failed "
                f"at {stage}: {exc}"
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
    ]

    for label, metric in metrics:

        score = average_metric(
            records,
            metric,
        )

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
            average_metric(
                group,
                "faithfulness",
            )
        )

        correctness = format_score(
            average_metric(
                group,
                "correctness",
            )
        )

        relevance = format_score(
            average_metric(
                group,
                "relevance",
            )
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
    records: list[dict],
    failures: list[dict],
) -> None:

    payload = {
        "total_attempted": (
            len(records) + len(failures)
        ),
        "successful": len(records),
        "failed": len(failures),
        "records": records,
        "failures": failures,
    }

    with RESULTS_PATH.open(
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
        f"\nResults saved to: {RESULTS_PATH}"
    )


async def main():

    await database.connect()

    try:

        records, failures = (
            await run_benchmark()
        )

        print_report(
            records,
            failures,
        )

        print_category_report(
            records,
        )

        save_results(
            records,
            failures,
        )

    finally:

        await database.close()

        await embedding_service.close()

        await llm_service.client.close()


if __name__ == "__main__":

    asyncio.run(main())