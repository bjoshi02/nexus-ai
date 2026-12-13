import math


def precision_at_k(
    retrieved: list[str],
    relevant: set[str],
    k: int,
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    top_k = set(retrieved[:k])

    hits = len(top_k & relevant)

    return hits / k


def recall_at_k(
    retrieved: list[str],
    relevant: set[str],
    k: int,
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    if not relevant:
        return 0.0

    top_k = set(retrieved[:k])

    hits = len(top_k & relevant)

    return hits / len(relevant)


def reciprocal_rank(
    retrieved: list[str],
    relevant: set[str],
    k: int,
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    for rank, chunk_id in enumerate(
        retrieved[:k],
        start=1,
    ):
        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    retrieved: list[str],
    relevant: set[str],
    k: int,
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    if not relevant:
        return 0.0

    dcg = 0.0
    seen = set()

    for rank, chunk_id in enumerate(
        retrieved[:k],
        start=1,
    ):
        if chunk_id in relevant and chunk_id not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(chunk_id)

    ideal_count = min(len(relevant), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg


def subquestion_coverage_at_k(
    retrieved_ids: list[str],
    relevant_groups: list[list[str]],
    k: int = 5,
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    if not relevant_groups:
        raise ValueError(
            "Relevant groups cannot be empty"
        )

    if any(not group for group in relevant_groups):
        raise ValueError(
            "Each subquestion must have relevant chunks"
        )

    retrieved = set(retrieved_ids[:k])

    covered = sum(
        bool(retrieved.intersection(group))
        for group in relevant_groups
    )

    return covered / len(relevant_groups)