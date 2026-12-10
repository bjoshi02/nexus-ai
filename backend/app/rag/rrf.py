from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class FusedRank:
    chunk_id: str
    score: float
    ranks: dict[str, int]


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[str]],
    k: int = 60,
    top_k: int = 5,
) -> list[FusedRank]:

    if k < 0:
        raise ValueError("k must be non-negative")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    scores = defaultdict(float)
    ranks = defaultdict(dict)

    for retriever_name, chunk_ids in ranked_lists.items():

        seen = set()

        for rank, chunk_id in enumerate(
            chunk_ids,
            start=1,
        ):
            if chunk_id in seen:
                continue

            seen.add(chunk_id)

            scores[chunk_id] += 1 / (k + rank)

            ranks[chunk_id][retriever_name] = rank

    sorted_ids = sorted(
        scores,
        key=lambda chunk_id: (
            -scores[chunk_id],
            chunk_id,
        ),
    )

    return [
        FusedRank(
            chunk_id=chunk_id,
            score=scores[chunk_id],
            ranks=dict(ranks[chunk_id]),
        )
        for chunk_id in sorted_ids[:top_k]
    ]
