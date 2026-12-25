"""Per-request target provenance and exact, bounded target-cover selection."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product
from math import prod
from typing import TypeVar, Generic


ResultT = TypeVar("ResultT")


def chunk_key(result) -> str:
    return str(result.chunk.id)


@dataclass(frozen=True)
class EvidenceGroup:
    label: str
    candidate_ids: frozenset[str]
    ranked_candidate_ids: tuple[str, ...] = ()


def round_robin_candidates(
    result_lists: Sequence[Sequence[ResultT]],
) -> list[ResultT]:
    """Retain every unique candidate in deterministic rank-interleaved order."""
    merged = []
    seen = set()
    max_length = max((len(items) for items in result_lists), default=0)
    for rank in range(max_length):
        for items in result_lists:
            if rank >= len(items):
                continue
            result = items[rank]
            key = chunk_key(result)
            if key not in seen:
                merged.append(result)
                seen.add(key)
    return merged


class EvidenceBatch(list[ResultT], Generic[ResultT]):
    """List-compatible top-k results plus independent request-local provenance.

    The original, uncompressed candidate pool is retained so the optimizer can
    select a cheaper anchor outside the initial top-k if necessary. Groups mean
    that a candidate was retrieved for that target, not that it proves a fact.
    """

    def __init__(
        self,
        selected: Sequence[ResultT],
        candidates: Sequence[ResultT],
        groups: Sequence[EvidenceGroup],
        top_k: int,
    ):
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        super().__init__(selected)
        self.candidates = tuple(candidates)
        self.groups = tuple(groups)
        self.top_k = top_k

    def missing_groups(self, results: Sequence | None = None) -> tuple[str, ...]:
        ids = {chunk_key(result) for result in (self if results is None else results)}
        return tuple(
            group.label for group in self.groups
            if not group.candidate_ids.intersection(ids)
        )

    def has_full_coverage(self, results: Sequence | None = None) -> bool:
        return not self.missing_groups(results)

    def coverage(self, results: Sequence | None = None) -> float:
        if not self.groups:
            return 1.0
        return 1.0 - len(self.missing_groups(results)) / len(self.groups)


def find_cover(
    candidates: Sequence[ResultT],
    groups: Sequence[EvidenceGroup],
    max_items: int,
    fits: Callable[[list[ResultT]], bool] | None = None,
) -> list[ResultT] | None:
    """Find a complete anchor cover, or None if no such anchor set fits.

    Search is exact over candidate subsets of at most one new anchor per
    uncovered group. Prefer fewer anchors; within that, choose deterministic
    rank order. When given a budget predicate, evaluate actual serialized
    context rather than estimated per-chunk token sums.
    """
    if max_items <= 0:
        raise ValueError("max_items must be positive")
    if not groups:
        return []
    unique = {}
    for result in candidates:
        unique.setdefault(chunk_key(result), result)
    items = list(unique.values())
    key_to_index = {chunk_key(result): index for index, result in enumerate(items)}
    members = [
        tuple(sorted(key_to_index[key] for key in group.candidate_ids if key in key_to_index))
        for group in groups
    ]
    if any(not group for group in members):
        return None

    masks = [0] * len(items)
    for group_index, indices in enumerate(members):
        for index in indices:
            masks[index] |= 1 << group_index
    full_mask = (1 << len(groups)) - 1

    # A minimal cover never needs more anchors than there are groups.
    for limit in range(1, min(max_items, len(groups)) + 1):
        visited: set[tuple[int, ...]] = set()

        def visit(chosen: tuple[int, ...], covered: int):
            if chosen in visited:
                return None
            visited.add(chosen)
            if covered == full_mask:
                selected = [items[index] for index in chosen]
                return selected if fits is None or fits(selected) else None
            if len(chosen) >= limit:
                return None
            # Search the most constrained unresolved target first.
            group_index = min(
                (index for index in range(len(groups)) if not covered & (1 << index)),
                key=lambda index: (len(members[index]), index),
            )
            for index in members[group_index]:
                updated = tuple(sorted((*chosen, index)))
                found = visit(updated, covered | masks[index])
                if found is not None:
                    return found
            return None

        found = visit((), 0)
        if found is not None:
            return found
    return None


def find_ranked_cover(
    candidates: Sequence[ResultT],
    groups: Sequence[EvidenceGroup],
    max_items: int,
    fits: Callable[[list[ResultT]], bool] | None = None,
    max_combinations: int = 10_000,
) -> list[ResultT] | None:
    """Highest rank utility over bounded one-representative-per-target covers.

    A candidate's rank is measured within its own target list, rather than
    comparing unrelated reranker scores. Every proposed set must have complete
    provenance coverage, meet top-k, and pass the caller's exact budget check.
    For unusually large search spaces, fall back to the original exact
    feasibility-oriented cover search to avoid materializing a huge product.
    """
    if max_items <= 0 or max_combinations <= 0:
        raise ValueError("max_items and max_combinations must be positive")
    if not groups:
        return []
    unique = {}
    for result in candidates:
        unique.setdefault(chunk_key(result), result)
    items = list(unique.values())
    indices = {chunk_key(result): i for i, result in enumerate(items)}
    ranked_members = []
    for group in groups:
        ranked = [
            indices[key] for key in group.ranked_candidate_ids
            if key in indices and key in group.candidate_ids
        ]
        remaining = sorted(
            indices[key] for key in group.candidate_ids
            if key in indices and indices[key] not in ranked
        )
        ranked_members.append(tuple(dict.fromkeys([*ranked, *remaining])))
    if any(not members for members in ranked_members):
        return None
    if prod(len(members) for members in ranked_members) > max_combinations:
        return find_cover(items, groups, max_items, fits)

    # Enumerate each unique union of one representative per target.
    covers = {
        tuple(sorted(set(choice)))
        for choice in product(*ranked_members)
        if len(set(choice)) <= max_items
    }
    utilities = [
        {index: 1.0 / rank for rank, index in enumerate(members, start=1)}
        for members in ranked_members
    ]

    def priority(cover):
        utility = sum(
            max(ranks.get(index, 0.0) for index in cover)
            for ranks in utilities
        )
        return (-utility, len(cover), cover)

    # Highest combined per-target reciprocal-rank utility first.
    # Token counts only need to be evaluated until the first feasible cover.
    for cover in sorted(covers, key=priority):
        selected = [items[index] for index in cover]
        if fits is None or fits(selected):
            return selected
    return None


def build_evidence_batch(
    result_lists: Sequence[Sequence[ResultT]],
    top_k: int,
    labels: Sequence[str] | None = None,
) -> EvidenceBatch[ResultT]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if labels is not None and len(labels) != len(result_lists):
        raise ValueError("Each result list must have a target label")
    groups = tuple(
        EvidenceGroup(
            label=labels[index] if labels is not None else f"target-{index + 1}",
            candidate_ids=frozenset(chunk_key(result) for result in results),
            ranked_candidate_ids=tuple(dict.fromkeys(chunk_key(result) for result in results)),
        )
        for index, results in enumerate(result_lists)
    )
    candidates = round_robin_candidates(result_lists)
    baseline = candidates[:top_k]
    batch = EvidenceBatch(baseline, candidates, groups, top_k)
    if batch.has_full_coverage():
        return batch
    anchors = find_cover(candidates, groups, top_k)
    if anchors is None:
        # Keep partial results for list consumers, but expose missing coverage.
        # The live pipeline refuses to generate an answer from this plan.
        return batch
    anchor_ids = {chunk_key(result) for result in anchors}
    selected = anchors + [
        result for result in candidates if chunk_key(result) not in anchor_ids
    ]
    return EvidenceBatch(selected[:top_k], candidates, groups, top_k)
