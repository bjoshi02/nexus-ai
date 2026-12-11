import math

from backend.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    ndcg_at_k,
)


retrieved = ["103", "101", "105", "104", "102"]
relevant = {"101", "104"}


def test_precision():
    assert precision_at_k(
        retrieved, relevant, 5
    ) == 0.4


def test_recall():
    assert recall_at_k(
        retrieved, relevant, 5
    ) == 1.0


def test_reciprocal_rank():
    assert reciprocal_rank(
        retrieved, relevant, 5
    ) == 0.5


def test_ndcg():

    expected_dcg = (
        1 / math.log2(3)
        + 1 / math.log2(5)
    )

    expected_idcg = (
        1 / math.log2(2)
        + 1 / math.log2(3)
    )

    assert math.isclose(
        ndcg_at_k(retrieved, relevant, 5),
        expected_dcg / expected_idcg,
    )


def test_perfect_retrieval():

    results = ["101", "104"]

    assert precision_at_k(results, relevant, 2) == 1.0
    assert recall_at_k(results, relevant, 2) == 1.0
    assert reciprocal_rank(results, relevant, 2) == 1.0
    assert ndcg_at_k(results, relevant, 2) == 1.0


def test_no_relevant_results():

    results = ["201", "202"]

    assert precision_at_k(results, relevant, 2) == 0.0
    assert recall_at_k(results, relevant, 2) == 0.0
    assert reciprocal_rank(results, relevant, 2) == 0.0
    assert ndcg_at_k(results, relevant, 2) == 0.0