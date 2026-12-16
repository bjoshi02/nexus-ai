import pytest

from backend.app.rag.query_router import (
    QueryRouter,
    RetrievalStrategy,
)


@pytest.mark.parametrize(
    "query, expected_strategy",
    [
        (
            "What is policy HR-102?",
            RetrievalStrategy.SPARSE,
        ),
        (
            "Compare annual leave and sick leave",
            RetrievalStrategy.MULTI_QUERY,
        ),
        (
            "Compare HR-102 and HR-103",
            RetrievalStrategy.MULTI_QUERY,
        ),
        (
            "What is the WFH policy?",
            RetrievalStrategy.RERANKED,
        ),
        (
            "What is the hotel reimbursement cap?",
            RetrievalStrategy.RERANKED,
        ),
        (
            "compare full-time and contract employees",
            RetrievalStrategy.MULTI_QUERY,
        ),
    ],
)
def test_query_routing(query, expected_strategy):

    router = QueryRouter()

    decision = router.route(query)

    assert decision.strategy == expected_strategy
    assert decision.reason


@pytest.mark.parametrize("query", ["", " ", "\n"])
def test_empty_query(query):

    router = QueryRouter()

    with pytest.raises(ValueError):
        router.route(query)