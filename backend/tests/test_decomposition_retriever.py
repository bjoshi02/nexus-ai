from datetime import date
import unittest
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock
from backend.app.rag.decomposition_retriever import (
    DecompositionRetriever,
)
from types import SimpleNamespace
import pytest
def make_result(
    chunk_id: str,
    source: str = "employee_leave_2026.txt",
):
    return SimpleNamespace(
        chunk=SimpleNamespace(
            id=chunk_id,
            source=source,
            content="Policy content",
        ),
        score=0.5,
        rerank_score=0.9,
        ranks={},
        retrieval_scores={},
    )
@pytest.fixture
def retriever():
    base_retriever = AsyncMock()
    decomposer = AsyncMock()
    return DecompositionRetriever(
        retriever=base_retriever,
        query_decomposer=decomposer,
        per_query_k=3,
    )
def test_round_robin_merge(retriever):
    results = retriever._merge_results(
        result_lists=[
            [
                make_result("A"),
                make_result("B"),
            ],
            [
                make_result("C"),
                make_result("D"),
            ],
        ],
        top_k=4,
    )
    assert [
        result.chunk.id
        for result in results
    ] == ["A", "C", "B", "D"]
def test_duplicate_chunks_removed(retriever):
    results = retriever._merge_results(
        result_lists=[
            [
                make_result("A"),
                make_result("B"),
            ],
            [
                make_result("A"),
                make_result("C"),
            ],
        ],
        top_k=5,
    )
    assert [
        result.chunk.id
        for result in results
    ] == ["A", "B", "C"]
def test_top_k_respected(retriever):
    results = retriever._merge_results(
        result_lists=[
            [make_result("A")],
            [make_result("B")],
            [make_result("C")],
        ],
        top_k=2,
    )
    assert len(results) == 2
def test_empty_result_lists(retriever):
    assert retriever._merge_results(
        result_lists=[],
        top_k=5,
    ) == []
def test_year_prioritization(retriever):
    results = [
        make_result(
            "A",
            "employee_leave_2027.txt",
        ),
        make_result(
            "B",
            "employee_leave_2026.txt",
        ),
    ]
    # Deliberately swap the actual validity periods relative to filenames.
    # The authoritative metadata must win.
    results[0].chunk.effective_from = date(2026, 1, 1)
    results[0].chunk.effective_to = date(2027, 1, 1)
    results[1].chunk.effective_from = date(2027, 1, 1)
    results[1].chunk.effective_to = None
    prioritized = retriever._prioritize_year_matches(
        query="Annual leaves in 2026",
        results=results,
    )
    assert prioritized[0].chunk.id == "A"
@pytest.mark.asyncio
async def test_decomposed_search(retriever):
    retriever.query_decomposer.decompose.return_value = [
        "Annual leave entitlement in 2026",
        "Annual leave entitlement in 2027",
    ]
    retriever.retriever.search.side_effect = [
        [
            make_result(
                "A",
                "employee_leave_2026.txt",
            )
        ],
        [
            make_result(
                "B",
                "employee_leave_2027.txt",
            )
        ],
    ]
    results = await retriever.search(
        query="Compare annual leaves in 2026 and 2027",
        top_k=3,
    )
    assert len(results) == 2
    assert retriever.retriever.search.await_count == 2
    assert {
        result.chunk.source
        for result in results
    } == {
        "employee_leave_2026.txt",
        "employee_leave_2027.txt",
    }
@pytest.mark.asyncio
async def test_metadata_filters_preserved(retriever):
    retriever.query_decomposer.decompose.return_value = [
        "Annual leaves in 2026",
        "Annual leaves in 2027",
    ]
    retriever.retriever.search.return_value = [
        make_result("A")
    ]
    await retriever.search(
        query="Compare annual leaves in 2026 and 2027",
        top_k=3,
        source="policy.txt",
        file_id="file-123",
        page_number=2,
        threshold=0.5,
    )
    for call in (
        retriever.retriever.search.await_args_list
    ):
        assert call.kwargs["source"] == "policy.txt"
        assert call.kwargs["file_id"] == "file-123"
        assert call.kwargs["page_number"] == 2
        assert call.kwargs["threshold"] == 0.5
@pytest.mark.asyncio
async def test_simple_query_fallback(retriever):
    question = "Annual leave entitlement"
    retriever.query_decomposer.decompose.return_value = [
        question
    ]
    retriever.retriever.search.return_value = [
        make_result("A")
    ]
    results = await retriever.search(
        query=question,
        top_k=3,
    )
    assert len(results) == 1
    retriever.retriever.search.assert_awaited_once()
    assert (
        retriever.retriever.search.call_args.kwargs["query"]
        == question
    )
@pytest.mark.asyncio
async def test_missing_year_fallback(retriever):
    question = "Compare annual leaves in 2026 and 2027"
    retriever.query_decomposer.decompose.return_value = [
        "Annual leave entitlement in 2027",
        "Annual leave eligibility in 2027",
    ]
    retriever.retriever.search.return_value = [
        make_result("A")
    ]
    await retriever.search(
        query=question,
        top_k=3,
    )
    retriever.retriever.search.assert_awaited_once()
    assert (
        retriever.retriever.search.call_args.kwargs["query"]
        == question
    )
@pytest.mark.asyncio
async def test_empty_decomposition_results_fallback(
    retriever,
):
    retriever.query_decomposer.decompose.return_value = [
        "Annual leaves in 2026",
        "Annual leaves in 2027",
    ]
    retriever.retriever.search.side_effect = [
        [],
        [],
        [make_result("A")],
    ]
    results = await retriever.search(
        query="Compare annual leaves in 2026 and 2027",
        top_k=3,
    )
    assert len(results) == 1
    assert retriever.retriever.search.await_count == 3
@pytest.mark.asyncio
async def test_empty_query(retriever):
    assert await retriever.search(
        query="   "
    ) == []
    retriever.retriever.search.assert_not_awaited()
@pytest.mark.asyncio
async def test_invalid_top_k(retriever):
    with pytest.raises(ValueError):
        await retriever.search(
            query="Annual leave",
            top_k=0,
        )
@dataclass
class MockResult:
    chunk_id: str
    content: str
    score: float = 0.0
    source: str = "employee_leave_2026.txt"
    rerank_score: float = 0.9
    @property
    def chunk(self):
        return SimpleNamespace(
            id=self.chunk_id,
            content=self.content,
            source=self.source,
        )
class TestDecompositionRetriever(
    unittest.IsolatedAsyncioTestCase
):
    def setUp(self):
        self.retriever = MagicMock()
        self.retriever.search = AsyncMock()
        self.decomposer = MagicMock()
        self.decomposer.decompose = AsyncMock()
        self.decomposition_retriever = (
            DecompositionRetriever(
                retriever=self.retriever,
                query_decomposer=self.decomposer,
            )
        )
    async def test_round_robin_selection(self):
        self.decomposer.decompose.return_value = [
            "Q1",
            "Q2",
        ]
        self.retriever.search.side_effect = [
            [
                MockResult("A", "Document A"),
                MockResult("B", "Document B"),
            ],
            [
                MockResult("C", "Document C"),
                MockResult("D", "Document D"),
            ],
        ]
        results = await self.decomposition_retriever.search(
            query="Complex query",
            top_k=4,
        )
        self.assertEqual(
            [result.chunk_id for result in results],
            ["A", "C", "B", "D"],
        )
    async def test_deduplication(self):
        self.decomposer.decompose.return_value = [
            "Q1",
            "Q2",
        ]
        self.retriever.search.side_effect = [
            [
                MockResult("A", "Document A"),
                MockResult("B", "Document B"),
            ],
            [
                MockResult("A", "Document A"),
                MockResult("C", "Document C"),
            ],
        ]
        results = await self.decomposition_retriever.search(
            query="Complex query",
            top_k=5,
        )
        self.assertEqual(
            [result.chunk.id for result in results],
            ["A", "B", "C"],
        )
    async def test_simple_query(self):
        query = "Annual leave policy"
        self.decomposer.decompose.return_value = [
            query
        ]
        self.retriever.search.return_value = [
            MockResult("A", "Document A")
        ]
        results = await self.decomposition_retriever.search(
            query=query,
            top_k=3,
        )
        self.assertEqual(len(results), 1)
        self.retriever.search.assert_awaited_once_with(
            query=query,
            top_k=3,
            source=None,
            file_id=None,
            page_number=None,
            threshold=-1.0,
        )
    async def test_metadata_filters(self):
        self.decomposer.decompose.return_value = [
            "Q1",
            "Q2",
        ]
        self.retriever.search.return_value = [
            make_result("A")
        ]
        await self.decomposition_retriever.search(
            query="Complex query",
            top_k=3,
            source="employee_policy.txt",
            file_id="file-123",
            page_number=2,
            threshold=0.5,
        )
        self.assertEqual(
            self.retriever.search.await_count,
            2,
        )
        for call in self.retriever.search.await_args_list:
            self.assertEqual(
                call.kwargs["source"],
                "employee_policy.txt",
            )
            self.assertEqual(
                call.kwargs["file_id"],
                "file-123",
            )
            self.assertEqual(
                call.kwargs["page_number"],
                2,
            )
            self.assertEqual(
                call.kwargs["threshold"],
                0.5,
            )
    async def test_empty_query(self):
        results = await self.decomposition_retriever.search(
            query=""
        )
        self.assertEqual(results, [])
        self.decomposer.decompose.assert_not_called()
    async def test_empty_result_lists(self):
        self.decomposer.decompose.return_value = [
            "Q1",
            "Q2",
        ]
        self.retriever.search.return_value = []
        results = await self.decomposition_retriever.search(
            query="Complex query"
        )
        self.assertEqual(results, [])
if __name__ == "__main__":
    unittest.main()
