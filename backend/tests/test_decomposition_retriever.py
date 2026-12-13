import unittest

from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock

from backend.app.rag.decomposition_retriever import (
    DecompositionRetriever,
)


@dataclass
class MockResult:

    chunk_id: str
    content: str
    score: float = 0.0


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
            [result.chunk_id for result in results],
            ["A", "C", "B"],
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

        self.retriever.search.return_value = []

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