import unittest

from dataclasses import dataclass
from unittest.mock import MagicMock, AsyncMock

from backend.app.models.document import DocumentChunk
from backend.app.rag.hybrid_retriever import (
    HybridRetriever,
)


@dataclass(frozen=True)
class MockResult:
    chunk: DocumentChunk
    score: float

    @property
    def chunk_id(self) -> str:
        return str(self.chunk.id)

    @property
    def content(self) -> str:
        return self.chunk.content


class TestHybridRetriever(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.dense = MagicMock()
        self.lexical = MagicMock()

        self.dense.search = AsyncMock()
        self.lexical.search = AsyncMock()

        self.chunk1 = DocumentChunk(
            id="D1",
            document_id="DOC1",
            file_id="FILE1",
            content="Document 1",
            source="test1.txt",
            chunk_index=0,
        )

        self.chunk2 = DocumentChunk(
            id="D2",
            document_id="DOC2",
            file_id="FILE2",
            content="Document 2",
            source="test2.txt",
            chunk_index=0,
        )

        self.chunk3 = DocumentChunk(
            id="D3",
            document_id="DOC3",
            file_id="FILE3",
            content="Document 3",
            source="test3.txt",
            chunk_index=0,
        )

        self.dense.search.return_value = [
            MockResult(self.chunk1, 0.1),
            MockResult(self.chunk2, 0.2),
        ]

        self.lexical.search.return_value = [
            MockResult(self.chunk2, 0.8),
            MockResult(self.chunk3, 0.5),
        ]

        self.retriever = HybridRetriever(
            dense_retriever=self.dense,
            lexical_retriever=self.lexical,
            candidate_k=20,
        )

    async def test_hybrid_ranking(self):
        results = await self.retriever.search("query")

        self.assertEqual(
            [r.chunk_id for r in results],
            ["D2", "D1", "D3"],
        )

    async def test_deduplication(self):
        results = await self.retriever.search("query")

        ids = [r.chunk_id for r in results]

        self.assertEqual(
            len(ids),
            len(set(ids)),
        )

        self.assertEqual(len(ids), 3)

    async def test_retrieval_provenance(self):
        results = await self.retriever.search("query")

        self.assertEqual(
            results[0].ranks,
            {
                "dense": 2,
                "lexical": 1,
            },
        )

        self.assertEqual(
            results[0].retrieval_scores,
            {
                "dense": 0.2,
                "lexical": 0.8,
            },
        )

    async def test_candidate_k(self):
        await self.retriever.search(
            "query",
            top_k=3,
        )

        self.dense.search.assert_awaited_once_with(
            query="query",
            top_k=20,
            source=None,
            file_id=None,
            page_number=None,
            threshold=-1.0,
        )

        self.lexical.search.assert_awaited_once_with(
            query="query",
            top_k=20,
            source=None,
            file_id=None,
            page_number=None,
        )

    async def test_empty_lexical_results(self):
        self.lexical.search.return_value = []

        results = await self.retriever.search("query")

        self.assertEqual(
            [r.chunk_id for r in results],
            ["D1", "D2"],
        )

    async def test_empty_query(self):
        results = await self.retriever.search(" ")

        self.assertEqual(results, [])

        self.dense.search.assert_not_called()
        self.lexical.search.assert_not_called()

    async def test_top_k(self):
        results = await self.retriever.search(
            "query",
            top_k=1,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk_id, "D2")


if __name__ == "__main__":
    unittest.main()