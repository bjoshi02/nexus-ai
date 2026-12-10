import unittest
from dataclasses import dataclass
from unittest.mock import MagicMock

from backend.app.rag.hybrid_retriever import (
    HybridRetriever,
)


@dataclass
class MockResult:
    chunk_id: str
    content: str
    score: float


class TestHybridRetriever(unittest.TestCase):

    def setUp(self):
        self.dense = MagicMock()
        self.lexical = MagicMock()

        self.dense.search.return_value = [
            MockResult("D1", "Document 1", 0.1),
            MockResult("D2", "Document 2", 0.2),
        ]

        self.lexical.search.return_value = [
            MockResult("D2", "Document 2", 0.8),
            MockResult("D3", "Document 3", 0.5),
        ]

        self.retriever = HybridRetriever(
            dense_retriever=self.dense,
            lexical_retriever=self.lexical,
            candidate_k=20,
        )

    def test_hybrid_ranking(self):
        results = self.retriever.search("query")

        self.assertEqual(
            [r.chunk_id for r in results],
            ["D2", "D1", "D3"],
        )

    def test_deduplication(self):
        results = self.retriever.search("query")

        ids = [r.chunk_id for r in results]

        self.assertEqual(
            len(ids),
            len(set(ids)),
        )

    def test_retrieval_provenance(self):
        results = self.retriever.search("query")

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

    def test_candidate_k(self):
        self.retriever.search("query", top_k=3)

        self.dense.search.assert_called_once_with(
            query="query",
            top_k=20,
        )

        self.lexical.search.assert_called_once_with(
            query="query",
            top_k=20,
        )

    def test_empty_lexical_results(self):
        self.lexical.search.return_value = []

        results = self.retriever.search("query")

        self.assertEqual(
            [r.chunk_id for r in results],
            ["D1", "D2"],
        )

    def test_empty_query(self):
        results = self.retriever.search(" ")

        self.assertEqual(results, [])

        self.dense.search.assert_not_called()
        self.lexical.search.assert_not_called()

    def test_top_k(self):
        results = self.retriever.search(
            "query",
            top_k=1,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk_id, "D2")


if __name__ == "__main__":
    unittest.main()
