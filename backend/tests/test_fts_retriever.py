import unittest
from unittest.mock import MagicMock

from backend.app.rag.fts_retriever import (
    FTSRetriever,
)


class TestFTSRetriever(unittest.TestCase):

    def setUp(self):
        self.pool = MagicMock()

        self.conn = (
            self.pool.connection
            .return_value
            .__enter__
            .return_value
        )

        self.cursor = (
            self.conn.cursor
            .return_value
            .__enter__
            .return_value
        )

        self.retriever = FTSRetriever(self.pool)

    def test_search(self):
        self.cursor.fetchall.return_value = [
            {
                "chunk_id": "chunk-1",
                "content": "PostgreSQL supports FTS",
                "score": 0.42,
            }
        ]

        results = self.retriever.search(
            "PostgreSQL",
            top_k=3,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0].chunk_id,
            "chunk-1",
        )
        self.assertEqual(
            results[0].score,
            0.42,
        )

    def test_parameterized_query(self):
        self.cursor.fetchall.return_value = []

        self.retriever.search(
            "database connection",
            top_k=3,
        )

        args = self.cursor.execute.call_args.args

        self.assertEqual(
            args[1],
            ("database connection", 3),
        )

    def test_empty_query(self):
        results = self.retriever.search("   ")

        self.assertEqual(results, [])
        self.pool.connection.assert_not_called()

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            self.retriever.search(
                "database",
                top_k=0,
            )

    def test_no_results(self):
        self.cursor.fetchall.return_value = []

        results = self.retriever.search(
            "unknownkeyword"
        )

        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
