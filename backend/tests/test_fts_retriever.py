import unittest
from unittest.mock import MagicMock, AsyncMock

from backend.app.rag.fts_retriever import (
    FTSRetriever,
)


class TestFTSRetriever(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.pool = MagicMock()
        self.conn = MagicMock()
        self.cursor = MagicMock()

        self.pool.connection.return_value.__aenter__.return_value = (
            self.conn
        )

        self.conn.cursor.return_value.__aenter__.return_value = (
            self.cursor
        )

        self.cursor.execute = AsyncMock()
        self.cursor.fetchall = AsyncMock(return_value=[])

        self.retriever = FTSRetriever(self.pool)

    async def test_search(self):
        self.cursor.fetchall.return_value = [
            {
                "id": "chunk-1",
                "chunk_id": "chunk-1",
                "document_id": "doc-1",
                "content": "PostgreSQL supports FTS",
                "score": 0.42,
                "source": "test.txt",
                "file_id": None,
                "chunk_index": 0,
                "page_number": None,
                "metadata": {},
            }
        ]

        results = await self.retriever.search(
            "PostgreSQL",
            top_k=3,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk_id, "chunk-1")
        self.assertEqual(results[0].content, "PostgreSQL supports FTS")
        self.assertAlmostEqual(results[0].score, 0.42)

    async def test_parameterized_query(self):
        self.cursor.fetchall.return_value = []

        await self.retriever.search(
            "database connection",
            top_k=3,
        )

        for call in self.cursor.execute.await_args_list:
            print(call.args)

        args = self.cursor.execute.call_args.args

        self.assertEqual(
            args[1],
            ("database connection", "nomic-embed-text", 3),
        )

    async def test_empty_query(self):
        results = await self.retriever.search("   ")

        self.assertEqual(results, [])

    async def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            await self.retriever.search(
                "database",
                top_k=0,
            )

    async def test_no_results(self):
        self.cursor.fetchall.return_value = []

        results = await self.retriever.search(
            "unknownkeyword"
        )

        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
