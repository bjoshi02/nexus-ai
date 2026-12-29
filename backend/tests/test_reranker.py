import unittest
from unittest.mock import patch

from backend.app.models.document import DocumentChunk

from backend.app.rag.hybrid_retriever import (
    HybridResult,
)

from backend.app.rag.reranker import (
    CrossEncoderReranker,
    PassthroughReranker,
)


class TestCrossEncoderReranker(unittest.TestCase):

    def setUp(self):

        patcher = patch(
            "backend.app.rag.reranker.CrossEncoder"
        )

        self.mock_encoder = patcher.start()

        self.addCleanup(patcher.stop)

        self.reranker = CrossEncoderReranker()

        self.candidates = [

            HybridResult(
                chunk=DocumentChunk(
                    id="chunk-1",
                    document_id="doc-1",
                    file_id="file-1",
                    content="Employees receive sick leaves.",
                    source="policy.txt",
                    chunk_index=0,
                ),
                score=0.032,
                ranks={
                    "dense": 1,
                    "lexical": 2,
                },
                retrieval_scores={
                    "dense": 0.8,
                    "lexical": 0.5,
                },
            ),

            HybridResult(
                chunk=DocumentChunk(
                    id="chunk-2",
                    document_id="doc-1",
                    file_id="file-1",
                    content="Employees receive 24 annual leaves.",
                    source="policy.txt",
                    chunk_index=1,
                ),
                score=0.031,
                ranks={
                    "dense": 2,
                    "lexical": 1,
                },
                retrieval_scores={
                    "dense": 0.7,
                    "lexical": 0.6,
                },
            ),
        ]

    def test_reranking_order(self):

        self.mock_encoder.return_value.predict.return_value = [
            -2.0,
            8.0,
        ]

        results = self.reranker.rerank(
            query="How many annual leaves?",
            candidates=self.candidates,
            top_k=2,
        )

        self.assertEqual(
            results[0].chunk_id,
            "chunk-2",
        )

        self.assertEqual(
            results[0].rerank_score,
            8.0,
        )

        self.assertEqual(
            results[1].chunk_id,
            "chunk-1",
        )

    def test_top_k(self):

        self.mock_encoder.return_value.predict.return_value = [
            -2.0,
            8.0,
        ]

        results = self.reranker.rerank(
            query="Annual leaves",
            candidates=self.candidates,
            top_k=1,
        )

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0].chunk_id,
            "chunk-2",
        )

    def test_metadata_preservation(self):

        self.mock_encoder.return_value.predict.return_value = [
            -2.0,
            8.0,
        ]

        result = self.reranker.rerank(
            query="Annual leaves",
            candidates=self.candidates,
            top_k=1,
        )[0]

        self.assertEqual(
            result.chunk.file_id,
            "file-1",
        )

        self.assertEqual(
            result.chunk.source,
            "policy.txt",
        )

        self.assertEqual(
            result.score,
            0.031,
        )

        self.assertEqual(
            result.retrieval_scores["dense"],
            0.7,
        )

        self.assertEqual(
            result.ranks["lexical"],
            1,
        )

    def test_empty_candidates(self):

        results = self.reranker.rerank(
            query="Annual leaves",
            candidates=[],
        )

        self.assertEqual(results, [])

        self.mock_encoder.return_value.predict.assert_not_called()

    def test_empty_query(self):

        results = self.reranker.rerank(
            query="   ",
            candidates=self.candidates,
        )

        self.assertEqual(results, [])

        self.mock_encoder.return_value.predict.assert_not_called()

    def test_invalid_top_k(self):

        with self.assertRaises(ValueError):

            self.reranker.rerank(
                query="Annual leaves",
                candidates=self.candidates,
                top_k=0,
            )

    def test_passthrough_preserves_hybrid_order_and_metadata(self):
        reranker = PassthroughReranker()

        results = reranker.rerank(
            query="Annual leaves",
            candidates=self.candidates,
            top_k=2,
        )

        self.assertEqual(
            [result.chunk_id for result in results],
            ["chunk-1", "chunk-2"],
        )
        self.assertEqual(results[0].rerank_score, 0.032)
        self.assertEqual(results[1].rerank_score, 0.031)
        self.assertEqual(results[0].ranks["dense"], 1)
        self.assertEqual(results[1].retrieval_scores["lexical"], 0.6)

    def test_passthrough_respects_top_k(self):
        results = PassthroughReranker().rerank(
            query="Annual leaves",
            candidates=self.candidates,
            top_k=1,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk_id, "chunk-1")

    def test_passthrough_empty_input(self):
        reranker = PassthroughReranker()

        self.assertEqual(
            reranker.rerank("Annual leaves", []),
            [],
        )
        self.assertEqual(
            reranker.rerank("   ", self.candidates),
            [],
        )

    def test_passthrough_rejects_invalid_top_k(self):
        with self.assertRaises(ValueError):
            PassthroughReranker().rerank(
                "Annual leaves",
                self.candidates,
                top_k=0,
            )


if __name__ == "__main__":
    unittest.main()