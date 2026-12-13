import unittest

from backend.app.models.document import (
    DocumentChunk,
)

from backend.app.rag.reranker import (
    RerankedResult,
)

from backend.app.rag.context_optimizer import (
    ContextOptimizer,
)

from backend.app.rag.token_counter import (
    token_counter,
)

from backend.app.rag.context_compressor import (
    ContextCompressor,
)


class TestContextOptimizer(unittest.TestCase):

    def setUp(self):

        self.optimizer = ContextOptimizer(
            token_counter=token_counter,
            max_context_tokens=2048,
        )

    def make_result(
        self,
        chunk_id,
        content,
        source="policy.txt",
        file_id="file-1",
        page_number=1,
    ):

        return RerankedResult(
            chunk=DocumentChunk(
                id=chunk_id,
                document_id="doc-1",
                file_id=file_id,
                content=content,
                source=source,
                page_number=page_number,
                chunk_index=0,
            ),
            score=0.5,
            ranks={"dense": 1},
            retrieval_scores={"dense": 0.9},
            rerank_score=2.0,
        )

    def test_duplicate_chunk_id(self):

        result = self.make_result(
            "A",
            "Annual leave policy",
        )

        optimized = self.optimizer.optimize(
            [result, result]
        )

        self.assertEqual(len(optimized), 1)

    def test_duplicate_content(self):

        results = [
            self.make_result(
                "A",
                "Annual leave policy",
            ),
            self.make_result(
                "B",
                "Annual leave policy",
            ),
        ]

        optimized = self.optimizer.optimize(
            results
        )

        self.assertEqual(len(optimized), 1)
        self.assertEqual(optimized[0].chunk_id, "A")

    def test_whitespace_normalization(self):

        results = [
            self.make_result(
                "A",
                "Annual leave policy",
            ),
            self.make_result(
                "B",
                "Annual   leave policy\n",
            ),
        ]

        optimized = self.optimizer.optimize(
            results
        )

        self.assertEqual(len(optimized), 1)

    def test_preserve_different_sources(self):

        results = [
            self.make_result(
                "A",
                "24 annual leaves",
                source="policy_2026.txt",
                file_id="file-1",
            ),
            self.make_result(
                "B",
                "24 annual leaves",
                source="policy_2027.txt",
                file_id="file-2",
            ),
        ]

        optimized = self.optimizer.optimize(
            results
        )

        self.assertEqual(len(optimized), 2)

    def test_preserve_different_content(self):

        results = [
            self.make_result(
                "A",
                "24 annual leaves",
            ),
            self.make_result(
                "B",
                "30 annual leaves",
            ),
        ]

        optimized = self.optimizer.optimize(
            results
        )

        self.assertEqual(len(optimized), 2)

    def test_preserve_retrieval_order(self):

        results = [
            self.make_result("C", "Content C"),
            self.make_result("A", "Content A"),
            self.make_result("B", "Content B"),
        ]

        optimized = self.optimizer.optimize(
            results
        )

        self.assertEqual(
            [r.chunk_id for r in optimized],
            ["C", "A", "B"],
        )

    def test_token_budget(self):

        optimizer = ContextOptimizer(
            token_counter=token_counter,
            max_context_tokens=100,
        )

        results = [
            self.make_result(
                str(i),
                f"Policy {i}: " + " employee" * 20,
            )
            for i in range(10)
        ]

        optimized = optimizer.optimize(results)

        context = "\n\n".join(
            optimizer._format_context_block(
                result,
                index,
            )
            for index, result in enumerate(
                optimized,
                start=1,
            )
        )

        self.assertLessEqual(
            token_counter.count(context),
            100,
        )

        self.assertGreater(len(optimized), 0)
        self.assertLess(len(optimized), 10)

    def test_skip_oversized_chunk(self):

        optimizer = ContextOptimizer(
            token_counter=token_counter,
            max_context_tokens=100,
        )

        results = [
            self.make_result(
                "A",
                " employee" * 1000,
            ),
            self.make_result(
                "B",
                "Short relevant policy",
            ),
        ]

        optimized = optimizer.optimize(results)

        self.assertEqual(
            [r.chunk_id for r in optimized],
            ["B"],
        )

    def test_dedup_disabled(self):

        optimizer = ContextOptimizer(
            token_counter=token_counter,
            dedup_enabled=False,
        )

        results = [
            self.make_result("A", "Same content"),
            self.make_result("B", "Same content"),
        ]

        self.assertEqual(
            len(optimizer.optimize(results)),
            2,
        )

    def test_empty_results(self):

        self.assertEqual(
            self.optimizer.optimize([]),
            [],
        )

    def test_invalid_budget(self):

        with self.assertRaises(ValueError):

            ContextOptimizer(
                token_counter=token_counter,
                max_context_tokens=0,
            )

    def test_compression_preserves_metadata(self):

        optimizer = ContextOptimizer(
            token_counter=token_counter,
            compressor=ContextCompressor(
                max_sentences=1,
                neighbor_window=0,
            ),
            compression_enabled=True,
        )

        original = self.make_result(
            "A",
            (
                "Annual leave entitlement is 30 days. "
                "Office access cards require renewal. "
                "Emergency contacts must be updated. "
                "Parking permits are mandatory."
            ),
        )

        optimized = optimizer.optimize(
            results=[original],
            query="Annual leave entitlement",
        )[0]

        self.assertEqual(
            optimized.chunk_id,
            original.chunk_id,
        )

        self.assertEqual(
            optimized.chunk.source,
            original.chunk.source,
        )

        self.assertEqual(
            optimized.rerank_score,
            original.rerank_score,
        )

        self.assertLess(
            token_counter.count(optimized.content),
            token_counter.count(original.content),
        )

        self.assertIn(
            "Parking permits",
            original.content,
        )


    def test_compression_disabled(self):

        original = self.make_result(
            "A",
            (
                "Annual leave entitlement is 30 days. "
                "Office access cards require renewal. "
                "Emergency contacts must be updated. "
                "Parking permits are mandatory."
            ),
        )

        optimized = self.optimizer.optimize(
            results=[original],
            query="Annual leave entitlement",
        )

        self.assertEqual(
            optimized[0].content,
            original.content,
        )


if __name__ == "__main__":
    unittest.main()