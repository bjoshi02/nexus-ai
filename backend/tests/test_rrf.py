import unittest

from backend.app.rag.rrf import (
    reciprocal_rank_fusion,
)


class TestRRF(unittest.TestCase):

    def test_fused_ranking(self):
        results = reciprocal_rank_fusion(
            {
                "dense": ["D3", "D2", "D4", "D1"],
                "lexical": ["D2", "D4", "D5", "D1"],
            }
        )

        self.assertEqual(
            [r.chunk_id for r in results],
            ["D2", "D4", "D1", "D3", "D5"],
        )

    def test_score_calculation(self):
        results = reciprocal_rank_fusion(
            {
                "dense": ["D1"],
                "lexical": ["D1"],
            },
            k=60,
        )

        self.assertAlmostEqual(
            results[0].score,
            2 / 61,
        )

    def test_single_retriever(self):
        results = reciprocal_rank_fusion(
            {
                "dense": ["D2", "D1"],
                "lexical": [],
            }
        )

        self.assertEqual(
            [r.chunk_id for r in results],
            ["D2", "D1"],
        )

    def test_duplicate_ids(self):
        results = reciprocal_rank_fusion(
            {
                "dense": ["D1", "D1"],
                "lexical": ["D1"],
            }
        )

        self.assertEqual(len(results), 1)

        self.assertAlmostEqual(
            results[0].score,
            2 / 61,
        )

    def test_empty_results(self):
        results = reciprocal_rank_fusion(
            {
                "dense": [],
                "lexical": [],
            }
        )

        self.assertEqual(results, [])

    def test_top_k(self):
        results = reciprocal_rank_fusion(
            {"dense": ["D1", "D2", "D3"]},
            top_k=2,
        )

        self.assertEqual(len(results), 2)

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion({}, k=-1)

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion({}, top_k=0)


if __name__ == "__main__":
    unittest.main()
