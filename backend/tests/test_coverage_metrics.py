import unittest

from backend.evaluation.metrics import (
    subquestion_coverage_at_k,
)


class TestCoverageMetrics(unittest.TestCase):

    def test_full_coverage(self):

        result = subquestion_coverage_at_k(
            retrieved_ids=["A", "C", "E"],
            relevant_groups=[
                ["A", "B"],
                ["C", "D"],
                ["E", "F"],
            ],
            k=5,
        )

        self.assertEqual(result, 1.0)

    def test_partial_coverage(self):

        result = subquestion_coverage_at_k(
            retrieved_ids=["A", "B", "C"],
            relevant_groups=[
                ["A", "B"],
                ["C", "D"],
                ["E", "F"],
            ],
            k=5,
        )

        self.assertAlmostEqual(result, 2 / 3)

    def test_no_coverage(self):

        result = subquestion_coverage_at_k(
            retrieved_ids=["X", "Y"],
            relevant_groups=[
                ["A"],
                ["B"],
            ],
        )

        self.assertEqual(result, 0.0)

    def test_top_k_limit(self):

        result = subquestion_coverage_at_k(
            retrieved_ids=["A", "B", "C"],
            relevant_groups=[
                ["A"],
                ["B"],
                ["C"],
            ],
            k=2,
        )

        self.assertAlmostEqual(result, 2 / 3)

    def test_duplicate_chunks(self):

        result = subquestion_coverage_at_k(
            retrieved_ids=["A", "A", "A"],
            relevant_groups=[
                ["A"],
                ["B"],
            ],
        )

        self.assertEqual(result, 0.5)

    def test_shared_evidence(self):

        result = subquestion_coverage_at_k(
            retrieved_ids=["A"],
            relevant_groups=[
                ["A", "B"],
                ["A", "C"],
            ],
        )

        self.assertEqual(result, 1.0)

    def test_empty_retrieval(self):

        result = subquestion_coverage_at_k(
            retrieved_ids=[],
            relevant_groups=[["A"]],
        )

        self.assertEqual(result, 0.0)

    def test_empty_ground_truth(self):

        with self.assertRaises(ValueError):

            subquestion_coverage_at_k(
                retrieved_ids=["A"],
                relevant_groups=[],
            )

    def test_empty_relevant_group(self):

        with self.assertRaises(ValueError):

            subquestion_coverage_at_k(
                retrieved_ids=["A"],
                relevant_groups=[[]],
            )

    def test_invalid_k(self):

        with self.assertRaises(ValueError):

            subquestion_coverage_at_k(
                retrieved_ids=["A"],
                relevant_groups=[["A"]],
                k=0,
            )


if __name__ == "__main__":
    unittest.main()