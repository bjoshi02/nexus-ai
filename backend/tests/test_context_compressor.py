import unittest

from backend.app.rag.context_compressor import (
    ContextCompressor,
)


class TestContextCompressor(unittest.TestCase):

    def setUp(self):

        self.compressor = ContextCompressor(
            max_sentences=1,
            neighbor_window=0,
        )

        self.content = (
            "Employees must follow attendance rules. "
            "Annual leave entitlement is 30 days in 2027. "
            "This benefit applies to permanent employees. "
            "Office access cards must be renewed. "
            "Emergency contacts must be updated."
        )

    def test_relevant_sentence_extraction(self):

        result = self.compressor.compress(
            query="Annual leave entitlement in 2027",
            content=self.content,
        )

        self.assertEqual(
            result,
            "Annual leave entitlement is 30 days in 2027.",
        )

    def test_irrelevant_content_removed(self):

        result = self.compressor.compress(
            query="Annual leave entitlement",
            content=self.content,
        )

        self.assertNotIn(
            "Office access cards",
            result,
        )

    def test_neighbor_preservation(self):

        compressor = ContextCompressor(
            max_sentences=1,
            neighbor_window=1,
        )

        result = compressor.compress(
            query="Annual leave entitlement",
            content=self.content,
        )

        self.assertIn(
            "This benefit applies to permanent employees.",
            result,
        )

    def test_no_matching_terms(self):

        result = self.compressor.compress(
            query="Mortgage interest rate",
            content=self.content,
        )

        self.assertEqual(result, self.content)

    def test_short_content_preserved(self):

        content = "Employees receive 30 annual leaves."

        result = self.compressor.compress(
            query="Annual leave",
            content=content,
        )

        self.assertEqual(result, content)

    def test_empty_query(self):

        result = self.compressor.compress(
            query="",
            content=self.content,
        )

        self.assertEqual(result, self.content)

    def test_empty_content(self):

        result = self.compressor.compress(
            query="Annual leave",
            content="",
        )

        self.assertEqual(result, "")

    def test_original_order_preserved(self):

        compressor = ContextCompressor(
            max_sentences=2,
            neighbor_window=0,
        )

        content = (
            "Annual leave is available. "
            "Office access is restricted. "
            "Annual leave entitlement is 30 days. "
            "Employees must update contact details."
        )

        result = compressor.compress(
            query="Annual leave entitlement",
            content=content,
        )

        self.assertEqual(
            result,
            "Annual leave is available.\n"
            "Annual leave entitlement is 30 days.",
        )

    def test_numeric_information_preserved(self):

        result = self.compressor.compress(
            query="Annual leave entitlement in 2027",
            content=self.content,
        )

        self.assertIn("30", result)
        self.assertIn("2027", result)

    def test_invalid_max_sentences(self):

        with self.assertRaises(ValueError):

            ContextCompressor(max_sentences=0)

    def test_invalid_neighbor_window(self):

        with self.assertRaises(ValueError):

            ContextCompressor(neighbor_window=-1)


if __name__ == "__main__":
    unittest.main()