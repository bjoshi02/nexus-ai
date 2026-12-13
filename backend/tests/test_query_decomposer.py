import unittest

from unittest.mock import AsyncMock, MagicMock

from backend.app.rag.query_decomposer import (
    QueryDecomposer,
)


class TestQueryDecomposer(
    unittest.IsolatedAsyncioTestCase
):

    def setUp(self):

        self.llm_service = MagicMock()

        self.llm_service.generate_response = (
            AsyncMock()
        )

        self.decomposer = QueryDecomposer(
            llm_service=self.llm_service
        )

    async def test_complex_query(self):

        self.llm_service.generate_response.return_value = """
        {
            "subqueries": [
                "What is the annual leave policy?",
                "What is the sick leave policy?"
            ]
        }
        """

        result = await self.decomposer.decompose(
            "Explain annual and sick leave policies."
        )

        self.assertEqual(
            result,
            [
                "What is the annual leave policy?",
                "What is the sick leave policy?",
            ],
        )

    async def test_simple_query(self):

        query = "What is the annual leave policy?"

        self.llm_service.generate_response.return_value = """
        {
            "subqueries": [
                "What is the annual leave policy?"
            ]
        }
        """

        result = await self.decomposer.decompose(query)

        self.assertEqual(result, [query])

    async def test_invalid_json(self):

        query = "Explain employee benefits."

        self.llm_service.generate_response.return_value = (
            "Invalid JSON"
        )

        result = await self.decomposer.decompose(query)

        self.assertEqual(result, [query])

    async def test_duplicate_subqueries(self):

        self.llm_service.generate_response.return_value = """
        {
            "subqueries": [
                "Annual leave policy",
                "annual leave policy",
                "Sick leave policy"
            ]
        }
        """

        result = await self.decomposer.decompose(
            "Explain leave policies."
        )

        self.assertEqual(
            result,
            [
                "Annual leave policy",
                "Sick leave policy",
            ],
        )

    async def test_empty_query(self):

        result = await self.decomposer.decompose(" ")

        self.assertEqual(result, [])

        self.llm_service.generate_response.assert_not_called()

    async def test_llm_failure(self):

        query = "Compare employee leave policies."

        self.llm_service.generate_response.side_effect = (
            RuntimeError("LLM unavailable")
        )

        result = await self.decomposer.decompose(query)

        self.assertEqual(result, [query])

    async def test_max_subqueries(self):

        self.llm_service.generate_response.return_value = """
        {
            "subqueries": ["Q1", "Q2", "Q3", "Q4", "Q5"]
        }
        """

        result = await self.decomposer.decompose(
            "Complex question"
        )

        self.assertEqual(
            result,
            ["Complex question"],
        )


if __name__ == "__main__":
    unittest.main()