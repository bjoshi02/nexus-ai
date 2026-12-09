import unittest

from backend.app.rag.bm25_retriever import BM25Retriever


DOCUMENTS = [
    "PostgreSQL supports persistent vector storage.",
    "Error WF-4021 occurs when loan validation fails.",
    "Loan validation errors can occur due to incorrect details.",
    "HNSW improves approximate nearest neighbor search.",
    "Python is widely used for machine learning.",
    "Spring Boot simplifies REST API development.",
    "Nomic generates embeddings for text retrieval.",
    "Document hashing prevents duplicate ingestion.",
]


class TestBM25Retriever(unittest.TestCase):

    def setUp(self):
        self.retriever = BM25Retriever(DOCUMENTS)

    def test_exact_identifier(self):
        results = self.retriever.search("WF-4021")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].index, 1)

    def test_technical_keyword(self):
        results = self.retriever.search("HNSW")

        self.assertEqual(results[0].index, 3)

    def test_case_insensitive_search(self):
        results = self.retriever.search("POSTGRESQL")

        self.assertEqual(results[0].index, 0)

    def test_top_k(self):
        results = self.retriever.search(
            "loan validation",
            top_k=1,
        )

        self.assertEqual(len(results), 1)

    def test_unknown_term(self):
        results = self.retriever.search("xyzunknown")

        self.assertEqual(results, [])

    def test_empty_query(self):
        results = self.retriever.search("")

        self.assertEqual(results, [])

    def test_empty_corpus(self):
        with self.assertRaises(ValueError):
            BM25Retriever([])

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            self.retriever.search("Java", top_k=0)

    def test_tokenization(self):
        tokens = BM25Retriever.tokenize(
            "WF-4021 Spring Boot 3.2"
        )

        self.assertEqual(
            tokens,
            ["wf-4021", "spring", "boot", "3.2"],
        )


if __name__ == "__main__":
    unittest.main()
