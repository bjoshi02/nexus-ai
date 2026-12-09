import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi


@dataclass(frozen=True)
class BM25Result:
    document: str
    score: float
    index: int


class BM25Retriever:

    def __init__(
        self,
        documents: list[str],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        if not documents:
            raise ValueError("Document corpus cannot be empty")

        self.documents = list(documents)

        self.tokenized_corpus = [
            self.tokenize(document)
            for document in self.documents
        ]

        if not any(self.tokenized_corpus):
            raise ValueError("Corpus must contain searchable terms")

        self.bm25 = BM25Okapi(
            self.tokenized_corpus,
            k1=k1,
            b=b,
        )

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return re.findall(
            r"\b\w+(?:[-.]\w+)*\b",
            text.lower(),
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[BM25Result]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        tokenized_query = self.tokenize(query)

        if not tokenized_query:
            return []

        scores = self.bm25.get_scores(tokenized_query)

        query_terms = set(tokenized_query)

        matching_indices = [
            index
            for index, tokens in enumerate(
                self.tokenized_corpus
            )
            if query_terms.intersection(tokens)
        ]

        ranked_indices = sorted(
            matching_indices,
            key=lambda index: scores[index],
            reverse=True,
        )[:top_k]

        return [
            BM25Result(
                document=self.documents[index],
                score=float(scores[index]),
                index=index,
            )
            for index in ranked_indices
        ]
