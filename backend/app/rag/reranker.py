from dataclasses import dataclass

from sentence_transformers import CrossEncoder
from torch.nn import Identity

from backend.app.models.document import DocumentChunk
from backend.app.rag.hybrid_retriever import HybridResult

from typing import Sequence

from backend.app.rag.multi_query_retriever import (
    MultiQueryResult,
)


@dataclass(frozen=True)
class RerankedResult:

    chunk: DocumentChunk
    score: float
    ranks: dict[str, int]
    retrieval_scores: dict[str, float]
    rerank_score: float

    @property
    def chunk_id(self) -> str:
        return str(self.chunk.id)

    @property
    def content(self) -> str:
        return self.chunk.content


class CrossEncoderReranker:

    def __init__(
        self,
        model_name: str = (
            "cross-encoder/ms-marco-MiniLM-L6-v2"
        ),
        batch_size: int = 16,
        device: str = "cpu",
    ):

        if batch_size <= 0:
            raise ValueError(
                "batch_size must be positive"
            )

        self.batch_size = batch_size

        self.model = CrossEncoder(
            model_name,
            max_length=512,
            device=device,
            local_files_only=True
        )

    def rerank(
        self,
        query: str,
        candidates: Sequence[
            HybridResult | MultiQueryResult
        ],
        top_k: int = 5,
    ) -> list[RerankedResult]:

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive"
            )

        if not query.strip() or not candidates:
            return []

        pairs = [
            (query, candidate.content)
            for candidate in candidates
        ]

        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            activation_fn=Identity(),
        )

        results = [
            RerankedResult(
                chunk=candidate.chunk,
                score=candidate.score,
                ranks=candidate.ranks.copy(),
                retrieval_scores=(
                    candidate.retrieval_scores.copy()
                ),
                rerank_score=float(score),
            )
            for candidate, score in zip(
                candidates,
                scores,
                strict=True,
            )
        ]

        results.sort(
            key=lambda result: (
                -result.rerank_score,
                -result.score,
                result.chunk_id,
            )
        )

        return results[:top_k]