from backend.app.rag.evidence_plan import EvidenceBatch, chunk_key, find_ranked_cover
from backend.app.rag.context_format import format_context_block
import hashlib
from typing import Sequence
from backend.app.rag.reranker import (
    RerankedResult,
)
from backend.app.rag.token_counter import (
    TokenCounter,
    token_counter,
)
from dataclasses import replace
from backend.app.rag.context_compressor import (
    ContextCompressor,
)
class ContextOptimizer:
    def __init__(
        self,
        token_counter: TokenCounter,
        max_context_tokens: int = 2048,
        dedup_enabled: bool = True,
        compressor: ContextCompressor | None = None,
        compression_enabled: bool = False,
    ):
        if max_context_tokens <= 0:
            raise ValueError(
                "max_context_tokens must be positive"
            )
        if compression_enabled and compressor is None:
            raise ValueError(
                "Compressor is required when "
                "compression is enabled"
            )
        self.token_counter = token_counter
        self.max_context_tokens = max_context_tokens
        self.dedup_enabled = dedup_enabled
        self.compressor = compressor
        self.compression_enabled = compression_enabled
    @staticmethod
    def _content_hash(content: str) -> str:
        normalized = " ".join(content.split())
        return hashlib.sha256(
            normalized.encode("utf-8")
        ).hexdigest()
    def deduplicate(
        self,
        results: Sequence[RerankedResult],
    ) -> list[RerankedResult]:
        seen_ids = set()
        seen_content = set()
        unique_results = []
        for result in results:
            chunk_id = result.chunk_id
            content_hash = self._content_hash(
                result.content
            )
            content_key = (
                result.chunk.file_id,
                result.chunk.source,
                result.chunk.page_number,
                content_hash,
            )
            if chunk_id in seen_ids:
                continue
            if content_key in seen_content:
                continue
            seen_ids.add(chunk_id)
            seen_content.add(content_key)
            unique_results.append(result)
        return unique_results
    @staticmethod
    def _format_context_block(
        result: RerankedResult,
        reference_id: int,
    ) -> str:
        return (
            format_context_block(
                reference_id=reference_id,
                source=result.chunk.source,
                page_number=result.chunk.page_number,
                content=result.content,
                document_family=getattr(result.chunk, "document_family", None),
                version=getattr(result.chunk, "version", None),
                effective_from=getattr(result.chunk, "effective_from", None),
                effective_to=getattr(result.chunk, "effective_to", None),
            )
        )
    def apply_token_budget(
        self,
        results: Sequence[RerankedResult],
    ) -> list[RerankedResult]:
        selected = []
        context_blocks = []
        for result in results:
            block = self._format_context_block(
                result=result,
                reference_id=len(selected) + 1,
            )
            candidate_context = "\n\n".join(
                context_blocks + [block]
            )
            token_count = self.token_counter.count(
                candidate_context
            )
            if token_count > self.max_context_tokens:
                continue
            selected.append(result)
            context_blocks.append(block)
        return selected
    def optimize(
        self,
        results: Sequence[RerankedResult],
        query: str = "",
    ) -> list[RerankedResult]:
        if isinstance(results, EvidenceBatch) and results.groups:
            return self._optimize_evidence(results, query)
        optimized = list(results)
        if self.dedup_enabled:
            optimized = self.deduplicate(
                optimized
            )
        if self.compression_enabled and query.strip():
            optimized = self.compress_results(
                query=query,
                results=optimized,
            )
        optimized = self.apply_token_budget(
            optimized
        )
        return optimized
    def context_tokens(self, results: Sequence[RerankedResult]) -> int:
        if not results:
            return 0
        context = "\n\n".join(
            self._format_context_block(result, index)
            for index, result in enumerate(results, start=1)
        )
        return self.token_counter.count(context)

    def _content_key(self, result: RerankedResult) -> tuple:
        return (
            result.chunk.file_id,
            result.chunk.source,
            result.chunk.page_number,
            self._content_hash(result.content),
        )

    def _optimize_evidence(
        self, batch: EvidenceBatch[RerankedResult], query: str,
    ) -> list[RerankedResult]:
        # Choose a full, uncompressed cover using exact formatted context cost.
        # Search the entire retrieved pool, not just the initial top-k.
        anchors = find_ranked_cover(
            batch.candidates,
            batch.groups,
            batch.top_k,
            fits=lambda items: self.context_tokens(items) <= self.max_context_tokens,
        )
        if anchors is None:
            return []

        # Never deduplicate or compress a required anchor. In particular,
        # different chunk IDs with identical text can carry distinct provenance.
        selected = list(anchors)
        selected_ids = {chunk_key(result) for result in anchors}
        seen_content = {self._content_key(result) for result in anchors}

        for original in batch.candidates:
            if len(selected) >= batch.top_k:
                break
            key = chunk_key(original)
            content_key = self._content_key(original)
            if key in selected_ids:
                continue
            if self.dedup_enabled and content_key in seen_content:
                continue
            candidate = original
            if self.compression_enabled and query.strip():
                candidate = self.compress_results(query, [original])[0]
            if self.context_tokens([*selected, candidate]) > self.max_context_tokens:
                continue
            selected.append(candidate)
            selected_ids.add(key)
            seen_content.add(content_key)

        # Defensive invariant check for the actual final context.
        if (
            not batch.has_full_coverage(selected)
            or self.context_tokens(selected) > self.max_context_tokens
        ):
            return []
        return selected

    def compress_results(
        self,
        query: str,
        results: Sequence[RerankedResult],
    ) -> list[RerankedResult]:
        if self.compressor is None:
            return list(results)
        compressed_results = []
        for result in results:
            compressed_content = self.compressor.compress(
                query=query,
                content=result.content,
            )
            if (
                self.token_counter.count(compressed_content)
                >= self.token_counter.count(result.content)
            ):
                compressed_results.append(result)
                continue
            updated_chunk = result.chunk.model_copy(
                update={
                    "content": compressed_content,
                }
            )
            updated_result = replace(
                result,
                chunk=updated_chunk,
            )
            compressed_results.append(
                updated_result
            )
        return compressed_results
