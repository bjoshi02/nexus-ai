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
