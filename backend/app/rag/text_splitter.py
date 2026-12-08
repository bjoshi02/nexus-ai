from backend.app.rag.token_counter import (
    token_counter
)

from backend.app.models.document import (
    Document,
    DocumentChunk
)

from backend.app.core.config import settings


class TextSplitter:

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):

        if chunk_size <= 0:
            raise ValueError(
                "Chunk size must be positive"
            )

        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError(
                "Overlap must be between 0 and chunk size"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(
        self,
        document: Document
    ) -> list[DocumentChunk]:

        text = document.content
        chunks = []

        start = 0
        chunk_index = 0

        while start < len(text):

            end = min(
                start + self.chunk_size,
                len(text)
            )

            content = text[start:end].strip()

            if content:

                chunks.append(
                    DocumentChunk(
                        document_id=document.id,
                        content=content,
                        source=document.source,
                        page_number=document.page_number,
                        chunk_index=chunk_index
                    )
                )

                chunk_index += 1

            if end == len(text):
                break

            start = end - self.chunk_overlap

        return chunks

    def split_documents(
        self,
        documents: list[Document]
    ) -> list[DocumentChunk]:

        chunks = []

        for document in documents:
            chunks.extend(self.split(document))

        return chunks


class RecursiveTokenTextSplitter:

    DEFAULT_SEPARATORS = [
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ]

    def __init__(
        self,
        chunk_size: int = 400,
        chunk_overlap: int = 60
    ):

        if chunk_size <= 0:
            raise ValueError(
                "Chunk size must be positive"
            )

        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError(
                "Invalid chunk overlap"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _count(self, text: str) -> int:

        return token_counter.count(text)

    def _split_recursive(
        self,
        text: str,
        separators: list[str]
    ) -> list[str]:

        if self._count(text) <= self.chunk_size:
            return [text] if text else []

        separator = separators[0]

        remaining_separators = separators[1:]

        if separator == "":
            return self._hard_split(text)

        if separator not in text:
            return self._split_recursive(
                text,
                remaining_separators
            )

        parts = text.split(separator)

        segments = []

        for index, part in enumerate(parts):

            # Preserve the original separators.
            if index < len(parts) - 1:
                part += separator

            if not part:
                continue

            if self._count(part) > self.chunk_size:

                segments.extend(
                    self._split_recursive(
                        part,
                        remaining_separators
                    )
                )

            else:
                segments.append(part)

        return segments

    def _hard_split(
        self,
        text: str
    ) -> list[str]:

        segments = []
        current = ""

        # Character fallback preserves Unicode text.
        for character in text:

            candidate = current + character

            if self._count(candidate) > self.chunk_size:

                if not current:
                    raise ValueError(
                        "Chunk size too small"
                    )

                segments.append(current)
                current = character

                if self._count(current) > self.chunk_size:
                    raise ValueError(
                        "Chunk size too small"
                    )

            else:
                current = candidate

        if current:
            segments.append(current)

        return segments

    def _get_overlap(
        self,
        text: str
    ) -> str:

        if self.chunk_overlap == 0:
            return ""

        # Prefer retaining complete trailing words.
        words = text.split()

        overlap = ""

        for word in reversed(words):

            candidate = (
                word + " " + overlap
            ).strip()

            if self._count(candidate) > self.chunk_overlap:
                break

            overlap = candidate

        return overlap

    def _merge_segments(
        self,
        segments: list[str]
    ) -> list[str]:

        chunks = []
        current = ""

        for segment in segments:

            candidate = current + segment

            if self._count(candidate) <= self.chunk_size:

                current = candidate
                continue

            if current.strip():
                chunks.append(current.strip())

            overlap = self._get_overlap(current)

            candidate = (
                overlap + " " + segment
                if overlap else segment
            )

            # Drop overlap when it would exceed the budget.
            if self._count(candidate) > self.chunk_size:
                candidate = segment

            current = candidate

        if current.strip():
            chunks.append(current.strip())

        return chunks

    def split(
        self,
        document: Document
    ) -> list[DocumentChunk]:

        if not document.content.strip():
            return []

        segments = self._split_recursive(
            document.content,
            self.DEFAULT_SEPARATORS
        )

        texts = self._merge_segments(segments)

        return [
            DocumentChunk(
                document_id=document.id,
                content=text,
                source=document.source,
                page_number=document.page_number,
                chunk_index=index
            )
            for index, text in enumerate(texts)
        ]

    def split_documents(
        self,
        documents: list[Document]
    ) -> list[DocumentChunk]:

        chunks = []

        for document in documents:

            chunks.extend(
                self.split(document)
            )

        return chunks


text_splitter = RecursiveTokenTextSplitter(
    chunk_size=settings.RAG_CHUNK_SIZE_TOKENS,
    chunk_overlap=settings.RAG_CHUNK_OVERLAP_TOKENS
)
