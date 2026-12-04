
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


text_splitter = TextSplitter(
    chunk_size=settings.RAG_CHUNK_SIZE,
    chunk_overlap=settings.RAG_CHUNK_OVERLAP
)
