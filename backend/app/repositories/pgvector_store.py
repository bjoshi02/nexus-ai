
import numpy as np

from psycopg.rows import dict_row

from backend.app.repositories.base import VectorStore

from backend.app.database.connection import Database

from backend.app.core.config import settings

from backend.app.models.document import (
    DocumentChunk,
    VectorRecord,
    SearchResult
)


class PgVectorStore(VectorStore):

    def __init__(self, database: Database):

        self.database = database

    def _validate_embedding(
        self,
        embedding: list[float]
    ) -> np.ndarray:

        vector = np.asarray(
            embedding,
            dtype=np.float32
        )

        if vector.shape != (
            settings.EMBEDDING_DIMENSION,
        ):
            raise ValueError(
                "Invalid embedding dimension"
            )

        if not np.all(np.isfinite(vector)):
            raise ValueError(
                "Embedding contains invalid values"
            )

        if np.linalg.norm(vector) == 0:
            raise ValueError(
                "Embedding cannot be a zero vector"
            )

        return vector

    async def add(
        self,
        records: list[VectorRecord]
    ) -> None:

        if not records:
            return

        sql = """
            INSERT INTO document_chunks (
                id,
                document_id,
                content,
                source,
                page_number,
                chunk_index,
                embedding,
                embedding_model
            )
            VALUES (
                %s, %s, %s, %s,
                %s, %s, %s, %s
            )
            ON CONFLICT (id)
            DO UPDATE SET
                document_id = EXCLUDED.document_id,
                content = EXCLUDED.content,
                source = EXCLUDED.source,
                page_number = EXCLUDED.page_number,
                chunk_index = EXCLUDED.chunk_index,
                embedding = EXCLUDED.embedding,
                embedding_model = EXCLUDED.embedding_model
        """

        values = [
            (
                record.chunk.id,
                record.chunk.document_id,
                record.chunk.content,
                record.chunk.source,
                record.chunk.page_number,
                record.chunk.chunk_index,
                self._validate_embedding(
                    record.embedding
                ),
                settings.EMBEDDING_MODEL
            )
            for record in records
        ]

        async with self.database.pool.connection() as conn:

            async with conn.cursor() as cursor:

                await cursor.executemany(
                    sql,
                    values
                )

    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 3,
        threshold: float = 0.0
    ) -> list[SearchResult]:

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive"
            )

        if not -1.0 <= threshold <= 1.0:
            raise ValueError(
                "Invalid similarity threshold"
            )

        query_vector = self._validate_embedding(
            query_embedding
        )

        sql = """
            SELECT
                id,
                document_id,
                content,
                source,
                page_number,
                chunk_index,
                1 - (embedding <=> %s) AS score

            FROM document_chunks

            WHERE embedding_model = %s

            ORDER BY embedding <=> %s

            LIMIT %s
        """

        async with self.database.pool.connection() as conn:

            async with conn.cursor(
                row_factory=dict_row
            ) as cursor:

                await cursor.execute(
                    """
                    SELECT set_config(
                        'hnsw.ef_search',
                        %s,
                        true
                    )
                    """,
                    (str(settings.HNSW_EF_SEARCH),)
                )

                await cursor.execute(
                    sql,
                    (
                        query_vector,
                        settings.EMBEDDING_MODEL,
                        query_vector,
                        top_k
                    )
                )

                rows = await cursor.fetchall()

        results = []

        for row in rows:

            score = float(row["score"])

            if score < threshold:
                continue

            chunk = DocumentChunk(
                id=str(row["id"]),
                document_id=str(row["document_id"]),
                content=row["content"],
                source=row["source"],
                page_number=row["page_number"],
                chunk_index=row["chunk_index"]
            )

            results.append(
                SearchResult(
                    chunk=chunk,
                    score=score
                )
            )

        return results

    async def count(self) -> int:

        async with self.database.pool.connection() as conn:

            async with conn.cursor() as cursor:

                await cursor.execute(
                    "SELECT COUNT(*) FROM document_chunks"
                )

                row = await cursor.fetchone()

                return row[0]

    async def clear(self) -> None:

        async with self.database.pool.connection() as conn:

            async with conn.cursor() as cursor:

                await cursor.execute(
                    "TRUNCATE TABLE document_chunks"
                )
