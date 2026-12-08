
import numpy as np

from psycopg.rows import dict_row

from backend.app.repositories.base import (
    DocumentVectorStore
)

from backend.app.database.connection import Database

from backend.app.core.config import settings

from backend.app.models.document import (
    DocumentChunk,
    VectorRecord,
    SearchResult
)

from backend.app.models.document import DocumentMetadata


class PgVectorStore(DocumentVectorStore):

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
        threshold: float = 0.0,
        source: str | None = None,
        file_id: str | None = None,
        page_number: int | None = None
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

        conditions = [
            "embedding_model = %s"
        ]

        params = [
            settings.EMBEDDING_MODEL
        ]

        if source is not None:

            conditions.append("source = %s")
            params.append(source)

        if file_id is not None:

            conditions.append("file_id = %s")
            params.append(file_id)

        if page_number is not None:

            conditions.append("page_number = %s")
            params.append(page_number)

        where_clause = " AND ".join(conditions)

        has_filters = any(
            value is not None
            for value in (
                source,
                file_id,
                page_number
            )
        )

        if has_filters:

            # Materialise eligible rows first.
            # Perform exact similarity search on them.
            sql = f"""
                WITH eligible AS MATERIALIZED (

                    SELECT
                        id,
                        file_id,
                        document_id,
                        content,
                        source,
                        page_number,
                        chunk_index,
                        embedding

                    FROM document_chunks

                    WHERE {where_clause}
                )

                SELECT
                    id,
                    file_id,
                    document_id,
                    content,
                    source,
                    page_number,
                    chunk_index,
                    1 - (embedding <=> %s) AS score

                FROM eligible

                ORDER BY embedding <=> %s

                LIMIT %s
            """

            query_params = (
                *params,
                query_vector,
                query_vector,
                top_k
            )

        else:

            # HNSW-compatible unrestricted search.
            sql = f"""
                SELECT
                    id,
                    file_id,
                    document_id,
                    content,
                    source,
                    page_number,
                    chunk_index,
                    1 - (embedding <=> %s) AS score

                FROM document_chunks

                WHERE {where_clause}

                ORDER BY embedding <=> %s

                LIMIT %s
            """

            query_params = (
                query_vector,
                *params,
                query_vector,
                top_k
            )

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
                    (
                        str(settings.HNSW_EF_SEARCH),
                    )
                )

                await cursor.execute(
                    sql,
                    query_params
                )

                rows = await cursor.fetchall()

        results = []

        for row in rows:

            score = float(row["score"])

            if score < threshold:
                continue

            chunk = DocumentChunk(
                id=str(row["id"]),
                file_id=(
                    str(row["file_id"])
                    if row["file_id"] is not None
                    else None
                ),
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
                    """
                    TRUNCATE TABLE
                        document_chunks,
                        documents
                    """
                )

    async def find_document_by_hash(
        self,
        content_hash: str
    ) -> DocumentMetadata | None:

        async with self.database.pool.connection() as conn:

            async with conn.cursor(
                row_factory=dict_row
            ) as cursor:

                await cursor.execute(
                    """
                    SELECT *
                    FROM documents
                    WHERE content_hash = %s
                    """,
                    (content_hash,)
                )

                row = await cursor.fetchone()

        if row is None:
            return None

        row["id"] = str(row["id"])

        return DocumentMetadata(**row)


    async def save_document(
        self,
        document: DocumentMetadata,
        records: list[VectorRecord]
    ) -> bool:

        document_sql = """
            INSERT INTO documents (
                id,
                filename,
                content_hash,
                file_type,
                file_size,
                chunk_count
            )
            VALUES (%s, %s, %s, %s, %s, %s)

            ON CONFLICT (content_hash)
            DO NOTHING

            RETURNING id
        """

        chunk_sql = """
            INSERT INTO document_chunks (
                id,
                file_id,
                document_id,
                content,
                source,
                page_number,
                chunk_index,
                embedding,
                embedding_model
            )
            VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s
            )
        """

        values = [
            (
                record.chunk.id,
                document.id,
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

                await cursor.execute(
                    document_sql,
                    (
                        document.id,
                        document.filename,
                        document.content_hash,
                        document.file_type,
                        document.file_size,
                        document.chunk_count
                    )
                )

                inserted = await cursor.fetchone()

                if inserted is None:
                    return False

                await cursor.executemany(
                    chunk_sql,
                    values
                )

        return True

    async def list_documents(
        self,
        limit: int = 100,
        offset: int = 0
    ) -> list[DocumentMetadata]:

        async with self.database.pool.connection() as conn:

            async with conn.cursor(
                row_factory=dict_row
            ) as cursor:

                await cursor.execute(
                    """
                    SELECT *
                    FROM documents
                    ORDER BY created_at DESC, id DESC
                    LIMIT %s OFFSET %s
                    """,
                    (limit, offset)
                )

                rows = await cursor.fetchall()

        documents = []

        for row in rows:

            row["id"] = str(row["id"])

            documents.append(
                DocumentMetadata(**row)
            )

        return documents

    async def delete_document(
        self,
        file_id: str
    ) -> bool:

        async with self.database.pool.connection() as conn:

            async with conn.cursor() as cursor:

                await cursor.execute(
                    """
                    DELETE FROM documents
                    WHERE id = %s
                    RETURNING id
                    """,
                    (file_id,)
                )

                deleted = await cursor.fetchone()

        return deleted is not None
