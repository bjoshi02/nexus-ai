from dataclasses import dataclass

from psycopg_pool import AsyncConnectionPool
from psycopg.rows import dict_row

from backend.app.models.document import DocumentChunk
from backend.app.core.config import settings


@dataclass(frozen=True)
class FTSResult:

    chunk: DocumentChunk
    score: float

    @property
    def chunk_id(self) -> str:
        return str(self.chunk.id)

    @property
    def content(self) -> str:
        return self.chunk.content


class FTSRetriever:

    def __init__(self, pool: AsyncConnectionPool):
        self.pool = pool

    async def search(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
        file_id: str | None = None,
        page_number: int | None = None,
    ) -> list[FTSResult]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not query.strip():
            return []

        # Step 1: Strict lexical retrieval.

        results = await self._execute_search(
            query=query,
            top_k=top_k,
            source=source,
            file_id=file_id,
            page_number=page_number,
            fallback=False,
        )

        if results:
            return results

        # Step 2: Broader OR-based retrieval.

        return await self._execute_search(
            query=query,
            top_k=top_k,
            source=source,
            file_id=file_id,
            page_number=page_number,
            fallback=True,
        )

    async def _execute_search(
        self,
        query: str,
        top_k: int,
        source: str | None,
        file_id: str | None,
        page_number: int | None,
        fallback: bool,
    ) -> list[FTSResult]:

        conditions = [
            "dc.search_vector @@ sq.query",
            "dc.embedding_model = %s",
        ]

        params = [
            query,
            settings.EMBEDDING_MODEL,
        ]

        if source is not None:
            conditions.append("dc.source = %s")
            params.append(source)

        if file_id is not None:
            conditions.append("dc.file_id = %s")
            params.append(file_id)

        if page_number is not None:
            conditions.append("dc.page_number = %s")
            params.append(page_number)

        where_clause = " AND ".join(conditions)

        if fallback:
            query_expression = """
                (
                    SELECT string_agg(
                        quote_literal(lexeme),
                        ' | '
                    )::tsquery
                    FROM unnest(
                        tsvector_to_array(
                            to_tsvector('english', %s)
                        )
                    ) AS terms(lexeme)
                )
            """
        else:
            query_expression = """
                websearch_to_tsquery('english', %s)
            """

        sql = f"""
            WITH search_query AS (
                SELECT {query_expression} AS query
            )
            SELECT
                dc.id,
                dc.file_id,
                dc.document_id,
                dc.content,
                dc.source,
                dc.page_number,
                dc.chunk_index,
                ts_rank_cd(
                    dc.search_vector,
                    sq.query,
                    32
                ) AS score
            FROM document_chunks dc
            CROSS JOIN search_query sq
            WHERE {where_clause}
            ORDER BY score DESC, dc.id
            LIMIT %s
        """

        params.append(top_k)

        async with self.pool.connection() as conn:
            async with conn.cursor(
                row_factory=dict_row
            ) as cursor:

                await cursor.execute(
                    sql,
                    tuple(params),
                )

                rows = await cursor.fetchall()

        return [
            FTSResult(
                chunk=DocumentChunk(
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
                    chunk_index=row["chunk_index"],
                ),
                score=float(row["score"]),
            )
            for row in rows
        ]