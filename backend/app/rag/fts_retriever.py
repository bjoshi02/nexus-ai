from backend.app.rag.metadata_filters import MetadataFilters
from backend.app.rag.retrieval_contracts import resolve_filters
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
        filters: MetadataFilters | None = None,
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
            **({"filters": filters} if filters is not None else {}),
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
            **({"filters": filters} if filters is not None else {}),
        )
    async def _execute_search(
        self,
        query: str,
        top_k: int,
        source: str | None,
        file_id: str | None,
        page_number: int | None,
        fallback: bool,
        filters: MetadataFilters | None = None,
    ) -> list[FTSResult]:
        conditions = [
            "dc.search_vector @@ sq.query",
            "dc.embedding_model = %s",
        ]
        params = [
            query,
            settings.EMBEDDING_MODEL,
        ]
        resolved = resolve_filters(
            filters,
            source=source,
            file_id=file_id,
            page_number=page_number,
        )
        filter_conditions, filter_params = resolved.to_sql()
        conditions.extend(filter_conditions)
        params.extend(filter_params)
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
                d.document_family,
                d.version,
                d.effective_from,
                d.effective_to,
                ts_rank_cd(
                    dc.search_vector,
                    sq.query,
                    32
                ) AS score
            FROM document_chunks dc
            LEFT JOIN documents d ON d.id = dc.file_id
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
                    document_family=row.get("document_family"),
                    version=row.get("version"),
                    effective_from=row.get("effective_from"),
                    effective_to=row.get("effective_to"),
                ),
                score=float(row["score"]),
            )
            for row in rows
        ]
