from dataclasses import dataclass
from psycopg_pool import AsyncConnectionPool
from psycopg.rows import dict_row


@dataclass(frozen=True)
class FTSResult:
    chunk_id: str
    content: str
    score: float


class FTSRetriever:

    def __init__(self, pool: AsyncConnectionPool):
        self.pool = pool

    async def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[FTSResult]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not query.strip():
            return []

        sql = """
            WITH search_query AS (
                SELECT websearch_to_tsquery(
                    'english',
                    %s
                ) AS query
            )
            SELECT
                dc.id AS chunk_id,
                dc.content,
                ts_rank_cd(
                    dc.search_vector,
                    sq.query,
                    32
                ) AS score
            FROM document_chunks dc
            CROSS JOIN search_query sq
            WHERE dc.search_vector @@ sq.query
            ORDER BY score DESC, dc.id
            LIMIT %s
        """

        async with self.pool.connection() as conn:
            async with conn.cursor(
                row_factory=dict_row
            ) as cursor:

                await cursor.execute(
                    sql,
                    (query, top_k),
                )

                rows = await cursor.fetchall()

        return [
            FTSResult(
                chunk_id=str(row["chunk_id"]),
                content=row["content"],
                score=float(row["score"]),
            )
            for row in rows
        ]