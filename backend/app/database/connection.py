from psycopg import AsyncConnection
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool
from pgvector.psycopg import register_vector_async

from backend.app.core.config import settings


async def configure_connection(connection):
    await register_vector_async(connection)
    await connection.commit()


class Database:

    def __init__(self):
        self.conninfo = make_conninfo(
            host=settings.POSTGRES_HOST,
            port=settings.POSTGRES_PORT,
            dbname=settings.POSTGRES_DB,
            user=settings.POSTGRES_USER,
            password=settings.POSTGRES_PASSWORD,
            sslmode=settings.POSTGRES_SSLMODE,
        )

        self.pool = AsyncConnectionPool(
            conninfo=self.conninfo,
            min_size=settings.DB_POOL_MIN_SIZE,
            max_size=settings.DB_POOL_MAX_SIZE,
            configure=configure_connection,
            open=False,
        )

    async def connect(self):
        async with await AsyncConnection.connect(
            self.conninfo
        ) as connection:
            await connection.execute(
                "CREATE EXTENSION IF NOT EXISTS vector"
            )
            await connection.commit()

        await self.pool.open(wait=True)

    async def close(self):
        await self.pool.close()


database = Database()