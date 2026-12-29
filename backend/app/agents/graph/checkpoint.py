from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from langgraph.checkpoint.postgres.aio import (
    AsyncPostgresSaver,
)

from backend.app.core.config import settings


class CheckpointManager:

    def __init__(self):

        conninfo = make_conninfo(
            host=settings.POSTGRES_HOST,
            port=settings.POSTGRES_PORT,
            dbname=settings.POSTGRES_DB,
            user=settings.POSTGRES_USER,
            password=settings.POSTGRES_PASSWORD,
            sslmode=settings.POSTGRES_SSLMODE,
        )

        self.pool = AsyncConnectionPool(
            conninfo=conninfo,
            min_size=settings.DB_POOL_MIN_SIZE,
            max_size=settings.DB_POOL_MAX_SIZE,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
            open=False,
        )

        self._saver: AsyncPostgresSaver | None = None

    async def connect(self) -> None:

        if self._saver is not None:
            return

        await self.pool.open(wait=True)

        try:
            saver = AsyncPostgresSaver(self.pool)

            await saver.setup()

            self._saver = saver

        except BaseException:
            await self.pool.close()
            raise

    async def close(self) -> None:

        self._saver = None

        await self.pool.close()

    @property
    def saver(self) -> AsyncPostgresSaver:

        if self._saver is None:
            raise RuntimeError(
                "Checkpoint manager is not initialized"
            )

        return self._saver


checkpoint_manager = CheckpointManager()