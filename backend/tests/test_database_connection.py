from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import backend.app.database.connection as connection_module


@pytest.mark.asyncio
async def test_connect_creates_vector_extension_before_opening_pool(
    monkeypatch,
):
    events = []

    class FakeConnection:
        async def __aenter__(self):
            events.append("connection_open")
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            events.append("connection_close")

        async def execute(self, query):
            events.append(("execute", query))

        async def commit(self):
            events.append("commit")

    class FakeAsyncConnection:
        @staticmethod
        async def connect(conninfo):
            events.append("direct_connect")
            return FakeConnection()

    monkeypatch.setattr(
        connection_module,
        "AsyncConnection",
        FakeAsyncConnection,
    )

    db = connection_module.Database()

    async def fake_pool_open(wait):
        events.append(("pool_open", wait))

    db.pool = SimpleNamespace(
        open=AsyncMock(side_effect=fake_pool_open),
        close=AsyncMock(),
    )

    await db.connect()

    assert events == [
        "direct_connect",
        "connection_open",
        (
            "execute",
            "CREATE EXTENSION IF NOT EXISTS vector",
        ),
        "commit",
        "connection_close",
        ("pool_open", True),
    ]

    db.pool.open.assert_awaited_once_with(wait=True)