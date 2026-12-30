
import asyncio
import logging
from time import perf_counter
from typing import Awaitable, Callable

from backend.app.agents.graph.checkpoint import checkpoint_manager
from backend.app.core.config import settings
from backend.app.database.connection import database
from backend.app.services.embedding_service import embedding_service
from backend.app.services.llm_service import (
    agent_llm_service,
    llm_service,
)

logger = logging.getLogger("nexusai.health")

HEALTH_CHECK_TIMEOUT_SECONDS = 3.0


async def check_database() -> None:
    async with database.pool.connection() as connection:
        await connection.execute("SELECT 1")


async def check_checkpoint_database() -> None:
    async with checkpoint_manager.pool.connection() as connection:
        await connection.execute("SELECT 1")


async def check_llm_provider() -> None:
    await llm_service.check_health()


async def check_agent_llm_provider() -> None:
    await agent_llm_service.check_health()


async def check_embedding_provider() -> None:
    await embedding_service.check_health()


async def _run_check(
    name: str,
    check: Callable[[], Awaitable[None]],
) -> dict:
    started_at = perf_counter()
    try:
        await asyncio.wait_for(
            check(),
            timeout=HEALTH_CHECK_TIMEOUT_SECONDS,
        )
        return {
            "status": "UP",
            "duration_ms": round(
                (perf_counter() - started_at) * 1000,
                2,
            ),
        }
    except Exception as exc:
        duration_ms = round(
            (perf_counter() - started_at) * 1000,
            2,
        )
        logger.warning(
            "Readiness check failed",
            extra={
                "dependency": name,
                "error_type": type(exc).__name__,
                "duration_ms": duration_ms,
            },
        )
        return {
            "status": "DOWN",
            "duration_ms": duration_ms,
        }


async def readiness_report() -> dict:
    checks_to_run = {
        "database": check_database,
        "llm_provider": check_llm_provider,
        "agent_llm_provider": check_agent_llm_provider,
        "embedding_provider": check_embedding_provider,
    }

    if settings.AGENT_ENGINE == "langgraph":
        checks_to_run["checkpoint_database"] = (
            check_checkpoint_database
        )

    names = list(checks_to_run)
    results = await asyncio.gather(
        *[
            _run_check(name, check)
            for name, check in checks_to_run.items()
        ]
    )

    checks = dict(zip(names, results))
    ready = all(
        result["status"] == "UP"
        for result in checks.values()
    )

    return {
        "status": "UP" if ready else "DOWN",
        "application": "NexusAI",
        "version": "0.1.0",
        "checks": checks,
    }
