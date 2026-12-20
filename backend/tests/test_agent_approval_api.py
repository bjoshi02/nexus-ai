import asyncio
import secrets

from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio

from fastapi import FastAPI
from langgraph.checkpoint.memory import InMemorySaver

from backend.app.api import agent as agent_api
from backend.app.agents.graph.graph_agent import GraphAgent
from backend.app.agents.memory.context_manager import (
    MemoryContextManager,
)
from backend.app.agents.models import AgentLLMResponse, ToolCall
from backend.app.agents.tool_registry import ToolRegistry
from backend.app.agents.tools.approval_demo import ApprovalDemoTool
from backend.app.models.conversation import (
    Conversation,
    ConversationSnapshot,
)
from backend.app.repositories.approval_repository import (
    ApprovalBusyError,
    ApprovalNotFoundError,
)
from backend.app.services.conversation_service import (
    ConversationService,
)


class InMemoryApprovalRepository:

    def __init__(self):
        self.records = {}
        self.busy = set()

    async def create(
        self,
        thread_id,
        session_id,
        session_version,
        memory_context,
    ):
        token = secrets.token_urlsafe(32)

        self.records[thread_id] = {
            "session_id": session_id,
            "session_version": session_version,
            "memory_context": asdict(memory_context),
            "token": token,
        }

        return token

    @asynccontextmanager
    async def lock_execution(
        self,
        thread_id,
        session_id,
        token,
    ):
        record = self.records.get(thread_id)

        if (
            record is None
            or record["session_id"] != session_id
            or record["token"] != token
        ):
            raise ApprovalNotFoundError()

        if thread_id in self.busy:
            raise ApprovalBusyError()

        self.busy.add(thread_id)

        try:
            yield record
        finally:
            self.busy.remove(thread_id)

    async def delete(self, thread_id):
        self.records.pop(thread_id, None)


@pytest_asyncio.fixture
async def setup(monkeypatch):

    llm = AsyncMock()
    llm.model = "test-model"
    llm.provider = "mock"

    llm.generate_with_tools.side_effect = [
        AgentLLMResponse(
            tool_calls=[
                ToolCall(
                    id="demo_1",
                    name="approval_demo",
                    arguments='{"value":"example"}',
                )
            ]
        ),
        AgentLLMResponse(
            content="The simulated action completed."
        ),
    ]

    registry = ToolRegistry()
    registry.register(ApprovalDemoTool())

    agent = GraphAgent(
        llm_service=llm,
        registry=registry,
        checkpointer=InMemorySaver(),
    )

    now = datetime.now(timezone.utc)

    conversation = Conversation(
        id=uuid4(),
        version=0,
        created_at=now,
        updated_at=now,
    )

    repository = AsyncMock()
    repository.create.return_value = conversation

    repository.load_snapshot.return_value = (
        ConversationSnapshot(
            conversation=conversation,
            messages=[],
        )
    )

    repository.append_turn.return_value = (
        conversation.model_copy(
            update={"version": 1}
        )
    )

    service = ConversationService(
        repository=repository,
        context_manager=MemoryContextManager(),
    )

    approvals = InMemoryApprovalRepository()

    monkeypatch.setattr(
        agent_api.settings,
        "AGENT_ENGINE",
        "langgraph",
    )

    monkeypatch.setattr(
        agent_api,
        "create_api_agent",
        lambda: agent,
    )

    monkeypatch.setattr(
        agent_api,
        "conversation_service",
        service,
    )

    monkeypatch.setattr(
        agent_api,
        "approval_repository",
        approvals,
    )

    app = FastAPI()
    app.include_router(agent_api.router)

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:

        yield {
            "client": client,
            "agent": agent,
            "llm": llm,
            "repository": repository,
            "approvals": approvals,
            "conversation": conversation,
        }


async def start_execution(setup):

    response = await setup["client"].post(
        "/api/v1/agent/query",
        json={
            "question": "Run an approval demonstration"
        },
    )

    assert response.status_code == 200

    return response.json()


def approval_payload(pending, action="approve"):

    return {
        "thread_id": pending["thread_id"],
        "session_id": pending["session_id"],
        "approval_id": (
            pending["approval_request"]["approval_id"]
        ),
        "approval_token": pending["approval_token"],
        "action": action,
    }


@pytest.mark.asyncio
async def test_query_returns_pending_approval(setup):

    pending = await start_execution(setup)

    assert pending["status"] == "awaiting_approval"
    assert pending["approval_request"] is not None
    assert pending["approval_token"]
    assert pending["total_tool_calls"] == 0
    assert pending["session_version"] == 0
    assert not pending["memory"]["persisted"]

    setup["repository"].append_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_approval_persists_completed_turn(setup):

    pending = await start_execution(setup)
    payload = approval_payload(pending)

    response = await setup["client"].post(
        "/api/v1/agent/approval",
        json=payload,
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "completed"
    assert result["session_id"] == pending["session_id"]
    assert result["thread_id"] == pending["thread_id"]
    assert result["session_version"] == 1
    assert result["memory"]["persisted"]
    assert result["approval_token"] is None
    assert result["total_tool_calls"] == 1

    setup["repository"].append_turn.assert_awaited_once()

    replay = await setup["client"].post(
        "/api/v1/agent/approval",
        json=payload,
    )

    assert replay.status_code == 404

    setup["repository"].append_turn.assert_awaited_once()


@pytest.mark.asyncio
async def test_rejection_does_not_execute_or_persist(setup):

    pending = await start_execution(setup)

    response = await setup["client"].post(
        "/api/v1/agent/approval",
        json=approval_payload(
            pending,
            action="reject",
        ),
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "rejected"
    assert result["total_tool_calls"] == 0
    assert not result["memory"]["persisted"]

    setup["repository"].append_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_wrong_token_rejected(setup):

    pending = await start_execution(setup)
    payload = approval_payload(pending)

    payload["approval_token"] = "x" * 43

    response = await setup["client"].post(
        "/api/v1/agent/approval",
        json=payload,
    )

    assert response.status_code == 404

    setup["repository"].append_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_wrong_session_rejected(setup):

    pending = await start_execution(setup)
    payload = approval_payload(pending)

    payload["session_id"] = str(uuid4())

    response = await setup["client"].post(
        "/api/v1/agent/approval",
        json=payload,
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_wrong_approval_id_rejected(setup):

    pending = await start_execution(setup)
    payload = approval_payload(pending)

    payload["approval_id"] = "0" * 64

    response = await setup["client"].post(
        "/api/v1/agent/approval",
        json=payload,
    )

    assert response.status_code == 409

    setup["repository"].append_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_stale_conversation_rejected(setup):

    pending = await start_execution(setup)

    setup["repository"].load_snapshot.return_value = (
        ConversationSnapshot(
            conversation=setup["conversation"].model_copy(
                update={"version": 1}
            ),
            messages=[],
        )
    )

    response = await setup["client"].post(
        "/api/v1/agent/approval",
        json=approval_payload(pending),
    )

    assert response.status_code == 409

    setup["repository"].append_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_concurrent_approval_requests(
    setup,
    monkeypatch,
):
    pending = await start_execution(setup)
    payload = approval_payload(pending)

    agent = setup["agent"]
    original_resume = agent.resume

    started = asyncio.Event()
    release = asyncio.Event()

    async def delayed_resume(*args, **kwargs):

        started.set()

        await release.wait()

        return await original_resume(
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        agent,
        "resume",
        delayed_resume,
    )

    first = asyncio.create_task(
        setup["client"].post(
            "/api/v1/agent/approval",
            json=payload,
        )
    )

    try:
        await asyncio.wait_for(
            started.wait(),
            timeout=5,
        )

        second = await setup["client"].post(
            "/api/v1/agent/approval",
            json=payload,
        )

        assert second.status_code == 409

    finally:
        release.set()

        first_response = await asyncio.wait_for(
            first,
            timeout=10,
        )

    assert first_response.status_code == 200

    assert first_response.json()["status"] == "completed"

    setup["repository"].append_turn.assert_awaited_once()


@pytest.mark.asyncio
async def test_normal_query_remains_compatible(setup):

    setup["llm"].generate_with_tools.side_effect = [
        AgentLLMResponse(content="Hello!")
    ]

    response = await setup["client"].post(
        "/api/v1/agent/query",
        json={"question": "Hello"},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "completed"
    assert result["approval_request"] is None
    assert result["approval_token"] is None
    assert result["memory"]["persisted"]
