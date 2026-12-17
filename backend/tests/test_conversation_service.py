from datetime import datetime, timezone
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from backend.app.agents.memory.context_manager import (
    MemoryContextManager,
)
from backend.app.agents.state import (
    AgentResult,
    AgentStatus,
)
from backend.app.models.conversation import (
    Conversation,
    ConversationConflictError,
    ConversationMessage,
    ConversationNotFoundError,
    ConversationSnapshot,
)
from backend.app.services.conversation_service import (
    ConversationService,
)


def make_conversation(version=0):

    now = datetime.now(timezone.utc)

    return Conversation(
        id=uuid4(),
        version=version,
        created_at=now,
        updated_at=now,
    )


def make_result(
    question="Hello",
    answer="Hi",
    status=AgentStatus.COMPLETED,
):

    return AgentResult(
        question=question,
        answer=answer,
        status=status,
        iterations=1,
        total_tool_calls=0,
        traces=[],
        duration_ms=10,
        llm_duration_ms=10,
        tool_duration_ms=0,
    )


@pytest.fixture
def setup():

    repository = AsyncMock()

    agent = AsyncMock()

    agent.run.return_value = make_result()

    service = ConversationService(
        repository=repository,
        context_manager=MemoryContextManager(),
    )

    return service, repository, agent


@pytest.mark.asyncio
async def test_create_new_conversation(setup):

    service, repository, agent = setup

    conversation = make_conversation()

    repository.create.return_value = conversation

    execution = await service.execute(
        agent=agent,
        question="Hello",
    )

    assert execution.conversation.id == conversation.id

    assert execution.memory_context.retained_turns == 0

    repository.create.assert_awaited_once()

    repository.load_snapshot.assert_not_awaited()

    agent.run.assert_awaited_once_with(
        question="Hello",
        history=[],
    )


@pytest.mark.asyncio
async def test_load_existing_conversation(setup):

    service, repository, agent = setup

    conversation = make_conversation(version=1)

    messages = [
        ConversationMessage(
            id=1,
            conversation_id=conversation.id,
            turn_number=1,
            role="user",
            content="My name is Alex.",
            created_at=conversation.created_at,
        ),
        ConversationMessage(
            id=2,
            conversation_id=conversation.id,
            turn_number=1,
            role="assistant",
            content="Hello Alex.",
            created_at=conversation.created_at,
        ),
    ]

    repository.load_snapshot.return_value = (
        ConversationSnapshot(
            conversation=conversation,
            messages=messages,
        )
    )

    execution = await service.execute(
        agent=agent,
        question="What is my name?",
        session_id=conversation.id,
    )

    assert execution.memory_context.retained_turns == 1

    repository.create.assert_not_awaited()

    repository.load_snapshot.assert_awaited_once_with(
        conversation_id=conversation.id,
        max_turns=50,
    )

    agent.run.assert_awaited_once_with(
        question="What is my name?",
        history=[
            {
                "role": "user",
                "content": "My name is Alex.",
            },
            {
                "role": "assistant",
                "content": "Hello Alex.",
            },
        ],
    )


@pytest.mark.asyncio
async def test_persist_successful_execution(setup):

    service, repository, agent = setup

    conversation = make_conversation()

    repository.create.return_value = conversation

    updated = conversation.model_copy(
        update={"version": 1}
    )

    repository.append_turn.return_value = updated

    execution = await service.execute(
        agent=agent,
        question="Hello",
    )

    saved = await service.persist(
        execution=execution,
    )

    assert saved.version == 1

    repository.append_turn.assert_awaited_once_with(
        conversation_id=conversation.id,
        expected_version=0,
        question="Hello",
        answer="Hi",
    )


@pytest.mark.asyncio
async def test_failed_execution_not_persisted(setup):

    service, repository, agent = setup

    repository.create.return_value = make_conversation()

    agent.run.return_value = make_result(
        answer=None,
        status=AgentStatus.FAILED,
    )

    execution = await service.execute(
        agent=agent,
        question="Hello",
    )

    saved = await service.persist(execution)

    assert saved is None

    repository.append_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalid_citations_not_persisted(setup):

    service, repository, agent = setup

    repository.create.return_value = make_conversation()

    execution = await service.execute(
        agent=agent,
        question="Hello",
    )

    saved = await service.persist(
        execution=execution,
        citation_valid=False,
    )

    assert saved is None

    repository.append_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_unknown_session(setup):

    service, repository, agent = setup

    repository.load_snapshot.side_effect = (
        ConversationNotFoundError(
            "Conversation not found"
        )
    )

    with pytest.raises(ConversationNotFoundError):

        await service.execute(
            agent=agent,
            question="Hello",
            session_id=uuid4(),
        )

    agent.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_conversation_conflict_propagates(setup):

    service, repository, agent = setup

    repository.create.return_value = make_conversation()

    repository.append_turn.side_effect = (
        ConversationConflictError(
            "Conversation changed"
        )
    )

    execution = await service.execute(
        agent=agent,
        question="Hello",
    )

    with pytest.raises(ConversationConflictError):

        await service.persist(execution)


@pytest.mark.asyncio
async def test_empty_question_rejected(setup):

    service, repository, agent = setup

    with pytest.raises(ValueError):

        await service.execute(
            agent=agent,
            question=" ",
        )

    repository.create.assert_not_awaited()

    agent.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_answer_not_persisted(setup):

    service, repository, agent = setup

    repository.create.return_value = make_conversation()

    agent.run.return_value = make_result(
        answer=" ",
    )

    execution = await service.execute(
        agent=agent,
        question="Hello",
    )

    saved = await service.persist(execution)

    assert saved is None

    repository.append_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_execution_does_not_persist_automatically(setup):

    service, repository, agent = setup

    repository.create.return_value = make_conversation()

    await service.execute(
        agent=agent,
        question="Hello",
    )

    repository.append_turn.assert_not_awaited()