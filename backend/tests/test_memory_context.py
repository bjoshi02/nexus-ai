from datetime import datetime, timezone
from uuid import uuid4

import pytest

from backend.app.agents.memory.context_manager import (
    MemoryContextManager,
)
from backend.app.models.conversation import (
    ConversationMessage,
)


CONVERSATION_ID = uuid4()


class FakeTokenCounter:

    def count(self, text: str) -> int:

        return len(text.split())


def make_turn(
    turn_number: int,
    question: str = "Hello there",
    answer: str = "How are you",
):

    return [
        ConversationMessage(
            id=turn_number * 2 - 1,
            conversation_id=CONVERSATION_ID,
            turn_number=turn_number,
            role="user",
            content=question,
            created_at=datetime.now(timezone.utc),
        ),
        ConversationMessage(
            id=turn_number * 2,
            conversation_id=CONVERSATION_ID,
            turn_number=turn_number,
            role="assistant",
            content=answer,
            created_at=datetime.now(timezone.utc),
        ),
    ]


def manager(max_tokens=100):

    return MemoryContextManager(
        max_tokens=max_tokens,
        counter=FakeTokenCounter(),
    )


def test_empty_history():

    result = manager().build([])

    assert result.messages == []
    assert result.estimated_tokens == 0
    assert result.retained_turns == 0
    assert result.excluded_turns == 0


def test_single_turn():

    result = manager().build(make_turn(1))

    assert result.retained_turns == 1
    assert len(result.messages) == 2
    assert result.estimated_tokens == 15


def test_multiple_turns():

    messages = (
        make_turn(1)
        + make_turn(2)
        + make_turn(3)
    )

    result = manager().build(messages)

    assert result.retained_turns == 3
    assert len(result.messages) == 6
    assert result.estimated_tokens == 45


def test_recent_turns_prioritized():

    messages = (
        make_turn(1, "First", "First answer")
        + make_turn(2, "Second", "Second answer")
        + make_turn(3, "Third", "Third answer")
    )

    result = manager(26).build(messages)

    assert result.retained_turns == 2
    assert result.excluded_turns == 1

    assert result.messages[0]["content"] == "Second"
    assert result.messages[2]["content"] == "Third"


def test_exact_budget():

    result = manager(15).build(make_turn(1))

    assert result.retained_turns == 1
    assert result.estimated_tokens == 15


def test_budget_too_small():

    result = manager(14).build(make_turn(1))

    assert result.messages == []
    assert result.retained_turns == 0
    assert result.excluded_turns == 1


def test_turns_not_split():

    result = manager(20).build(
        make_turn(1) + make_turn(2)
    )

    assert len(result.messages) == 2

    assert [
        message["role"]
        for message in result.messages
    ] == ["user", "assistant"]


def test_chronological_order():

    messages = (
        make_turn(3, "Third", "Answer three")
        + make_turn(1, "First", "Answer one")
        + make_turn(2, "Second", "Answer two")
    )

    result = manager().build(messages)

    assert [
        message["content"]
        for message in result.messages
        if message["role"] == "user"
    ] == [
        "First",
        "Second",
        "Third",
    ]


def test_incomplete_latest_turn():

    messages = (
        make_turn(1)
        + make_turn(2)[:1]
    )

    result = manager().build(messages)

    assert result.messages == []
    assert result.retained_turns == 0


def test_oversized_latest_turn():

    messages = (
        make_turn(1)
        + make_turn(
            2,
            question="word " * 100,
            answer="Answer",
        )
    )

    result = manager(50).build(messages)

    assert result.messages == []


def test_no_internal_metadata_in_messages():

    result = manager().build(make_turn(1))

    for message in result.messages:

        assert set(message.keys()) == {
            "role",
            "content",
        }


def test_invalid_budget():

    with pytest.raises(ValueError):

        manager(0)