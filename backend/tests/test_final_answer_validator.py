import pytest

from backend.app.agents.final_answer_validator import (
    FinalAnswerValidator,
    ValidationFailure,
)

from backend.app.agents.models import (
    ToolCall,
    ToolResult,
)

from backend.app.agents.state import (
    ToolExecutionTrace,
)


def make_trace(
    citation_ids=None,
    success=True,
    status="answered",
    tool_name="search_knowledge_base",
):

    citation_ids = citation_ids or []

    return ToolExecutionTrace(
        iteration=1,
        tool_call=ToolCall(
            id="call-1",
            name=tool_name,
            arguments="{}",
        ),
        tool_result=ToolResult(
            tool_call_id="call-1",
            tool_name=tool_name,
            success=success,
            output={
                "status": status,
                "sources": [
                    {
                        "citation_id": citation_id
                    }
                    for citation_id in citation_ids
                ],
            },
        ),
        duration_ms=1.0,
    )


def test_conversational_answer():

    result = FinalAnswerValidator.validate(
        answer="Hello! How can I help?",
        traces=[],
    )

    assert result.valid is True

    assert result.citation_valid is None


def test_valid_document_citation():

    result = FinalAnswerValidator.validate(
        answer="The entitlement is 30 days [abc:1].",
        traces=[make_trace(["abc:1"])],
    )

    assert result.valid is True

    assert result.citation_valid is True

    assert result.cited_ids == ["abc:1"]


def test_missing_citation():

    result = FinalAnswerValidator.validate(
        answer="The entitlement is 30 days.",
        traces=[make_trace(["abc:1"])],
    )

    assert result.valid is False

    assert result.citation_valid is False

    assert (
        ValidationFailure.MISSING_CITATIONS
        in result.failures
    )


def test_unknown_citation():

    result = FinalAnswerValidator.validate(
        answer="The entitlement is 30 days [xyz:1].",
        traces=[make_trace(["abc:1"])],
    )

    assert result.valid is False

    assert result.unknown_ids == ["xyz:1"]

    assert (
        ValidationFailure.UNKNOWN_CITATIONS
        in result.failures
    )


def test_legacy_citation():

    result = FinalAnswerValidator.validate(
        answer="The entitlement is 30 days [1].",
        traces=[make_trace(["abc:1"])],
    )

    assert result.valid is False

    assert (
        ValidationFailure.LEGACY_CITATIONS
        in result.failures
    )


def test_historical_citation_rejected():

    result = FinalAnswerValidator.validate(
        answer="As discussed earlier [old123:1].",
        traces=[],
    )

    assert result.valid is False

    assert result.unknown_ids == ["old123:1"]


def test_multiple_retrieval_calls():

    result = FinalAnswerValidator.validate(
        answer=(
            "2026: 24 days [abc:1]. "
            "2027: 30 days [xyz:1]."
        ),
        traces=[
            make_trace(["abc:1"]),
            make_trace(["xyz:1"]),
        ],
    )

    assert result.valid is True

    assert result.available_ids == [
        "abc:1",
        "xyz:1",
    ]


def test_mixed_valid_and_invalid_citations():

    result = FinalAnswerValidator.validate(
        answer="30 days [abc:1] [xyz:1].",
        traces=[make_trace(["abc:1"])],
    )

    assert result.valid is False

    assert result.unknown_ids == ["xyz:1"]


def test_duplicate_citations():

    result = FinalAnswerValidator.validate(
        answer="30 days [abc:1] [abc:1].",
        traces=[make_trace(["abc:1"])],
    )

    assert result.valid is True

    assert result.cited_ids == ["abc:1"]


def test_failed_tool_sources_ignored():

    result = FinalAnswerValidator.validate(
        answer="30 days [abc:1].",
        traces=[
            make_trace(
                ["abc:1"],
                success=False,
            )
        ],
    )

    assert result.valid is False

    assert result.available_ids == []


def test_insufficient_context_sources_ignored():

    result = FinalAnswerValidator.validate(
        answer="I could not find sufficient evidence.",
        traces=[
            make_trace(
                ["abc:1"],
                status="insufficient_context",
            )
        ],
    )

    assert result.valid is True

    assert result.citation_valid is None

    assert result.available_ids == []


def test_non_rag_tool_sources_ignored():

    result = FinalAnswerValidator.validate(
        answer="The result is 703.",
        traces=[
            make_trace(
                ["abc:1"],
                tool_name="calculator",
            )
        ],
    )

    assert result.valid is True

    assert result.available_ids == []


@pytest.mark.parametrize(
    "answer",
    [None, "", "   "],
)
def test_empty_answer(answer):

    result = FinalAnswerValidator.validate(
        answer=answer,
        traces=[],
    )

    assert result.valid is False

    assert (
        ValidationFailure.EMPTY_ANSWER
        in result.failures
    )


def test_corrective_prompt_contains_available_ids():

    result = FinalAnswerValidator.validate(
        answer="30 days.",
        traces=[
            make_trace([
                "abc:1",
                "abc:2",
            ])
        ],
    )

    prompt = result.corrective_prompt()

    assert "[abc:1]" in prompt

    assert "[abc:2]" in prompt

    assert "Include valid citations" in prompt


def test_corrective_prompt_contains_unknown_ids():

    result = FinalAnswerValidator.validate(
        answer="30 days [unknown:1].",
        traces=[make_trace(["abc:1"])],
    )

    prompt = result.corrective_prompt()

    assert "[unknown:1]" in prompt

    assert "[abc:1]" in prompt

    assert "Remove unsupported citations" in prompt


def test_malformed_source_identifiers_ignored():

    result = FinalAnswerValidator.validate(
        answer="No verified document evidence.",
        traces=[
            make_trace([
                "",
                "invalid",
                None,
                123,
            ])
        ],
    )

    assert result.valid is True

    assert result.available_ids == []