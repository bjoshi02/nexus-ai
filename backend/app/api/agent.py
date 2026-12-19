import logging

from fastapi import APIRouter, HTTPException

from backend.app.agents.agent_factory import create_agent

from backend.app.agents.graph.checkpoint import (
    checkpoint_manager,
)

from backend.app.agents.graph.graph_agent import (
    GraphAgentResult,
)

from backend.app.core.config import settings

from backend.app.agents.final_answer_validator import (
    FinalAnswerValidator,
)

from backend.app.agents.state import AgentResult

from backend.app.models.agent import (
    AgentMemoryMetrics,
    AgentQueryRequest,
    AgentQueryResponse,
    AgentSourceReference,
    AgentToolTrace,
)

from backend.app.models.conversation import (
    ConversationConflictError,
    ConversationNotFoundError,
)

from backend.app.services.conversation_service import (
    conversation_service,
)

logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/api/v1/agent",
    tags=["Agent"],
)


CITATION_PATTERN = (
    FinalAnswerValidator.CITATION_PATTERN
)

LEGACY_CITATION_PATTERN = (
    FinalAnswerValidator.LEGACY_CITATION_PATTERN
)


def collect_sources(
    result: AgentResult,
) -> list[AgentSourceReference]:

    sources = {}

    for trace in result.traces:

        if (
            trace.tool_call.name
            != "search_knowledge_base"
        ):
            continue

        if not trace.tool_result.success:
            continue

        output = trace.tool_result.output

        if not isinstance(output, dict):
            continue

        if output.get("status") != "answered":
            continue

        for source in output.get("sources", []):

            reference = (
                AgentSourceReference.model_validate(
                    source
                )
            )

            sources[reference.citation_id] = reference

    return list(sources.values())


def validate_agent_citations(
    answer: str | None,
    sources: list[AgentSourceReference],
) -> bool | None:

    validation = FinalAnswerValidator.validate_citations(
        answer=answer,
        available_ids={
            source.citation_id
            for source in sources
        },
    )

    return validation.citation_valid


def build_agent_response(
    result: AgentResult,
    model: str,
    provider: str,
) -> AgentQueryResponse:

    sources = collect_sources(result)

    citation_valid = validate_agent_citations(
        answer=result.answer,
        sources=sources,
    )

    traces = [
        AgentToolTrace(
            iteration=trace.iteration,
            tool_name=trace.tool_call.name,
            success=trace.tool_result.success,
            duration_ms=trace.duration_ms,
        )
        for trace in result.traces
    ]

    return AgentQueryResponse(
        question=result.question,
        answer=result.answer,
        status=result.status,
        sources=sources,
        traces=traces,
        iterations=result.iterations,
        total_tool_calls=result.total_tool_calls,
        correction_retries=result.correction_retries,
        reliability=result.reliability,
        duration_ms=result.duration_ms,
        llm_duration_ms=result.llm_duration_ms,
        tool_duration_ms=result.tool_duration_ms,
        model=model,
        provider=provider,
        citation_valid=citation_valid,
        error=result.error,
        thread_id=(
            result.thread_id
            if isinstance(result, GraphAgentResult)
            else None
        ),
    )


@router.post(
    "/query",
    response_model=AgentQueryResponse,
)
async def query_agent(
    request: AgentQueryRequest,
):

    try:

        if settings.AGENT_ENGINE == "langgraph":
            agent = create_agent(
                checkpointer=checkpoint_manager.saver,
            )
        else:
            agent = create_agent()

        execution = await conversation_service.execute(
            agent=agent,
            question=request.question,
            session_id=request.session_id,
        )

        response = build_agent_response(
            result=execution.result,
            model=agent.llm_service.model,
            provider=agent.llm_service.provider,
        )

        if response.citation_valid is False:

            logger.warning(
                "Agent citation validation failed"
            )

        updated_conversation = (
            await conversation_service.persist(
                execution=execution,
                citation_valid=response.citation_valid,
            )
        )

        response.session_id = (
            execution.conversation.id
        )

        response.session_version = (
            updated_conversation.version
            if updated_conversation is not None
            else execution.conversation.version
        )

        response.memory = AgentMemoryMetrics(
            history_tokens=(
                execution.memory_context.estimated_tokens
            ),
            retained_turns=(
                execution.memory_context.retained_turns
            ),
            excluded_turns=(
                execution.conversation.version
                - execution.memory_context.retained_turns
            ),
            persisted=(
                updated_conversation is not None
            ),
        )

        return response

    except ConversationNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail="Conversation not found",
        ) from exc

    except ConversationConflictError as exc:

        raise HTTPException(
            status_code=409,
            detail=(
                "Conversation changed during execution. "
                "Retry the request."
            ),
        ) from exc

    except Exception:

        logger.exception(
            "Agent request failed unexpectedly"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to complete agent request",
        )