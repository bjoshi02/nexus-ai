import logging
import re

from fastapi import APIRouter, HTTPException

from backend.app.agents.agent_factory import create_agent

from backend.app.agents.state import AgentResult

from backend.app.models.agent import (
    AgentQueryRequest,
    AgentQueryResponse,
    AgentSourceReference,
    AgentToolTrace,
)

from backend.app.services.llm_service import llm_service


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/api/v1/agent",
    tags=["Agent"],
)


CITATION_PATTERN = re.compile(
    r"\[([a-zA-Z0-9]+:\d+)\]"
)

LEGACY_CITATION_PATTERN = re.compile(
    r"\[\d+\]"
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

    if not answer:
        return None

    cited_ids = set(
        CITATION_PATTERN.findall(answer)
    )

    available_ids = {
        source.citation_id
        for source in sources
    }

    if LEGACY_CITATION_PATTERN.search(answer):
        return False

    if not cited_ids.issubset(available_ids):
        return False

    if sources and not cited_ids:
        return False

    if not sources and not cited_ids:
        return None

    return True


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
        duration_ms=result.duration_ms,
        llm_duration_ms=result.llm_duration_ms,
        tool_duration_ms=result.tool_duration_ms,
        model=model,
        provider=provider,
        citation_valid=citation_valid,
        error=result.error,
    )


@router.post(
    "/query",
    response_model=AgentQueryResponse,
)
async def query_agent(
    request: AgentQueryRequest,
):

    try:

        agent = create_agent()

        result = await agent.run(
            request.question
        )

        response = build_agent_response(
            result=result,
            model=llm_service.model,
            provider=llm_service.provider,
        )

        if response.citation_valid is False:

            logger.warning(
                "Agent citation validation failed"
            )

        return response

    except Exception:

        logger.exception(
            "Agent request failed unexpectedly"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to complete agent request",
        )