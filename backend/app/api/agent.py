import logging
import os

import httpx
from openai import APIError, APITimeoutError

from fastapi import APIRouter, HTTPException, Response

from backend.app.agents.agent_factory import create_agent

from backend.app.agents.approval import ApprovalDecision

from backend.app.agents.graph.checkpoint import (
    checkpoint_manager,
)

from backend.app.agents.graph.graph_agent import (
    GraphAgent,
    GraphAgentResult,
)

from backend.app.agents.final_answer_validator import (
    FinalAnswerValidator,
)

from backend.app.agents.memory.context_manager import (
    MemoryContext,
)

from backend.app.agents.state import (
    AgentResult,
    AgentStatus,
)

from backend.app.agents.tools.approval_demo import (
    ApprovalDemoTool,
)

from backend.app.core.config import settings

from backend.app.models.agent import (
    AgentApprovalRequest,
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

from backend.app.repositories.approval_repository import (
    ApprovalBusyError,
    ApprovalNotFoundError,
    approval_repository,
)

from backend.app.services.conversation_service import (
    ConversationExecution,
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


def create_api_agent():

    if settings.AGENT_ENGINE != "langgraph":

        return create_agent()

    agent = create_agent(
        engine="langgraph",
        checkpointer=checkpoint_manager.saver,
    )

    if os.getenv("NEXUSAI_APPROVAL_DEMO", "0") == "1":

        agent.registry.register(
            ApprovalDemoTool()
        )

    return agent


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

    citation_valid = None

    if result.status != AgentStatus.AWAITING_APPROVAL:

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
        approval_request=(
            result.approval_request
            if isinstance(result, GraphAgentResult)
            else None
        ),
    )


async def finalize_execution(
    agent,
    execution: ConversationExecution,
    approval_token: str | None = None,
) -> AgentQueryResponse:

    response = build_agent_response(
        result=execution.result,
        model=agent.llm_service.model,
        provider=agent.llm_service.provider,
    )

    updated_conversation = None

    if response.status == AgentStatus.AWAITING_APPROVAL:

        if (
            response.thread_id is None
            or response.approval_request is None
        ):

            raise RuntimeError(
                "Missing approval execution metadata"
            )

        if approval_token is None:

            approval_token = await approval_repository.create(
                thread_id=response.thread_id,
                session_id=execution.conversation.id,
                session_version=execution.conversation.version,
                memory_context=execution.memory_context,
            )

        response.approval_token = approval_token

    else:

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

    response.session_id = execution.conversation.id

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


@router.post(
    "/query",
    response_model=AgentQueryResponse,
)
async def query_agent(
    request: AgentQueryRequest,
    http_response: Response,
):

    http_response.headers["Cache-Control"] = "no-store"

    try:

        agent = create_api_agent()

        execution = await conversation_service.execute(
            agent=agent,
            question=request.question,
            session_id=request.session_id,
        )

        return await finalize_execution(
            agent=agent,
            execution=execution,
        )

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

    except (
        httpx.TimeoutException,
        APITimeoutError,
        TimeoutError,
    ):
        logger.exception("Agent request timed out")
        raise HTTPException(
            status_code=504,
            detail="Agent request timed out",
        )

    except (httpx.HTTPError, APIError):
        logger.exception("Agent provider request failed")
        raise HTTPException(
            status_code=502,
            detail="Unable to communicate with agent provider",
        )

    except Exception:

        logger.exception(
            "Agent request failed unexpectedly"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to complete agent request",
        )


@router.post(
    "/approval",
    response_model=AgentQueryResponse,
)
async def approve_agent_execution(
    request: AgentApprovalRequest,
    http_response: Response,
):

    http_response.headers["Cache-Control"] = "no-store"

    if settings.AGENT_ENGINE != "langgraph":

        raise HTTPException(
            status_code=409,
            detail="Approval requires the LangGraph engine",
        )

    thread_id = str(request.thread_id)

    token = request.approval_token.get_secret_value()

    try:

        async with approval_repository.lock_execution(
            thread_id=thread_id,
            session_id=request.session_id,
            token=token,
        ) as record:

            snapshot = (
                await conversation_service.repository.load_snapshot(
                    conversation_id=record["session_id"],
                    max_turns=1,
                )
            )

            conversation = snapshot.conversation

            if conversation.version != record["session_version"]:

                raise ConversationConflictError(
                    "Conversation changed while approval was pending"
                )

            agent = create_api_agent()

            if not isinstance(agent, GraphAgent):

                raise RuntimeError(
                    "LangGraph agent required"
                )

            pending = await agent.get_pending_approval(
                thread_id
            )

            if pending is None:

                raise HTTPException(
                    status_code=409,
                    detail="Execution has no pending approval",
                )

            if request.approval_id != pending.approval_id:

                raise HTTPException(
                    status_code=409,
                    detail="Approval ID does not match pending request",
                )

            decision = ApprovalDecision(
                approval_id=request.approval_id,
                action=request.action,
                reason=request.reason,
            )

            result = await agent.resume(
                thread_id=thread_id,
                decision=decision,
            )

            execution = ConversationExecution(
                conversation=conversation,
                result=result,
                memory_context=MemoryContext(
                    **record["memory_context"]
                ),
            )

            response = await finalize_execution(
                agent=agent,
                execution=execution,
                approval_token=token,
            )

            if response.status != AgentStatus.AWAITING_APPROVAL:

                await approval_repository.delete(
                    thread_id
                )

            return response

    except ApprovalNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail="Approval execution not found",
        ) from exc

    except ApprovalBusyError as exc:

        raise HTTPException(
            status_code=409,
            detail="Approval execution is already being resumed",
        ) from exc

    except ConversationNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail="Conversation not found",
        ) from exc

    except ConversationConflictError as exc:

        raise HTTPException(
            status_code=409,
            detail="Conversation changed during execution",
        ) from exc

    except LookupError as exc:

        raise HTTPException(
            status_code=409,
            detail="Execution checkpoint is unavailable",
        ) from exc

    except HTTPException:
        raise
    
    except (
        httpx.TimeoutException,
        APITimeoutError,
        TimeoutError,
    ):
        logger.exception("Agent approval execution timed out")
        raise HTTPException(
            status_code=504,
            detail="Agent approval execution timed out",
        )
        
    except (httpx.HTTPError, APIError):
        logger.exception("Agent approval provider request failed")
        raise HTTPException(
            status_code=502,
            detail="Unable to communicate with agent provider",
        )

    except Exception:

        logger.exception(
            "Approval execution failed unexpectedly"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to resume agent execution",
        )