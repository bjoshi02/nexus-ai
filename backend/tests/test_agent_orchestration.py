
import json

from unittest.mock import AsyncMock, Mock

import pytest

from backend.app.agents.agent import Agent

from backend.app.agents.agent_factory import (
    create_agent,
)

from backend.app.agents.graph.graph_agent import (
    GraphAgent,
)

from backend.app.agents.models import (
    AgentLLMResponse,
    ToolCall,
)

from backend.app.agents.state import AgentStatus

from backend.app.agents.tool_registry import (
    ToolRegistry,
)

from backend.app.agents.tools.calculator import (
    CalculatorTool,
)

from backend.app.core.config import settings


def test_custom_factory():

    agent = create_agent(
        pipeline=Mock(),
        model_service=Mock(),
        engine="custom",
    )

    assert type(agent) is Agent


def test_langgraph_factory():

    agent = create_agent(
        pipeline=Mock(),
        model_service=Mock(),
        engine="langgraph",
    )

    assert isinstance(agent, GraphAgent)


def test_invalid_engine():

    with pytest.raises(
        ValueError,
        match="Unsupported agent engine",
    ):

        create_agent(
            pipeline=Mock(),
            model_service=Mock(),
            engine="invalid",
        )


def test_environment_engine_selection(monkeypatch):

    monkeypatch.setattr(
        settings,
        "AGENT_ENGINE",
        "langgraph",
    )

    agent = create_agent(
        pipeline=Mock(),
        model_service=Mock(),
    )

    assert isinstance(agent, GraphAgent)


def test_explicit_engine_overrides_settings(monkeypatch):

    monkeypatch.setattr(
        settings,
        "AGENT_ENGINE",
        "langgraph",
    )

    agent = create_agent(
        pipeline=Mock(),
        model_service=Mock(),
        engine="custom",
    )

    assert type(agent) is Agent


def test_factory_preserves_guard_and_tools():

    agent = create_agent(
        pipeline=Mock(),
        model_service=Mock(),
        engine="langgraph",
    )

    assert agent.execution_guard is not None

    assert set(agent.registry.list_tools()) == {
        "calculator",
        "search_knowledge_base",
    }

    assert not agent.config.enable_parallel_tools


@pytest.mark.asyncio
async def test_graph_preserves_state_on_node_failure(
    monkeypatch,
):

    registry = ToolRegistry()

    registry.register(
        CalculatorTool()
    )

    llm = AsyncMock()

    llm.generate_with_tools.side_effect = [
        AgentLLMResponse(
            tool_calls=[
                ToolCall(
                    id="calc_1",
                    name="calculator",
                    arguments=json.dumps({
                        "operation": "multiply",
                        "a": 5,
                        "b": 8,
                    }),
                )
            ],
            finish_reason="tool_calls",
        ),
        AgentLLMResponse(
            content="The result is 40.",
            finish_reason="stop",
        ),
    ]

    agent = GraphAgent(
        llm_service=llm,
        registry=registry,
    )

    def fail_validation(graph_state):

        raise RuntimeError(
            "Unexpected graph node failure"
        )

    monkeypatch.setattr(
        agent.nodes,
        "validate_answer",
        fail_validation,
    )

    # Recompile to register the replacement node.
    agent.graph = agent._build_graph()

    result = await agent.run(
        "Calculate 5 multiplied by 8"
    )

    assert result.status == AgentStatus.FAILED

    assert result.answer is None

    assert result.iterations == 2

    assert result.total_tool_calls == 1

    assert len(result.traces) == 1

    assert result.traces[0].tool_result.success

    assert (
        result.traces[0].tool_result.output["result"]
        == 40
    )

    assert result.tool_wall_duration_ms > 0

    assert result.error is not None
