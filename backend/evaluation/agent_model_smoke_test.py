
import asyncio

from backend.app.agents.graph.graph_agent import GraphAgent
from backend.app.agents.state import AgentConfig
from backend.app.agents.tool_registry import ToolRegistry
from backend.app.agents.tools.calculator import CalculatorTool

from backend.app.services.llm_service import (
    llm_service,
    agent_llm_service,
)


async def main():

    print("=" * 80)
    print("NEXUSAI AGENT MODEL SMOKE TEST")
    print("=" * 80)

    print(f"RAG model: {llm_service.model}")
    print(f"Agent model: {agent_llm_service.model}")
    print(
        f"Agent token budget: "
        f"{agent_llm_service.max_tokens}"
    )

    registry = ToolRegistry()
    registry.register(CalculatorTool())

    agent = GraphAgent(
        llm_service=agent_llm_service,
        registry=registry,
        config=AgentConfig(
            max_iterations=8,
            max_tool_calls=10,
            max_correction_retries=3,
            max_consecutive_correction_retries=2,
            temperature=0.0,
        ),
    )

    questions = [
        "Hello! What can you do?",
        "Calculate 25 multiplied by 16.",
        "Calculate 15 percent of 240.",
        "Calculate the percentage increase from 20 to 25.",
        (
            "Multiply 12 by 8, then calculate "
            "25 percent of that result."
        ),
    ]

    for question in questions:

        print("\n" + "-" * 80)
        print(f"Question: {question}")

        result = await agent.run(question)

        print(f"Status: {result.status.value}")
        print(f"Answer: {result.answer}")
        print(f"Iterations: {result.iterations}")
        print(f"Tool calls: {result.total_tool_calls}")
        print(f"Corrections: {result.correction_retries}")
        print(f"Duration: {result.duration_ms:.2f} ms")
        print(f"Error: {result.error}")

        for trace in result.traces:
            print(
                f"  Tool: {trace.tool_call.name}"
            )
            print(
                f"  Arguments: "
                f"{trace.tool_call.arguments}"
            )
            print(
                f"  Success: "
                f"{trace.tool_result.success}"
            )
            print(
                f"  Output: "
                f"{trace.tool_result.output}"
            )

        print(
            "Reliability:",
            result.reliability.model_dump(),
        )


if __name__ == "__main__":
    asyncio.run(main())
