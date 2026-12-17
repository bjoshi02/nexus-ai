import asyncio

from backend.app.agents.tool_registry import (
    ToolRegistry,
)
from backend.app.agents.tool_executor import (
    ToolExecutor,
)
from backend.app.agents.tools.calculator import (
    CalculatorTool,
)
from backend.app.services.llm_service import (
    llm_service,
)


async def main():

    registry = ToolRegistry()
    registry.register(CalculatorTool())

    executor = ToolExecutor(registry)

    messages = [
        {
            "role": "system",
            "content": (
                "You are NexusAI, an intelligent assistant. "
                "Always use the calculator tool for "
                "mathematical calculations. "
                "Use tool results to produce your answer."
            ),
        },
        {
            "role": "user",
            "content": (
                "Calculate the percentage increase "
                "from 24 annual leaves to 30 annual leaves."
            ),
        },
    ]

    print("=" * 70)
    print("NEXUSAI NATIVE TOOL CALLING DEMO")
    print("=" * 70)

    print(f"Provider: {llm_service.provider}")
    print(f"Model: {llm_service.model}")

    print("\nAvailable tools:")
    print(registry.list_tools())

    response = await llm_service.generate_with_tools(
        messages=messages,
        tools=registry.get_schemas(),
    )

    print("\nInitial LLM response:")
    print(response.model_dump_json(indent=2))

    if not response.has_tool_calls:
        raise RuntimeError(
            "Expected a tool call, but the model "
            "returned a direct answer"
        )

    messages.append(response.to_message())

    for tool_call in response.tool_calls:

        print("\nExecuting tool:")
        print(tool_call.model_dump_json(indent=2))

        result = await executor.execute(tool_call)

        print("\nTool result:")
        print(result.model_dump_json(indent=2))

        if not result.success:
            raise RuntimeError(
                f"Tool execution failed: {result.error}"
            )

        messages.append(result.to_message())

    final_response = (
        await llm_service.generate_with_tools(
            messages=messages,
            tools=[],
        )
    )

    if final_response.has_tool_calls:
        raise RuntimeError(
            "Unexpected additional tool call"
        )

    print("\nFinal answer:")
    print(final_response.content)

    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())