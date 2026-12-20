import asyncio
import json
import logging

from pydantic import ValidationError

from backend.app.agents.approval.authorization import (
    is_tool_authorized,
)

from backend.app.agents.models import (
    ToolCall,
    ToolResult,
)

from backend.app.agents.tool_registry import (
    ToolRegistry,
)


logger = logging.getLogger(__name__)


class ToolExecutor:

    def __init__(
        self,
        registry: ToolRegistry,
        timeout: float = 30.0,
    ):

        if timeout <= 0:
            raise ValueError(
                "Timeout must be positive"
            )

        self.registry = registry
        self.timeout = timeout

    async def execute(
        self,
        tool_call: ToolCall,
    ) -> ToolResult:

        try:

            tool = self.registry.get(
                tool_call.name
            )

            if (
                tool.requires_approval
                and not is_tool_authorized(tool_call)
            ):

                logger.warning(
                    "Unauthorized protected tool call | "
                    "Tool: %s | Call ID: %s",
                    tool_call.name,
                    tool_call.id,
                )

                return ToolResult(
                    tool_call_id=tool_call.id,
                    tool_name=tool_call.name,
                    success=False,
                    error="Human approval required",
                )

            arguments = json.loads(
                tool_call.arguments
            )

            if not isinstance(arguments, dict):

                raise ValueError(
                    "Tool arguments must be a JSON object"
                )

            validated = tool.validate_arguments(
                arguments
            )

            output = await asyncio.wait_for(
                tool.execute(
                    **validated.model_dump()
                ),
                timeout=self.timeout,
            )

            json.dumps(output, allow_nan=False)

            logger.info(
                "Tool executed successfully | Tool: %s",
                tool_call.name,
            )

            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                success=True,
                output=output,
            )

        except KeyError:

            error = "Unknown tool"

        except json.JSONDecodeError:

            error = "Invalid JSON arguments"

        except ValidationError:

            error = "Tool argument validation failed"

        except TimeoutError:

            error = "Tool execution timed out"

        except ValueError as exc:

            error = str(exc)

        except Exception:

            logger.exception(
                "Unexpected tool execution failure | "
                "Tool: %s",
                tool_call.name,
            )

            error = "Internal tool execution error"

        logger.warning(
            "Tool execution failed | Tool: %s | Error: %s",
            tool_call.name,
            error,
        )

        return ToolResult(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            success=False,
            error=error,
        )