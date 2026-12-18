import json
import re
from dataclasses import dataclass

from backend.app.agents.state import AgentState


@dataclass(frozen=True)
class ToolExecutionValidation:

    valid: bool

    reason: str | None = None

    def corrective_prompt(self) -> str:

        return (
            "Your previous final answer failed "
            "tool execution validation.\n"
            f"{self.reason}\n"
            "Continue the original task using the "
            "native tool-calling interface.\n"
            "Do not perform the required calculation "
            "yourself or claim that a tool executed "
            "without an actual successful result.\n"
            "Use only established input values. "
            "Never guess missing document facts."
        )


class ToolExecutionValidator:

    CALCULATOR_PATTERN = re.compile(
        r"\b(?:use|using|invoke|call|execute|run|with)"
        r"\s+(?:the\s+)?calculator\b",
        re.IGNORECASE,
    )

    OPERATION_PATTERN = re.compile(
        r"\b("
        r"percentage_change|percentage_of|"
        r"multiply|divide|subtract|add|power"
        r")\b",
        re.IGNORECASE,
    )

    NEGATED_PATTERN = re.compile(
        r"\b(?:do not|don't|never|without|avoid)"
        r"\s+(?:use|using|invoke|invoking|"
        r"call|calling)?\s*(?:the\s+)?calculator\b",
        re.IGNORECASE,
    )

    @classmethod
    def validate(
        cls,
        state: AgentState,
    ) -> ToolExecutionValidation:

        question = state.question

        if cls.NEGATED_PATTERN.search(question):

            return ToolExecutionValidation(
                valid=True
            )

        if not cls.CALCULATOR_PATTERN.search(question):

            return ToolExecutionValidation(
                valid=True
            )

        required_operations = {
            operation.lower()
            for operation in
            cls.OPERATION_PATTERN.findall(question)
        }

        successful_operations = set()

        calculator_succeeded = False

        for trace in state.traces:

            if trace.tool_call.name != "calculator":
                continue

            if not trace.tool_result.success:
                continue

            calculator_succeeded = True

            try:

                arguments = json.loads(
                    trace.tool_call.arguments
                )

            except (
                json.JSONDecodeError,
                TypeError,
            ):
                continue

            if not isinstance(arguments, dict):
                continue

            operation = arguments.get("operation")

            if isinstance(operation, str):

                successful_operations.add(
                    operation.lower()
                )

        if not calculator_succeeded:

            return ToolExecutionValidation(
                valid=False,
                reason=(
                    "The user explicitly requested "
                    "calculator execution, but no "
                    "successful calculator call exists "
                    "in the current execution traces."
                ),
            )

        missing_operations = (
            required_operations
            - successful_operations
        )

        if missing_operations:

            return ToolExecutionValidation(
                valid=False,
                reason=(
                    "Required calculator operations "
                    "have not executed successfully: "
                    + ", ".join(
                        sorted(missing_operations)
                    )
                ),
            )

        return ToolExecutionValidation(
            valid=True
        )