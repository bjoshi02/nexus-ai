import math
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
)

from backend.app.agents.tools.base import BaseTool


class CalculatorArguments(BaseModel):

    model_config = ConfigDict(extra="forbid")

    operation: Literal[
        "add",
        "subtract",
        "multiply",
        "divide",
        "power",
        "percentage_change",
        "percentage_of",
    ] = Field(
        description=(
            "Mathematical operation. "
            "Use percentage_of for X percent of a value. "
            "Use percentage_change only for change "
            "from an original value to a new value."
        )
    )

    a: FiniteFloat = Field(
        description=(
            "First operand. For percentage_of, "
            "this is the base value. For "
            "percentage_change, this is the original value."
        )
    )

    b: FiniteFloat = Field(
        description=(
            "Second operand. For percentage_of, "
            "this is the percentage, such as 15 for 15%. "
            "For percentage_change, this is the new value."
        )
    )


class CalculatorTool(BaseTool):

    name = "calculator"

    parallel_safe = True

    description = (
        "Perform accurate mathematical calculations. "
        "Supports add, subtract, multiply, divide, "
        "power, percentage_change and percentage_of. "
        "Each call performs exactly one operation. "
        "For dependent calculations, execute one "
        "operation and wait for its result before "
        "calling the next operation. "
        "For percentage_of, a is the base value "
        "and b is the percentage. "
        "Example: 15 percent of 160 uses "
        "percentage_of with a=160 and b=15. "
        "For percentage_change, a is the original "
        "value and b is the new value. "
        "Example: increase from 24 to 30 uses "
        "percentage_change with a=24 and b=30."
    )

    args_schema = CalculatorArguments

    async def execute(
        self,
        operation: str,
        a: float,
        b: float,
    ) -> dict:

        if operation == "add":
            result = a + b

        elif operation == "subtract":
            result = a - b

        elif operation == "multiply":
            result = a * b

        elif operation == "divide":

            if b == 0:
                raise ValueError(
                    "Division by zero is not allowed"
                )

            result = a / b

        elif operation == "power":

            if abs(b) > 100:
                raise ValueError(
                    "Exponent exceeds allowed limit"
                )

            result = a ** b

        elif operation == "percentage_change":

            if a == 0:
                raise ValueError(
                    "Original value cannot be zero"
                )

            result = ((b - a) / a) * 100

        elif operation == "percentage_of":

            result = a * (b / 100)

        else:
            raise ValueError(
                f"Unsupported operation: {operation}"
            )

        if isinstance(result, complex):
            raise ValueError(
                "Complex results are not supported"
            )

        if not math.isfinite(result):
            raise ValueError(
                "Calculation produced a non-finite result"
            )

        return {
            "operation": operation,
            "a": a,
            "b": b,
            "result": result,
        }