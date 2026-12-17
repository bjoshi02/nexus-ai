import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, FiniteFloat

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
    ]

    a: FiniteFloat
    b: FiniteFloat


class CalculatorTool(BaseTool):

    name = "calculator"

    description = (
        "Perform accurate mathematical calculations. "
        "Supports addition, subtraction, multiplication, "
        "division, exponentiation and percentage change. "
        "For percentage_change, a is the original value "
        "and b is the new value."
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