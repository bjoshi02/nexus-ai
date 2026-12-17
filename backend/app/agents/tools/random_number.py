import secrets

from pydantic import BaseModel, ConfigDict, Field

from backend.app.agents.tools.base import BaseTool


class RandomNumberArguments(BaseModel):

    model_config = ConfigDict(extra="forbid")

    minimum: int = Field(
        description="Inclusive lower bound",
        ge=-1_000_000_000,
        le=1_000_000_000,
    )

    maximum: int = Field(
        description="Inclusive upper bound",
        ge=-1_000_000_000,
        le=1_000_000_000,
    )


class RandomNumberTool(BaseTool):

    name = "random_number"

    description = (
        "Generate an unpredictable random integer "
        "between the specified minimum and maximum, "
        "inclusive. "
        "The result cannot be known before execution. "
        "Always wait for the actual tool result before "
        "performing any calculation that depends on it. "
        "Never guess or invent the generated number."
    )

    args_schema = RandomNumberArguments

    async def execute(
        self,
        minimum: int,
        maximum: int,
    ) -> dict:

        if minimum > maximum:

            raise ValueError(
                "Minimum cannot exceed maximum"
            )

        result = (
            minimum
            + secrets.randbelow(
                maximum - minimum + 1
            )
        )

        return {
            "minimum": minimum,
            "maximum": maximum,
            "result": result,
        }