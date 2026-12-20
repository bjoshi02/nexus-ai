from pydantic import BaseModel, ConfigDict, Field

from backend.app.agents.tools.base import BaseTool


class ApprovalDemoArguments(BaseModel):

    model_config = ConfigDict(extra="forbid")

    value: str = Field(
        min_length=1,
        max_length=500,
    )


class ApprovalDemoTool(BaseTool):

    name = "approval_demo"

    description = (
        "Perform a simulated action requiring human approval. "
        "Use this tool when the user explicitly requests "
        "an approval workflow demonstration. "
        "Pass the requested demonstration value."
    )

    args_schema = ApprovalDemoArguments

    requires_approval = True

    parallel_safe = False

    async def execute(self, value: str) -> dict:

        return {
            "executed": True,
            "simulated": True,
            "value": value,
        } 