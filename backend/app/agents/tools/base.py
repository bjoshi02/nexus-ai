from abc import ABC, abstractmethod
from typing import Any, ClassVar

from pydantic import BaseModel


class BaseTool(ABC):

    name: ClassVar[str]

    description: ClassVar[str]

    args_schema: ClassVar[type[BaseModel]]

    parallel_safe: ClassVar[bool] = False

    requires_approval: ClassVar[bool] = False

    def get_schema(self) -> dict[str, Any]:

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": (
                    self.args_schema.model_json_schema()
                ),
            },
        }

    def validate_arguments(
        self,
        arguments: dict[str, Any],
    ) -> BaseModel:

        return self.args_schema.model_validate(
            arguments
        )

    @abstractmethod
    async def execute(
        self,
        **kwargs: Any,
    ) -> Any:

        raise NotImplementedError