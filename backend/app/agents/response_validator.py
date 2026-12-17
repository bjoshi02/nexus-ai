import re
from collections.abc import Collection


class AgentResponseValidator:

    TOOL_CALL_PATTERN = re.compile(
        r'"(?:name|tool|tool_name)"\s*:\s*"([^"]+)"',
        re.IGNORECASE,
    )

    ARGUMENT_PATTERN = re.compile(
        r'"(?:arguments|parameters)"\s*:',
        re.IGNORECASE,
    )

    @classmethod
    def contains_simulated_tool_call(
        cls,
        content: str,
        registered_tools: Collection[str],
    ) -> bool:

        if not content or not registered_tools:
            return False

        registered_names = {
            name.lower()
            for name in registered_tools
        }

        mentioned_tools = {
            match.lower()
            for match in cls.TOOL_CALL_PATTERN.findall(
                content
            )
        }

        has_registered_tool = bool(
            mentioned_tools & registered_names
        )

        has_arguments = bool(
            cls.ARGUMENT_PATTERN.search(content)
        )

        return (
            has_registered_tool
            and has_arguments
        )