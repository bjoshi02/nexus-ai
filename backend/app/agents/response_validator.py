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

    PSEUDO_TOOLS = frozenset({
        "text_response",
        "final_response",
        "final_answer",
        "respond_to_user",
    })

    @classmethod
    def contains_simulated_tool_call(
        cls,
        content: str,
        registered_tools: Collection[str],
    ) -> bool:

        if not content:
            return False

        registered_names = {
            name.lower()
            for name in registered_tools
        }

        recognized_names = (
            registered_names | cls.PSEUDO_TOOLS
        )

        mentioned_tools = {
            match.lower()
            for match in cls.TOOL_CALL_PATTERN.findall(
                content
            )
        }

        has_tool_name = bool(
            mentioned_tools & recognized_names
        )

        has_arguments = bool(
            cls.ARGUMENT_PATTERN.search(content)
        )

        return has_tool_name and has_arguments