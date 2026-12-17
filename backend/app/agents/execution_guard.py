import json
import math
import re
from typing import Protocol

from backend.app.agents.models import ToolCall
from backend.app.agents.state import AgentState


class ExecutionGuard(Protocol):

    def validate(
        self,
        tool_call: ToolCall,
        state: AgentState,
    ) -> str | None:
        ...


class DocumentCalculationGuard:

    YEAR_PATTERN = re.compile(
        r"\b(?:19|20)\d{2}\b"
    )

    ENTITLEMENT_PATTERN = re.compile(
        r"annual leave entitlement\s+is\s+"
        r"(\d+(?:\.\d+)?)\s+(?:paid\s+)?days",
        re.IGNORECASE,
    )

    EFFECTIVE_YEAR_PATTERN = re.compile(
        r"(?:effective\s+in|effective\s+year\s+is)"
        r"\s+((?:19|20)\d{2})",
        re.IGNORECASE,
    )

    CONTEXTUAL_REFERENCE_PATTERN = re.compile(
        r"\b(?:it|that|them|those|these|their|"
        r"previous|earlier|above|both|between|"
        r"former|latter)\b",
        re.IGNORECASE,
    )

    def _resolve_question(
        self,
        state: AgentState,
    ) -> str:

        question = state.question.lower()

        if "annual leave" in question:
            return question

        if not self.CONTEXTUAL_REFERENCE_PATTERN.search(
            question
        ):
            return question

        for message in reversed(
            state.conversation_history
        ):

            if message["role"] != "user":
                continue

            previous_question = (
                message["content"].lower()
            )

            if "annual leave" in previous_question:

                return (
                    previous_question
                    + "\n"
                    + question
                )

            # Do not search arbitrarily far into
            # unrelated conversation topics.
            break

        return question

    def validate(
        self,
        tool_call: ToolCall,
        state: AgentState,
    ) -> str | None:

        if tool_call.name != "calculator":
            return None

        question = self._resolve_question(state)

        years = sorted(set(
            self.YEAR_PATTERN.findall(question)
        ))

        if (
            "annual leave" not in question
            or len(years) != 2
        ):
            return None

        try:

            arguments = json.loads(
                tool_call.arguments
            )

        except json.JSONDecodeError:
            return None

        if not isinstance(arguments, dict):
            return None

        if arguments.get("operation") != (
            "percentage_change"
        ):
            return None

        evidence = self._collect_evidence(state)

        missing_years = [
            year
            for year in years
            if len(evidence.get(year, set())) != 1
        ]

        if missing_years:

            return (
                "Calculation rejected: missing or "
                "ambiguous annual leave evidence for "
                + ", ".join(missing_years)
                + ". Retrieve each missing policy "
                "using a focused knowledge base "
                "question before calculating. "
                "Never substitute zero for an "
                "unknown entitlement."
            )

        original_value = next(
            iter(evidence[years[0]])
        )

        new_value = next(
            iter(evidence[years[1]])
        )

        try:

            a = float(arguments["a"])
            b = float(arguments["b"])

        except (
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
        ):
            return None

        if not (
            math.isclose(
                a,
                original_value,
                rel_tol=0,
                abs_tol=1e-9,
            )
            and math.isclose(
                b,
                new_value,
                rel_tol=0,
                abs_tol=1e-9,
            )
        ):

            return (
                "Calculation rejected: arguments "
                "do not match retrieved policy "
                "evidence. "
                f"Use a={original_value} "
                f"for {years[0]} and "
                f"b={new_value} "
                f"for {years[1]}."
            )

        return None

    def _collect_evidence(
        self,
        state: AgentState,
    ) -> dict[str, set[float]]:

        evidence: dict[str, set[float]] = {}

        for trace in state.traces:

            if trace.iteration >= state.iterations:
                continue

            if trace.tool_call.name != (
                "search_knowledge_base"
            ):
                continue

            if not trace.tool_result.success:
                continue

            output = trace.tool_result.output

            if not isinstance(output, dict):
                continue

            if output.get("status") != "answered":
                continue

            sources = output.get("sources", [])

            if not isinstance(sources, list):
                continue

            for source in sources:

                if not isinstance(source, dict):
                    continue

                content = source.get("content")

                if not isinstance(content, str):
                    continue

                years = set(
                    self.EFFECTIVE_YEAR_PATTERN.findall(
                        content
                    )
                )

                values = set(
                    self.ENTITLEMENT_PATTERN.findall(
                        content
                    )
                )

                if len(years) != 1:
                    continue

                if not values:
                    continue

                year = next(iter(years))

                evidence.setdefault(
                    year,
                    set(),
                ).update(
                    float(value)
                    for value in values
                )

        return evidence