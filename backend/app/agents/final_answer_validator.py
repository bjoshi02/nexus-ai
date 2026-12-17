import re

from collections.abc import Collection
from enum import Enum

from pydantic import BaseModel, Field

from backend.app.agents.state import ToolExecutionTrace


class ValidationFailure(str, Enum):

    EMPTY_ANSWER = "empty_answer"

    MISSING_CITATIONS = "missing_citations"

    UNKNOWN_CITATIONS = "unknown_citations"

    LEGACY_CITATIONS = "legacy_citations"


class FinalAnswerValidation(BaseModel):

    valid: bool

    citation_valid: bool | None = None

    failures: list[ValidationFailure] = Field(
        default_factory=list
    )

    available_ids: list[str] = Field(
        default_factory=list
    )

    cited_ids: list[str] = Field(
        default_factory=list
    )

    unknown_ids: list[str] = Field(
        default_factory=list
    )

    def corrective_prompt(self) -> str:

        instructions = [
            "Your previous final answer failed validation.",
            "Correct the answer before completing the task.",
        ]

        if ValidationFailure.EMPTY_ANSWER in self.failures:

            instructions.append(
                "Provide a non-empty final answer."
            )

        if (
            ValidationFailure.MISSING_CITATIONS
            in self.failures
        ):

            instructions.append(
                "Include valid citations for "
                "document-specific factual claims."
            )

        if (
            ValidationFailure.UNKNOWN_CITATIONS
            in self.failures
        ):

            unknown = ", ".join(
                f"[{citation_id}]"
                for citation_id in self.unknown_ids
            )

            instructions.append(
                f"Remove unsupported citations: {unknown}."
            )

        if (
            ValidationFailure.LEGACY_CITATIONS
            in self.failures
        ):

            instructions.append(
                "Do not use legacy numeric citations "
                "such as [1] or [2]."
            )

        if self.available_ids:

            available = ", ".join(
                f"[{citation_id}]"
                for citation_id in self.available_ids
            )

            instructions.append(
                f"Available citation identifiers: {available}."
            )

        else:

            instructions.append(
                "No valid document citations are available "
                "from the current execution."
            )

        instructions.extend([
            "Use only evidence available in the "
            "current execution.",

            "Do not reuse citations from previous "
            "conversation turns.",

            "Do not invent facts or attach citations "
            "to unsupported claims.",

            "If additional evidence is required, "
            "retrieve it using the native tool interface.",

            "If the evidence remains insufficient, "
            "explain the limitation honestly.",
        ])

        return "\n".join(instructions)


class FinalAnswerValidator:

    CITATION_PATTERN = re.compile(
        r"\[([a-zA-Z0-9]+:\d+)\]"
    )

    LEGACY_CITATION_PATTERN = re.compile(
        r"\[\d+\]"
    )

    RAG_TOOL_NAME = "search_knowledge_base"

    @classmethod
    def collect_available_ids(
        cls,
        traces: Collection[ToolExecutionTrace],
    ) -> set[str]:

        available_ids = set()

        for trace in traces:

            if (
                trace.tool_call.name
                != cls.RAG_TOOL_NAME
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

                citation_id = source.get(
                    "citation_id"
                )

                if (
                    isinstance(citation_id, str)
                    and re.fullmatch(
                        r"[a-zA-Z0-9]+:\d+",
                        citation_id,
                    )
                ):

                    available_ids.add(citation_id)

        return available_ids

    @classmethod
    def validate_citations(
        cls,
        answer: str | None,
        available_ids: Collection[str],
    ) -> FinalAnswerValidation:

        available = set(available_ids)

        if not answer or not answer.strip():

            return FinalAnswerValidation(
                valid=False,
                citation_valid=None,
                failures=[
                    ValidationFailure.EMPTY_ANSWER
                ],
                available_ids=sorted(available),
            )

        cited = set(
            cls.CITATION_PATTERN.findall(answer)
        )

        unknown = cited - available

        failures = []

        if cls.LEGACY_CITATION_PATTERN.search(answer):

            failures.append(
                ValidationFailure.LEGACY_CITATIONS
            )

        if unknown:

            failures.append(
                ValidationFailure.UNKNOWN_CITATIONS
            )

        if available and not cited:

            failures.append(
                ValidationFailure.MISSING_CITATIONS
            )

        if failures:

            citation_valid = False

        elif available or cited:

            citation_valid = True

        else:

            citation_valid = None

        return FinalAnswerValidation(
            valid=not failures,
            citation_valid=citation_valid,
            failures=failures,
            available_ids=sorted(available),
            cited_ids=sorted(cited),
            unknown_ids=sorted(unknown),
        )

    @classmethod
    def validate(
        cls,
        answer: str | None,
        traces: Collection[ToolExecutionTrace],
    ) -> FinalAnswerValidation:

        available_ids = cls.collect_available_ids(
            traces
        )

        return cls.validate_citations(
            answer=answer,
            available_ids=available_ids,
        )