import re

from dataclasses import dataclass
from collections.abc import Iterable


@dataclass(frozen=True)
class CitationValidationResult:

    cited_ids: tuple[int, ...]

    valid_ids: tuple[int, ...]

    invalid_ids: tuple[int, ...]

    available_ids: tuple[int, ...]

    missing_citations: bool

    citation_validity: float | None

    is_valid: bool


class CitationValidator:

    CITATION_PATTERN = re.compile(
        r"\[(\d+(?:\s*,\s*\d+)*)\]"
    )

    def extract_citations(
        self,
        answer: str,
    ) -> list[int]:

        citations = []

        for match in self.CITATION_PATTERN.finditer(
            answer
        ):

            values = match.group(1).split(",")

            citations.extend(
                int(value.strip())
                for value in values
            )

        return citations

    def validate(
        self,
        answer: str,
        available_ids: Iterable[int],
        require_citations: bool = True,
    ) -> CitationValidationResult:

        available = set(available_ids)

        citations = self.extract_citations(
            answer
        )

        valid = [
            citation
            for citation in citations
            if citation in available
        ]

        invalid = [
            citation
            for citation in citations
            if citation not in available
        ]

        missing_citations = (
            require_citations
            and not citations
        )

        citation_validity = (
            len(valid) / len(citations)
            if citations
            else None
        )

        is_valid = (
            bool(answer.strip())
            and not invalid
            and not missing_citations
        )

        return CitationValidationResult(
            cited_ids=tuple(citations),
            valid_ids=tuple(valid),
            invalid_ids=tuple(invalid),
            available_ids=tuple(sorted(available)),
            missing_citations=missing_citations,
            citation_validity=citation_validity,
            is_valid=is_valid,
        )


citation_validator = CitationValidator()