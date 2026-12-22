import re

from collections.abc import Mapping, Sequence
from datetime import date

from backend.app.rag.metadata_filters import MetadataFilters


class TemporalQueryResolver:

    YEAR_PATTERN = re.compile(
        r"(?<!\d)(?:19|20)\d{2}(?!\d)"
    )

    ISO_DATE_PATTERN = re.compile(
        r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b"
    )

    MONTHS = {
        "jan": 1,
        "feb": 2,
        "mar": 3,
        "apr": 4,
        "may": 5,
        "jun": 6,
        "jul": 7,
        "aug": 8,
        "sep": 9,
        "oct": 10,
        "nov": 11,
        "dec": 12,
    }

    MONTH_PATTERN = (
        r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|"
        r"Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
        r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|"
        r"Nov(?:ember)?|Dec(?:ember)?"
    )

    MONTH_FIRST_PATTERN = re.compile(
        rf"\b(?P<month>{MONTH_PATTERN})\s+"
        r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"
        r",?\s+(?P<year>(?:19|20)\d{2})\b",
        re.IGNORECASE,
    )

    DAY_FIRST_PATTERN = re.compile(
        r"\b(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+"
        rf"(?P<month>{MONTH_PATTERN})\s+"
        r"(?P<year>(?:19|20)\d{2})\b",
        re.IGNORECASE,
    )

    MONTH_YEAR_PATTERN = re.compile(
        rf"\b(?P<month>{MONTH_PATTERN})\s+"
        r"(?P<year>(?:19|20)\d{2})\b",
        re.IGNORECASE,
    )

    RELATIVE_YEAR_PATTERN = re.compile(
        r"\b(this|last|previous|next)\s+year\b",
        re.IGNORECASE,
    )

    YEAR_RANGE_PATTERN = re.compile(
        r"\b(?:19|20)\d{2}\s*"
        r"(?:–|—|-|to|through)\s*"
        r"(?:19|20)\d{2}\b",
        re.IGNORECASE,
    )

    def __init__(
        self,
        family_aliases: Mapping[str, Sequence[str]],
        max_targets: int = 4,
    ):

        if max_targets <= 0:
            raise ValueError(
                "max_targets must be positive"
            )

        self.max_targets = max_targets

        self.family_patterns = {
            family: tuple(
                re.compile(
                    rf"(?<!\w){re.escape(alias.strip())}(?!\w)",
                    re.IGNORECASE,
                )
                for alias in aliases
                if alias.strip()
            )
            for family, aliases in family_aliases.items()
        }

    def _resolve_family(
        self,
        query: str,
    ) -> str | None:

        families = [
            family
            for family, patterns
            in self.family_patterns.items()
            if any(
                pattern.search(query)
                for pattern in patterns
            )
        ]

        if len(families) > 1:
            raise ValueError(
                "Query matches multiple temporal "
                "document families"
            )

        return families[0] if families else None

    @staticmethod
    def _year_filter(
        family: str,
        year: int,
    ) -> MetadataFilters:

        return MetadataFilters(
            document_family=family,
            period_start=date(year, 1, 1),
            period_end=date(year + 1, 1, 1),
        )

    @staticmethod
    def _month_filter(
        family: str,
        year: int,
        month: int,
    ) -> MetadataFilters:

        end_year = year + (month == 12)
        end_month = 1 if month == 12 else month + 1

        return MetadataFilters(
            document_family=family,
            period_start=date(year, month, 1),
            period_end=date(end_year, end_month, 1),
        )

    def resolve(
        self,
        query: str,
        today: date | None = None,
    ) -> tuple[MetadataFilters, ...]:

        query = query.strip()

        if not query:
            return ()

        family = self._resolve_family(query)

        if family is None:
            return ()

        today = today or date.today()

        if self.YEAR_RANGE_PATTERN.search(query):
            raise ValueError(
                "Continuous year ranges are not "
                "supported yet"
            )

        remaining = query

        targets: list[
            tuple[int, MetadataFilters]
        ] = []

        def consume(pattern, builder):

            nonlocal remaining

            matches = list(
                pattern.finditer(remaining)
            )

            characters = list(remaining)

            for match in matches:

                targets.append(
                    (match.start(), builder(match))
                )

                characters[
                    match.start():match.end()
                ] = " " * (
                    match.end() - match.start()
                )

            remaining = "".join(characters)

        # Resolve complete dates before standalone years.

        consume(
            self.ISO_DATE_PATTERN,
            lambda match: MetadataFilters(
                document_family=family,
                effective_on=date.fromisoformat(
                    match.group()
                ),
            ),
        )

        def build_named_date(match):

            month = self.MONTHS[
                match.group("month")[:3].lower()
            ]

            return MetadataFilters(
                document_family=family,
                effective_on=date(
                    int(match.group("year")),
                    month,
                    int(match.group("day")),
                ),
            )

        consume(
            self.MONTH_FIRST_PATTERN,
            build_named_date,
        )

        consume(
            self.DAY_FIRST_PATTERN,
            build_named_date,
        )

        # Resolve month-level periods.

        consume(
            self.MONTH_YEAR_PATTERN,
            lambda match: self._month_filter(
                family,
                int(match.group("year")),
                self.MONTHS[
                    match.group("month")[:3].lower()
                ],
            ),
        )

        # Resolve standalone years.

        consume(
            self.YEAR_PATTERN,
            lambda match: self._year_filter(
                family,
                int(match.group()),
            ),
        )

        # Resolve relative year references.

        offsets = {
            "this": 0,
            "last": -1,
            "previous": -1,
            "next": 1,
        }

        consume(
            self.RELATIVE_YEAR_PATTERN,
            lambda match: self._year_filter(
                family,
                today.year + offsets[
                    match.group(1).lower()
                ],
            ),
        )

        if not targets:

            return (
                MetadataFilters(
                    document_family=family,
                    effective_on=today,
                ),
            )

        # Preserve target order and remove duplicates.

        unique = []

        for _, filters in sorted(
            targets,
            key=lambda item: item[0],
        ):

            if filters not in unique:
                unique.append(filters)

        if len(unique) > self.max_targets:
            raise ValueError(
                "Too many temporal comparison targets"
            )

        return tuple(unique)