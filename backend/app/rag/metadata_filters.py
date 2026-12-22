from datetime import date

from pydantic import BaseModel, ConfigDict, model_validator

from backend.app.models.document import DocumentChunk


class MetadataFilters(BaseModel):

    model_config = ConfigDict(frozen=True)

    source: str | None = None
    file_id: str | None = None
    page_number: int | None = None

    document_family: str | None = None

    effective_on: date | None = None

    period_start: date | None = None
    period_end: date | None = None

    include_non_temporal: bool = False

    @model_validator(mode="after")
    def validate_temporal_filters(self):

        has_start = self.period_start is not None
        has_end = self.period_end is not None

        if has_start != has_end:
            raise ValueError(
                "Both period_start and period_end "
                "must be provided"
            )

        if has_start and has_end:

            if self.period_end <= self.period_start:
                raise ValueError(
                    "period_end must be after period_start"
                )

        if self.effective_on is not None and has_start:
            raise ValueError(
                "Cannot combine effective_on "
                "with a date range"
            )

        return self

    @property
    def has_temporal_filter(self) -> bool:

        return (
            self.effective_on is not None
            or self.period_start is not None
        )

    @property
    def has_filters(self) -> bool:

        return (
            self.source is not None
            or self.file_id is not None
            or self.page_number is not None
            or self.document_family is not None
            or self.has_temporal_filter
        )

    def matches(self, chunk: DocumentChunk) -> bool:

        if (
            self.source is not None
            and chunk.source != self.source
        ):
            return False

        if (
            self.file_id is not None
            and chunk.file_id != self.file_id
        ):
            return False

        if (
            self.page_number is not None
            and chunk.page_number != self.page_number
        ):
            return False

        if (
            self.document_family is not None
            and chunk.document_family != self.document_family
        ):
            return False

        if not self.has_temporal_filter:
            return True

        if not chunk.is_temporal:
            return self.include_non_temporal

        if self.effective_on is not None:
            return chunk.is_effective_on(
                self.effective_on
            )

        return chunk.overlaps_period(
            self.period_start,
            self.period_end,
        )

    def to_sql(
        self,
        chunk_alias: str = "dc",
        document_alias: str = "d",
    ) -> tuple[list[str], list]:

        conditions = []
        params = []

        for field in (
            "source",
            "file_id",
            "page_number",
        ):

            value = getattr(self, field)

            if value is not None:

                conditions.append(
                    f"{chunk_alias}.{field} = %s"
                )

                params.append(value)

        if self.document_family is not None:

            conditions.append(
                f"{document_alias}.document_family = %s"
            )

            params.append(self.document_family)

        temporal_condition = None

        if self.effective_on is not None:

            temporal_condition = (
                f"({document_alias}.effective_from <= %s "
                f"AND ({document_alias}.effective_to IS NULL "
                f"OR {document_alias}.effective_to > %s))"
            )

            params.extend([
                self.effective_on,
                self.effective_on,
            ])

        elif self.period_start is not None:

            temporal_condition = (
                f"({document_alias}.effective_from < %s "
                f"AND ({document_alias}.effective_to IS NULL "
                f"OR {document_alias}.effective_to > %s))"
            )

            params.extend([
                self.period_end,
                self.period_start,
            ])

        if temporal_condition is not None:

            if self.include_non_temporal:

                temporal_condition = (
                    f"({temporal_condition} OR "
                    f"{document_alias}.effective_from IS NULL)"
                )

            conditions.append(temporal_condition)

        return conditions, params