from datetime import date


def format_context_block(
    reference_id: int,
    source: str,
    page_number: int | None,
    content: str,
    *,
    document_family: str | None = None,
    version: str | None = None,
    effective_from: date | None = None,
    effective_to: date | None = None,
) -> str:
    lines = [
        f"[{reference_id}]",
        f"Source: {source}",
        f"Page: {page_number}",
    ]
    if document_family is not None:
        lines.append(f"Document family: {document_family}")
    if version is not None:
        lines.append(f"Version: {version}")
    if effective_from is not None:
        lines.append(f"Effective from: {effective_from.isoformat()}")
        lines.append(
            "Effective to (exclusive): "
            + (effective_to.isoformat() if effective_to else "open-ended")
        )
    lines.extend(["Content:", content])
    return "\n".join(lines)
