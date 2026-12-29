import re

from typing import TYPE_CHECKING
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from backend.app.agents.tools.base import BaseTool

if TYPE_CHECKING:
    from backend.app.rag.rag_pipeline import RAGPipeline


class RAGToolArguments(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    question: str = Field(
        min_length=1,
        max_length=5000,
        description=(
            "A self-contained question to answer using "
            "the document knowledge base. Preserve relevant "
            "dates, years, entities and policy names."
        ),
    )

    source: str | None = Field(
        default=None,
        max_length=255,
        description=(
            "Optional exact document filename. "
            "Only specify when the filename is known."
        ),
    )


class RAGTool(BaseTool):

    name = "search_knowledge_base"

    description = (
        "Search the internal document knowledge base "
        "and obtain a grounded answer with supporting "
        "document references. "
        "Use this tool for questions about company policies, "
        "employee benefits, reimbursement, leave entitlements, "
        "internal procedures and uploaded documents. "
        "Preserve all relevant dates and policy periods. "
        "Do not guess document-specific facts. "
        "Wait for the actual retrieved answer before "
        "performing dependent calculations. "
        "If the tool reports insufficient information, "
        "do not invent missing values. "
        "Preserve the returned citation identifiers "
        "when using document facts in the final answer."
    )

    args_schema = RAGToolArguments

    CITATION_PATTERN = re.compile(r"\[(\d+)\]")

    def __init__(self, pipeline: "RAGPipeline"):

        self.pipeline = pipeline

    async def execute(
        self,
        question: str,
        source: str | None = None,
    ) -> dict:

        response = await self.pipeline.query(
            question=question,
            source=source,
        )

        invocation_id = uuid4().hex[:12]

        failure_code = (
            response.failure_code.value
            if response.failure_code is not None
            else None
        )

        insufficient_context = (
            failure_code is not None
            or not response.sources
            or response.answer.strip()
            == self.pipeline.INSUFFICIENT_CONTEXT_ANSWER
        )

        if insufficient_context:

            return {
                "status": "insufficient_context",
                "question": question,
                "answer": (
                    self.pipeline.INSUFFICIENT_CONTEXT_ANSWER
                ),
                "sources": [],
                "failure_code": (
                    failure_code or "insufficient_evidence"
                ),
            }

        citation_mapping = {
            str(reference.reference_id): (
                f"{invocation_id}:{reference.reference_id}"
            )
            for reference in response.sources
        }

        def replace_citation(match):

            original_id = match.group(1)

            citation_id = citation_mapping.get(
                original_id
            )

            if citation_id is None:
                raise ValueError(
                    "RAG answer contains an unknown citation"
                )

            return f"[{citation_id}]"

        answer = self.CITATION_PATTERN.sub(
            replace_citation,
            response.answer,
        )

        sources = []

        for reference in response.sources:

            sources.append({
                "citation_id": citation_mapping[
                    str(reference.reference_id)
                ],
                "file_id": reference.file_id,
                "chunk_id": reference.chunk_id,
                "source": reference.source,
                "page_number": reference.page_number,
                "content": reference.content,
            })

        return {
            "status": "answered",
            "question": question,
            "answer": answer,
            "sources": sources,
            "failure_code": None,
        }