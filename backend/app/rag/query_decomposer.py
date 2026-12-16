import json
import logging

from backend.app.services.llm_service import LLMService


logger = logging.getLogger(__name__)


DECOMPOSITION_PROMPT = """
You are a query decomposition component for a
retrieval-augmented generation system.

Break complex questions into independent,
self-contained retrieval questions.

Rules:
1. Preserve the original intent.
2. Each subquestion must address a distinct
   information requirement.
3. Preserve dates, entities and constraints.
4. Do not answer the questions.
5. Do not invent information.
6. Do not generate alternative paraphrases.
7. Generate at most 4 subquestions.
8. If the question is simple, return the
   original question.
9. If the question requires dependent,
   sequential reasoning, return the original
   question without decomposition.
10. For comparison questions, generate a separate
    subquestion for each comparison target.
11. Each subquestion must explicitly include
    its corresponding year, date or entity.
12. Do not include other comparison targets
    in an individual subquestion.
13. Preserve the exact attribute being compared.
14. Do not replace explicitly requested years
    with the current year.

Example input:
Compare annual leave entitlements in 2026
and 2027.

Example output:
{
    "subqueries": [
        "What is the annual leave entitlement in 2026?",
        "What is the annual leave entitlement in 2027?"
    ]
}

Return only a valid JSON object containing
the key "subqueries".
"""


class QueryDecomposer:

    DECOMPOSITION_RESPONSE_FORMAT = {
        "type": "json_schema",
        "json_schema": {
            "name": "query_decomposition",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "subqueries": {
                        "type": "array",
                        "items": {
                            "type": "string"
                        },
                    }
                },
                "required": ["subqueries"],
                "additionalProperties": False,
            },
        },
    }

    def __init__(
        self,
        llm_service: LLMService,
        max_subqueries: int = 4,
    ):
        if not 1 <= max_subqueries <= 4:
            raise ValueError(
                "max_subqueries must be between 1 and 4"
            )

        self.llm_service = llm_service
        self.max_subqueries = max_subqueries

    def _parse_response(
        self,
        response: str | None,
        original_query: str,
    ) -> list[str]:

        if not response:
            return [original_query]

        response = response.strip()

        # Handle JSON wrapped in Markdown fences.
        if response.startswith("```"):
            lines = response.splitlines()

            if len(lines) >= 3 and lines[-1].strip() == "```":
                response = "\n".join(lines[1:-1])

        try:
            data = json.loads(response)

        except json.JSONDecodeError:
            logger.warning(
                "Invalid query decomposition JSON"
            )
            return [original_query]

        if not isinstance(data, dict):
            return [original_query]

        subqueries = data.get("subqueries")

        if not isinstance(subqueries, list):
            return [original_query]

        queries = []
        seen = set()

        for subquery in subqueries:

            if not isinstance(subquery, str):
                continue

            subquery = subquery.strip()
            normalized = subquery.casefold()

            if not normalized or normalized in seen:
                continue

            seen.add(normalized)
            queries.append(subquery)

        # Avoid silently dropping information requirements.
        if len(queries) > self.max_subqueries:
            return [original_query]

        # Preserve the original query for simple questions.
        if len(queries) <= 1:
            return [original_query]

        return queries

    async def decompose(
        self,
        query: str,
    ) -> list[str]:

        query = query.strip()

        if not query:
            return []

        if self.max_subqueries == 1:
            return [query]

        try:
            response = await self.llm_service.generate_response(
                prompt=query,
                system_prompt=DECOMPOSITION_PROMPT,
                temperature=0.0,
                max_tokens=512,
                response_format=(
                    self.DECOMPOSITION_RESPONSE_FORMAT
                ),
            )

            return self._parse_response(
                response=response,
                original_query=query,
            )

        except Exception:
            logger.warning(
                "Query decomposition failed. "
                "Falling back to original query.",
                exc_info=True,
            )

            return [query]