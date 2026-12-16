import asyncio
import json

from backend.app.services.llm_service import (
    llm_service,
)

from backend.app.services.query_transformer import (
    QueryTransformer,
)


async def main():

    transformer = QueryTransformer(
        llm_service=llm_service,
    )

    try:

        print("\nMODEL:")
        print(llm_service.model)

        print("\nRAW STRUCTURED OUTPUT:")

        response = await llm_service.generate_response(
            prompt="Rewrite: can i carry my leaves?",
            system_prompt=(
                "Rewrite the input into a concise "
                "employee policy search query. "
                "Return JSON."
            ),
            temperature=0.0,
            max_tokens=256,
            response_format=(
                transformer.REWRITE_RESPONSE_FORMAT
            ),
        )

        print(repr(response))
        print(json.loads(response))

        print("\nQUERY REWRITING:")

        rewritten = await transformer.rewrite(
            "can i carry my leaves?"
        )

        print(rewritten)

        print("\nQUERY EXPANSION:")

        expanded = await transformer.expand(
            "can i carry my leaves?"
        )

        for index, query in enumerate(
            expanded,
            start=1,
        ):
            print(f"{index}. {query}")

    finally:

        await llm_service.client.close()


if __name__ == "__main__":
    asyncio.run(main())