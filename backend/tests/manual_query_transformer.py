import asyncio
from time import perf_counter

from backend.app.services.llm_service import llm_service

from backend.app.services.query_transformer import (
    QueryTransformer,
)


async def main():

    transformer = QueryTransformer(
        llm_service=llm_service
    )

    queries = [
        # Existing test cases
        "can i wfh?",
        "how many leaves do i get in a yr?",
        "can i carry my leaves?",
        "leaves in 2027?",
        "whats the notice period?",
        "How many annual leaves are employees entitled to?",

        # Unseen test cases
        "will my unused leaves expire?",
        "can i encash my leaves?",
        "do i get paid during probation?",
        "can i take off on monday?",
        "what happens if i leave before notice ends?",
        "how many sick days do i have left?",
    ]

    for query in queries:

        start = perf_counter()

        rewritten = await transformer.rewrite(query)

        rewrite_latency = (
            perf_counter() - start
        ) * 1000

        start = perf_counter()

        expanded = await transformer.expand(query)

        expansion_latency = (
            perf_counter() - start
        ) * 1000

        print("=" * 70)

        print(f"Original  : {query}")

        print(f"Rewritten : {rewritten}")

        print(
            f"Rewrite latency: {rewrite_latency:.2f} ms"
        )

        print("\nExpanded queries:")

        for index, item in enumerate(expanded, start=1):

            print(f"  {index}. {item}")

        print(
            f"\nExpansion latency: {expansion_latency:.2f} ms"
        )


if __name__ == "__main__":
    asyncio.run(main())