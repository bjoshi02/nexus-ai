import asyncio

from backend.app.services.llm_service import (
    llm_service,
)

from backend.app.rag.query_decomposer import (
    QueryDecomposer,
)


async def main():

    decomposer = QueryDecomposer(
        llm_service=llm_service
    )

    queries = [
        "How many annual leaves do employees get?",

        "Compare annual leave entitlements "
        "in 2026 and 2027.",

        "Explain annual leave, sick leave "
        "and maternity leave policies.",

        "What are the eligibility criteria "
        "and repayment terms for a loan?",

        "How many annual leaves can employees "
        "carry forward and when do they expire?",
    ]

    for query in queries:

        print("\n" + "=" * 80)

        print(f"Original query: {query}")

        subqueries = await decomposer.decompose(
            query
        )

        print("Subqueries:")

        for index, subquery in enumerate(
            subqueries,
            start=1,
        ):
            print(f"{index}. {subquery}")


if __name__ == "__main__":
    asyncio.run(main())