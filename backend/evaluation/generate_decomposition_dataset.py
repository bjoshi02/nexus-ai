import json

from pathlib import Path


BASE_DIR = Path(__file__).parent

SOURCE_DATASET = BASE_DIR / "dataset.json"

OUTPUT_DATASET = (
    BASE_DIR / "decomposition_dataset.json"
)


COMPLEX_QUERIES = [
    {
        "id": "dq01",
        "query": (
            "What is the domestic hotel reimbursement "
            "cap and the deadline for submitting "
            "travel expense claims after returning?"
        ),
        "source_ids": ["q01", "q17"],
    },
    {
        "id": "dq02",
        "query": (
            "When are performance reviews conducted "
            "and what is the standard notice period "
            "for permanent employees?"
        ),
        "source_ids": ["q03", "q04"],
    },
    {
        "id": "dq03",
        "query": (
            "What is the standard laptop replacement "
            "cycle and when must vendor security "
            "assessments be renewed?"
        ),
        "source_ids": ["q05", "q06"],
    },
    {
        "id": "dq04",
        "query": (
            "How long must applicant records be "
            "retained after hiring ends, and can "
            "employees get reimbursed for passing "
            "a professional exam?"
        ),
        "source_ids": ["q07", "q08"],
    },
    {
        "id": "dq05",
        "query": (
            "How often can employees access private "
            "counseling at company expense, and how "
            "far in advance must a new starter's "
            "computer be requested?"
        ),
        "source_ids": ["q09", "q10"],
    },
    {
        "id": "dq06",
        "query": (
            "How soon must suspicious emails be "
            "reported to the cyber team, and when "
            "is company login access revoked "
            "after an employee leaves?"
        ),
        "source_ids": ["q11", "q12"],
    },
    {
        "id": "dq07",
        "query": (
            "What is the target annual bonus percentage "
            "for grade G5 and the annual home office "
            "equipment reimbursement cap?"
        ),
        "source_ids": ["q13", "q14"],
    },
    {
        "id": "dq08",
        "query": (
            "How much family health insurance coverage "
            "is provided per policy year, and what "
            "purchase amount requires finance "
            "director approval?"
        ),
        "source_ids": ["q15", "q16"],
    },
    {
        "id": "dq09",
        "query": (
            "Compare paid annual leave entitlements "
            "and carry-forward limits between "
            "2026 and 2027."
        ),
        "source_ids": ["q18", "q19"],
    },
    {
        "id": "dq10",
        "query": (
            "What is the sick leave allowance and "
            "medical certification threshold in 2027, "
            "and how many weeks of parental leave "
            "are available to eligible primary "
            "caregivers in 2026?"
        ),
        "source_ids": ["q20", "q21"],
    },
    {
        "id": "dq11",
        "query": (
            "What is the RPO for critical payment "
            "services and what are the P1 incident "
            "acknowledgement and restoration "
            "SLA targets?"
        ),
        "source_ids": ["q27", "q29"],
    },
    {
        "id": "dq12",
        "query": (
            "What is the RTO for critical payment "
            "services and how many WFH days per week "
            "are permitted with manager approval?"
        ),
        "source_ids": ["q28", "q30"],
    },
    {
        "id": "dq13",
        "query": (
            "What are the domestic hotel reimbursement "
            "cap, grade G5 target annual bonus percentage "
            "and annual family health insurance coverage?"
        ),
        "source_ids": ["q01", "q13", "q15"],
    },
    {
        "id": "dq14",
        "query": (
            "Explain when performance reviews occur, "
            "the standard notice period for permanent "
            "employees and the standard laptop "
            "replacement cycle."
        ),
        "source_ids": ["q03", "q04", "q05"],
    },
    {
        "id": "dq15",
        "query": (
            "Compare paid annual leave and carry-forward "
            "limits in 2026 and 2027, explain how many "
            "WFH days per week are permitted with "
            "manager approval, and whether employees "
            "can get reimbursed for passing a "
            "professional exam."
        ),
        "source_ids": ["q18", "q19", "q30", "q08"],
    },
]


def generate_dataset(
    source_dataset: list[dict],
) -> list[dict]:

    source_by_id = {
        item["id"]: item
        for item in source_dataset
    }

    dataset = []

    for complex_query in COMPLEX_QUERIES:

        subquestions = []

        for source_id in complex_query["source_ids"]:

            if source_id not in source_by_id:
                raise ValueError(
                    f"Missing source question: {source_id}"
                )

            source_item = source_by_id[source_id]

            relevant_ids = list(
                dict.fromkeys(
                    source_item["relevant_chunk_ids"]
                )
            )

            if not relevant_ids:
                raise ValueError(
                    f"No relevant chunks for {source_id}"
                )

            subquestions.append({
                "source_question_id": source_id,
                "question": source_item["query"],
                "relevant_chunk_ids": relevant_ids,
            })

        all_relevant_ids = sorted({
            chunk_id
            for subquestion in subquestions
            for chunk_id in subquestion[
                "relevant_chunk_ids"
            ]
        })

        dataset.append({
            "id": complex_query["id"],
            "query": complex_query["query"],
            "subquestions": subquestions,
            "relevant_chunk_ids": all_relevant_ids,
        })

    return dataset


def main():

    with SOURCE_DATASET.open(
        encoding="utf-8"
    ) as file:

        source_dataset = json.load(file)

    dataset = generate_dataset(source_dataset)

    with OUTPUT_DATASET.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            dataset,
            file,
            indent=4,
            ensure_ascii=False,
        )

    total_subquestions = sum(
        len(item["subquestions"])
        for item in dataset
    )

    print(
        f"Generated {len(dataset)} complex queries"
    )

    print(
        f"Total information groups: "
        f"{total_subquestions}"
    )

    print(
        f"Dataset saved to: {OUTPUT_DATASET}"
    )


if __name__ == "__main__":
    main()