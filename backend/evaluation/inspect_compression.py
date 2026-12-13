import argparse
import json

from pathlib import Path


RESULTS_PATH = (
    Path(__file__).parent
    / "context_results.json"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--id",
        default=None,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    with RESULTS_PATH.open(
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    records = report["Compressed"]["records"]

    inspected = 0

    for record in records:

        if (
            args.id
            and record["id"] != args.id
        ):
            continue

        for passage in record["passages"]:

            original = passage[
                "original_content"
            ]

            optimized = passage[
                "optimized_content"
            ]

            if original == optimized:
                continue

            print("\n" + "=" * 80)

            print(
                f"Question ID: {record['id']}"
            )

            print(
                f"Question: {record['query']}"
            )

            print(
                f"Source: {passage['source']}"
            )

            print(
                f"Chunk ID: {passage['chunk_id']}"
            )

            print("\nORIGINAL CONTENT:\n")
            print(original)

            print("\nCOMPRESSED CONTENT:\n")
            print(optimized)

            inspected += 1

            if inspected >= args.limit:
                return

    if inspected == 0:

        print(
            "No matching compressed passages found."
        )


if __name__ == "__main__":

    main()