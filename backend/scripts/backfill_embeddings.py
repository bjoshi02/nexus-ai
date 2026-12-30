import argparse
import asyncio
import sys

from backend.app.database.connection import database
from backend.app.services.embedding_backfill_service import (
    EmbeddingBackfillService,
    PROVIDER_MODELS,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Backfill missing model-specific document embeddings."
    )

    parser.add_argument(
        "--provider",
        choices=sorted(PROVIDER_MODELS),
        required=True,
        help="Embedding provider to backfill.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of chunks processed per batch (default: 32).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of chunks to select.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Count eligible chunks without generating or storing embeddings.",
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    return args


async def run(args):
    if args.dry_run:
        # Open the pool without executing database.connect()'s
        # CREATE EXTENSION statement.
        await database.pool.open(wait=True)
    else:
        await database.connect()

    try:
        service = EmbeddingBackfillService(database=database)

        stats = await service.run(
            provider=args.provider,
            batch_size=args.batch_size,
            limit=args.limit,
            dry_run=args.dry_run,
        )

        print("\nEmbedding backfill summary")
        print("--------------------------")
        print(f"Provider: {args.provider}")
        print(f"Model: {PROVIDER_MODELS[args.provider]}")
        print(f"Selected: {stats['selected']}")
        print(f"Inserted: {stats['inserted']}")
        print(
            "Skipped (changed content/conflict): "
            f"{stats['skipped_changed_or_conflict']}"
        )

        if args.dry_run:
            print("\nDry run complete. No embeddings were generated or stored.")
        else:
            print("\nBackfill complete.")

    finally:
        await database.close()


def main():
    args = parse_args()

    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\nBackfill interrupted. Rerun the command to resume.")
        sys.exit(130)


if __name__ == "__main__":
    main()
