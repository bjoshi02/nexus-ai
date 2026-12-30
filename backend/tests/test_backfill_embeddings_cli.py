import pytest

from backend.scripts.backfill_embeddings import parse_args


def test_parse_args_accepts_gemini_provider(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["backfill_embeddings", "--provider", "gemini"],
    )

    args = parse_args()

    assert args.provider == "gemini"
    assert args.batch_size == 32
    assert args.limit is None
    assert args.dry_run is False


def test_parse_args_accepts_custom_batch_and_limit(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "backfill_embeddings",
            "--provider", "ollama",
            "--batch-size", "16",
            "--limit", "100",
            "--dry-run",
        ],
    )

    args = parse_args()

    assert args.provider == "ollama"
    assert args.batch_size == 16
    assert args.limit == 100
    assert args.dry_run is True


@pytest.mark.parametrize(
    "argv",
    [
        ["backfill_embeddings", "--provider", "gemini", "--batch-size", "0"],
        ["backfill_embeddings", "--provider", "gemini", "--batch-size", "-1"],
        ["backfill_embeddings", "--provider", "gemini", "--limit", "0"],
        ["backfill_embeddings", "--provider", "gemini", "--limit", "-5"],
    ],
)
def test_parse_args_rejects_non_positive_values(monkeypatch, argv):
    monkeypatch.setattr("sys.argv", argv)

    with pytest.raises(SystemExit) as exc:
        parse_args()

    assert exc.value.code == 2


def test_parse_args_requires_provider(monkeypatch):
    monkeypatch.setattr("sys.argv", ["backfill_embeddings"])

    with pytest.raises(SystemExit) as exc:
        parse_args()

    assert exc.value.code == 2
