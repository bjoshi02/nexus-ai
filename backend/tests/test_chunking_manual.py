
from backend.app.models.document import Document

from backend.app.rag.document_loader import (
    document_loader
)

from backend.app.rag.text_splitter import (
    RecursiveTokenTextSplitter
)

from backend.app.rag.token_counter import (
    token_counter
)


def main():

    documents = document_loader.load(
        "data/documents/employee_policy.txt"
    )

    splitter = RecursiveTokenTextSplitter(
        chunk_size=50,
        chunk_overlap=10
    )

    chunks = splitter.split_documents(documents)

    for chunk in chunks:

        count = token_counter.count(
            chunk.content
        )

        print("=" * 50)
        print("Chunk:", chunk.chunk_index)
        print("Tokens:", count)
        print("Characters:", len(chunk.content))
        print(chunk.content)

        assert count <= 50
        assert chunk.content.strip()

    # Test a long segment without spaces.
    long_document = Document(
        content="abcdefgh" * 1000,
        source="long_text.txt"
    )

    long_chunks = splitter.split(long_document)

    assert all(
        token_counter.count(chunk.content) <= 50
        for chunk in long_chunks
    )

    # Test empty documents.
    empty_document = Document(
        content="",
        source="empty.txt"
    )

    assert splitter.split(empty_document) == []

    print("\nAll chunking assertions passed.")


if __name__ == "__main__":
    main()
