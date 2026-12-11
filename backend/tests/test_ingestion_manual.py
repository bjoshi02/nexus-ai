from backend.app.rag.document_loader import (
    document_loader
)

from backend.app.rag.text_splitter import (
    TextSplitter
)


documents = document_loader.load(
    "data/documents/employee_leave_2026.txt"
)

splitter = TextSplitter(
    chunk_size=250,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)

print(f"Total documents: {len(documents)}")
print(f"Total chunks: {len(chunks)}")

for chunk in chunks:

    print("\n" + "=" * 50)

    print(f"Chunk ID: {chunk.id}")
    print(f"Source: {chunk.source}")
    print(f"Index: {chunk.chunk_index}")
    print(f"Content:\n{chunk.content}")