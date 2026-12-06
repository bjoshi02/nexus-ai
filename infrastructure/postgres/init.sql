CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (

    id UUID PRIMARY KEY,

    document_id UUID NOT NULL,

    content TEXT NOT NULL,

    source TEXT NOT NULL,

    page_number INTEGER,

    chunk_index INTEGER NOT NULL,

    embedding VECTOR(768) NOT NULL,

    embedding_model TEXT NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()

);

CREATE INDEX IF NOT EXISTS idx_document_id
ON document_chunks(document_id);

CREATE INDEX IF NOT EXISTS idx_chunk_embedding_hnsw
ON document_chunks
USING hnsw (embedding vector_cosine_ops)
WITH (
    m = 16,
    ef_construction = 64
);