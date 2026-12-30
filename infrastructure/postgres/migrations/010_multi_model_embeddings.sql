DO $$
DECLARE
    unsupported_models TEXT;
BEGIN
    SELECT string_agg(DISTINCT embedding_model, ', ')
    INTO unsupported_models
    FROM document_chunks
    WHERE embedding_model NOT IN (
        'nomic-embed-text',
        'text-embedding-3-small',
        'gemini-embedding-001'
    );

    IF unsupported_models IS NOT NULL THEN
        RAISE EXCEPTION
            'Migration 010 found unsupported existing embedding models: %. Add partitions before migrating.',
            unsupported_models;
    END IF;
END
$$;

CREATE TABLE document_chunk_embeddings (
    chunk_id UUID NOT NULL
        REFERENCES document_chunks(id)
        ON DELETE CASCADE,
    embedding_model TEXT NOT NULL,
    embedding VECTOR(768) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (chunk_id, embedding_model)
) PARTITION BY LIST (embedding_model);

CREATE TABLE document_chunk_embeddings_nomic
    PARTITION OF document_chunk_embeddings
    FOR VALUES IN ('nomic-embed-text');

CREATE TABLE document_chunk_embeddings_openai
    PARTITION OF document_chunk_embeddings
    FOR VALUES IN ('text-embedding-3-small');

CREATE TABLE document_chunk_embeddings_gemini
    PARTITION OF document_chunk_embeddings
    FOR VALUES IN ('gemini-embedding-001');

INSERT INTO document_chunk_embeddings (
    chunk_id,
    embedding_model,
    embedding
)
SELECT
    id,
    embedding_model,
    embedding
FROM document_chunks
ON CONFLICT (chunk_id, embedding_model) DO NOTHING;

CREATE INDEX idx_chunk_embeddings_nomic_hnsw
ON document_chunk_embeddings_nomic
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

CREATE INDEX idx_chunk_embeddings_openai_hnsw
ON document_chunk_embeddings_openai
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

CREATE INDEX idx_chunk_embeddings_gemini_hnsw
ON document_chunk_embeddings_gemini
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
