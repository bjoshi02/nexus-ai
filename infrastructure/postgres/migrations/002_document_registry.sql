BEGIN;

CREATE TABLE IF NOT EXISTS documents (

    id UUID PRIMARY KEY,

    filename TEXT NOT NULL,

    content_hash VARCHAR(64) NOT NULL UNIQUE,

    file_type TEXT NOT NULL,

    file_size BIGINT NOT NULL
        CHECK (file_size >= 0),

    chunk_count INTEGER NOT NULL
        CHECK (chunk_count >= 0),

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()

);

ALTER TABLE document_chunks

ADD COLUMN IF NOT EXISTS file_id UUID
REFERENCES documents(id)
ON DELETE CASCADE;

CREATE INDEX IF NOT EXISTS idx_chunks_file_id
ON document_chunks(file_id);

CREATE INDEX IF NOT EXISTS idx_chunks_source
ON document_chunks(source);

COMMIT;