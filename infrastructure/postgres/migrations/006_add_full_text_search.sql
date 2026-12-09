BEGIN;

ALTER TABLE document_chunks
ADD COLUMN IF NOT EXISTS search_vector tsvector
GENERATED ALWAYS AS (
    to_tsvector(
        'english',
        coalesce(content, '')
    )
) STORED;

CREATE INDEX IF NOT EXISTS
    idx_document_chunks_search_vector
ON document_chunks
USING GIN (search_vector);

COMMIT;