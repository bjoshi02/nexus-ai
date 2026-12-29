ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS document_family TEXT,
    ADD COLUMN IF NOT EXISTS version TEXT,
    ADD COLUMN IF NOT EXISTS effective_from DATE,
    ADD COLUMN IF NOT EXISTS effective_to DATE;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conrelid = 'public.documents'::regclass
          AND conname = 'chk_document_validity'
    ) THEN
        ALTER TABLE documents
            ADD CONSTRAINT chk_document_validity
            CHECK (
                (
                    effective_from IS NULL
                    AND effective_to IS NULL
                )
                OR
                (
                    effective_from IS NOT NULL
                    AND (
                        effective_to IS NULL
                        OR effective_to > effective_from
                    )
                )
            );
    END IF;
END
$$;

CREATE INDEX IF NOT EXISTS idx_documents_family
    ON documents(document_family);

CREATE INDEX IF NOT EXISTS idx_documents_effective_dates
    ON documents(effective_from, effective_to);
