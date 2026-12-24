ALTER TABLE documents
    ADD COLUMN extracted_text text,
    ADD COLUMN ingestion_heartbeat_at timestamptz;

CREATE UNIQUE INDEX documents_collection_checksum_uidx
    ON documents (collection_id, checksum_sha256)
    WHERE checksum_sha256 IS NOT NULL
      AND status IN ('pending', 'ready');

ALTER TABLE chunks
    ADD COLUMN heading_path text,
    ADD COLUMN page_number integer
        CHECK (page_number IS NULL OR page_number >= 1),
    ADD COLUMN section_kind text
        CHECK (
            section_kind IS NULL
            OR section_kind IN (
                'body',
                'heading',
                'openapi_info',
                'openapi_operation',
                'openapi_schema',
                'openapi_other'
            )
        ),
    ADD COLUMN openapi_method text,
    ADD COLUMN openapi_path text,
    ADD COLUMN openapi_operation_id text;
