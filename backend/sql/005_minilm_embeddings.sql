-- Switch to all-MiniLM-L6-v2 (384 dimensions). Old vectors cannot be converted,
-- so affected documents are marked failed and must be uploaded again.
ALTER TABLE chunks
    ALTER COLUMN embedding TYPE vector(384) USING NULL;

UPDATE documents
SET status = 'failed',
    error_message = 'Embedding model changed. Upload this document again.'
WHERE status = 'ready';
