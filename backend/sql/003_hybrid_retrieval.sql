ALTER TABLE chunks
    ADD COLUMN search_vector tsvector
    GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED;

CREATE INDEX chunks_search_vector_gin_idx
    ON chunks USING GIN (search_vector);
