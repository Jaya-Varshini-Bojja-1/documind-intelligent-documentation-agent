CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE collections (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    slug text NOT NULL UNIQUE,
    name text NOT NULL,
    is_default boolean NOT NULL DEFAULT false,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX collections_one_default_idx
    ON collections (is_default)
    WHERE is_default = true;

CREATE TABLE documents (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    collection_id uuid NOT NULL REFERENCES collections (id),
    filename text NOT NULL,
    content_type text,
    byte_size bigint CHECK (byte_size IS NULL OR byte_size >= 0),
    checksum_sha256 text,
    storage_path text,
    status text NOT NULL CHECK (status IN ('pending', 'ready', 'failed')),
    error_message text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (id, collection_id)
);

CREATE INDEX documents_collection_id_idx ON documents (collection_id);

CREATE TABLE chunks (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    collection_id uuid NOT NULL REFERENCES collections (id),
    document_id uuid NOT NULL,
    ordinal integer NOT NULL CHECK (ordinal >= 0),
    content text NOT NULL,
    embedding vector(1536),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (document_id, ordinal),
    FOREIGN KEY (document_id, collection_id)
        REFERENCES documents (id, collection_id)
        ON DELETE CASCADE
);

CREATE INDEX chunks_collection_id_idx ON chunks (collection_id);

CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$;

CREATE TRIGGER collections_set_updated_at
BEFORE UPDATE ON collections
FOR EACH ROW
EXECUTE FUNCTION set_updated_at();

CREATE TRIGGER documents_set_updated_at
BEFORE UPDATE ON documents
FOR EACH ROW
EXECUTE FUNCTION set_updated_at();

CREATE TRIGGER chunks_set_updated_at
BEFORE UPDATE ON chunks
FOR EACH ROW
EXECUTE FUNCTION set_updated_at();

CREATE OR REPLACE FUNCTION protect_default_collection_delete()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    IF OLD.is_default THEN
        RAISE EXCEPTION 'default collection cannot be deleted';
    END IF;
    RETURN OLD;
END;
$$;

CREATE TRIGGER collections_protect_default_delete
BEFORE DELETE ON collections
FOR EACH ROW
EXECUTE FUNCTION protect_default_collection_delete();

CREATE OR REPLACE FUNCTION protect_default_collection_update()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    IF OLD.is_default AND NOT NEW.is_default THEN
        RAISE EXCEPTION 'default collection designation cannot be removed';
    END IF;
    IF OLD.is_default AND NEW.slug IS DISTINCT FROM OLD.slug THEN
        RAISE EXCEPTION 'default collection slug cannot be changed';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER collections_protect_default_update
BEFORE UPDATE ON collections
FOR EACH ROW
EXECUTE FUNCTION protect_default_collection_update();

INSERT INTO collections (slug, name, is_default)
VALUES ('default', 'Default', true);
