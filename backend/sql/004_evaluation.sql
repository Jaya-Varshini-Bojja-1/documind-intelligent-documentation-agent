CREATE TABLE eval_runs (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at timestamptz NOT NULL DEFAULT now(),
    completed_at timestamptz,
    split text NOT NULL CHECK (split IN ('dev', 'test')),
    held_out boolean NOT NULL,
    status text NOT NULL CHECK (status IN ('running', 'completed', 'failed')),
    collection_id uuid REFERENCES collections (id),
    snapshot jsonb NOT NULL,
    summary jsonb
);

CREATE INDEX eval_runs_created_at_idx ON eval_runs (created_at DESC);

CREATE TABLE eval_run_items (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id uuid NOT NULL REFERENCES eval_runs (id) ON DELETE CASCADE,
    question_id text NOT NULL,
    variant text NOT NULL CHECK (variant IN ('A', 'B', 'C', 'D', 'E')),
    status text NOT NULL,
    result jsonb NOT NULL,
    UNIQUE (run_id, question_id, variant)
);

CREATE INDEX eval_run_items_run_id_idx ON eval_run_items (run_id);

CREATE TABLE eval_run_metrics (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id uuid NOT NULL REFERENCES eval_runs (id) ON DELETE CASCADE,
    question_id text,
    variant text NOT NULL CHECK (variant IN ('A', 'B', 'C', 'D', 'E')),
    scope text NOT NULL CHECK (scope IN ('item', 'aggregate')),
    metrics jsonb NOT NULL
);

CREATE INDEX eval_run_metrics_run_id_idx ON eval_run_metrics (run_id);

CREATE TABLE eval_run_judgements (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id uuid NOT NULL REFERENCES eval_runs (id) ON DELETE CASCADE,
    question_id text NOT NULL,
    variant text NOT NULL CHECK (variant IN ('A', 'B', 'C', 'D', 'E')),
    kind text NOT NULL CHECK (kind IN ('correctness', 'faithfulness')),
    payload jsonb NOT NULL
);

CREATE INDEX eval_run_judgements_run_id_idx ON eval_run_judgements (run_id);

CREATE TABLE eval_locator_resolutions (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    collection_id uuid NOT NULL REFERENCES collections (id),
    corpus_sha256 text NOT NULL,
    dataset_sha256 text NOT NULL,
    question_id text NOT NULL,
    locator jsonb NOT NULL,
    chunk_id uuid,
    match_count integer NOT NULL CHECK (match_count >= 0),
    resolved_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX eval_locator_resolutions_collection_idx
    ON eval_locator_resolutions (collection_id, corpus_sha256, dataset_sha256);
