CREATE SCHEMA IF NOT EXISTS indexing;

CREATE TABLE IF NOT EXISTS indexing.generations (
    generation uuid PRIMARY KEY,
    study_id text NOT NULL,
    family_id text NOT NULL,
    version_id bigint NOT NULL,
    collection text NOT NULL,
    expected_count integer NOT NULL CHECK (expected_count > 0),
    source_sha256 text NOT NULL CHECK (source_sha256 ~ '^[0-9a-f]{64}$'),
    worker_token uuid NOT NULL,
    status text NOT NULL CHECK (status IN ('staged', 'validated', 'published', 'failed', 'retired')),
    FOREIGN KEY (study_id, family_id, version_id) REFERENCES ingestion.versions (study_id, family_id, id),
    UNIQUE (study_id, family_id, generation)
);

CREATE TABLE IF NOT EXISTS indexing.publications (
    study_id text NOT NULL,
    family_id text NOT NULL,
    generation uuid NOT NULL,
    PRIMARY KEY (study_id, family_id),
    FOREIGN KEY (study_id, family_id, generation) REFERENCES indexing.generations (study_id, family_id, generation),
    FOREIGN KEY (study_id, family_id) REFERENCES ingestion.documents (study_id, family_id)
);

ALTER TABLE indexing.generations ADD COLUMN IF NOT EXISTS previous_generation uuid;

CREATE TABLE IF NOT EXISTS indexing.vocabularies (
    collection text PRIMARY KEY,
    seed_sha256 text NOT NULL,
    metadata jsonb NOT NULL
);
