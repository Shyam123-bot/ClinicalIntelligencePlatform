CREATE TABLE IF NOT EXISTS embedding.revision_jobs (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    version_id bigint NOT NULL REFERENCES ingestion.versions (id),
    profile_sha256 text NOT NULL CHECK (profile_sha256 ~ '^[0-9a-f]{64}$'),
    status text NOT NULL CHECK (status IN ('running', 'failed', 'ready')),
    lease_token uuid,
    lease_until timestamptz,
    occurrence_count integer CHECK (occurrence_count > 0),
    ready_at timestamptz,
    error text,
    UNIQUE (version_id, profile_sha256),
    CHECK ((lease_token IS NULL) = (lease_until IS NULL)),
    CHECK ((status = 'running') = (lease_token IS NOT NULL)),
    CHECK ((status = 'ready') = (ready_at IS NOT NULL AND occurrence_count IS NOT NULL))
);

ALTER TABLE embedding.revision_jobs ADD COLUMN IF NOT EXISTS saved_plan_sha256 text
    CHECK (saved_plan_sha256 ~ '^[0-9a-f]{64}$');

CREATE TABLE IF NOT EXISTS embedding.revision_occurrences (
    job_id bigint NOT NULL REFERENCES embedding.revision_jobs (id),
    occurrence_id uuid NOT NULL,
    content_sha256 text NOT NULL CHECK (content_sha256 ~ '^[0-9a-f]{64}$'),
    cache_key bytea NOT NULL REFERENCES embedding.dense_embeddings (cache_key),
    ordinal integer NOT NULL CHECK (ordinal >= 0),
    provenance jsonb NOT NULL,
    PRIMARY KEY (job_id, occurrence_id),
    UNIQUE (job_id, ordinal)
);

CREATE OR REPLACE VIEW embedding.indexing_candidates AS
SELECT d.study_id, d.family_id, j.id AS job_id, j.version_id, j.profile_sha256, j.occurrence_count
FROM embedding.revision_jobs j
JOIN ingestion.versions v ON v.id = j.version_id
JOIN ingestion.documents d ON d.desired_version_id = v.id
WHERE j.status = 'ready' AND v.present AND d.deleted_at IS NULL
  AND (v.status = 'extracted' OR j.saved_plan_sha256 IS NOT NULL);
