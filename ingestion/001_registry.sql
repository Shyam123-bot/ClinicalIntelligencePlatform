CREATE SCHEMA IF NOT EXISTS ingestion;

CREATE TABLE IF NOT EXISTS ingestion.documents (
    study_id text NOT NULL,
    family_id text NOT NULL,
    desired_version_id bigint,
    active_version_id bigint,
    deleted_at timestamptz,
    PRIMARY KEY (study_id, family_id),
    CHECK (deleted_at IS NULL OR (desired_version_id IS NULL AND active_version_id IS NULL))
);

CREATE TABLE IF NOT EXISTS ingestion.versions (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    study_id text NOT NULL,
    family_id text NOT NULL,
    document_id text NOT NULL,
    source_path text NOT NULL,
    sha256 text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    revision integer NOT NULL CHECK (revision > 0),
    effective_date date NOT NULL,
    fingerprint text NOT NULL,
    source_record jsonb NOT NULL,
    present boolean NOT NULL DEFAULT true,
    status text NOT NULL DEFAULT 'pending',
    bundle jsonb,
    lease_token uuid,
    lease_until timestamptz,
    UNIQUE (study_id, family_id, id),
    UNIQUE (study_id, family_id, fingerprint),
    FOREIGN KEY (study_id, family_id) REFERENCES ingestion.documents,
    CHECK (status IN ('pending', 'extracting', 'failed', 'partial', 'extracted')),
    CHECK ((lease_token IS NULL) = (lease_until IS NULL)),
    CHECK ((status = 'extracting') = (lease_token IS NOT NULL)),
    CHECK ((status IN ('failed', 'partial', 'extracted')) = (bundle IS NOT NULL))
);

-- Idempotent constraints without an ALTER TABLE on every scan.
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_constraint WHERE conname = 'document_desired_version'
                   AND conrelid = 'ingestion.documents'::regclass) THEN
        ALTER TABLE ingestion.documents
            ADD CONSTRAINT document_desired_version FOREIGN KEY (study_id, family_id, desired_version_id)
                REFERENCES ingestion.versions (study_id, family_id, id),
            ADD CONSTRAINT document_active_version FOREIGN KEY (study_id, family_id, active_version_id)
                REFERENCES ingestion.versions (study_id, family_id, id);
    END IF;
END
$$;

CREATE OR REPLACE FUNCTION ingestion.require_desired_activation() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.active_version_id IS NOT NULL
       AND (TG_OP = 'INSERT' OR NEW.active_version_id IS DISTINCT FROM OLD.active_version_id)
       AND NEW.active_version_id IS DISTINCT FROM NEW.desired_version_id THEN
        RAISE EXCEPTION 'Cannot activate superseded revision %', NEW.active_version_id USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END
$$;

CREATE OR REPLACE TRIGGER require_desired_activation BEFORE INSERT OR UPDATE OF active_version_id ON ingestion.documents
FOR EACH ROW EXECUTE FUNCTION ingestion.require_desired_activation();
