CREATE TABLE IF NOT EXISTS {table} (
    cache_key BYTEA PRIMARY KEY CHECK (octet_length(cache_key) = 32),
    content_sha256 BYTEA NOT NULL CHECK (octet_length(content_sha256) = 32),
    model_name TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    configuration_sha256 BYTEA NOT NULL CHECK (octet_length(configuration_sha256) = 32),
    dimensions INTEGER NOT NULL CHECK (dimensions > 0),
    dtype TEXT NOT NULL CHECK (dtype IN ('float16', 'float32')),
    vector BYTEA NOT NULL CHECK (octet_length(vector) = dimensions * CASE dtype WHEN 'float16' THEN 2 ELSE 4 END)
)
