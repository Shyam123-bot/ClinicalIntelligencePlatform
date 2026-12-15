"""Explain which embedding-ready PostgreSQL revisions are indexing candidates."""

import os

import psycopg
from psycopg.rows import dict_row


def audit_candidates() -> dict:
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        raise ValueError("Set DATABASE_URL in the environment or .env")
    with psycopg.connect(dsn, connect_timeout=10, row_factory=dict_row) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        registry = conn.execute("""
            SELECT count(*) AS document_families, count(active_version_id) AS active_revisions
            FROM ingestion.documents
            """).fetchone()
        groups = conn.execute("""
            WITH ready AS (
                SELECT j.version_id, j.profile_sha256, j.occurrence_count, v.study_id, v.family_id,
                       CASE WHEN c.job_id IS NOT NULL THEN 'candidate'
                            WHEN d.deleted_at IS NOT NULL THEN 'deleted_family'
                            WHEN NOT v.present THEN 'revision_not_present'
                            WHEN d.desired_version_id IS DISTINCT FROM v.id THEN 'historical_present_revision'
                            WHEN v.status <> 'extracted' AND j.saved_plan_sha256 IS NULL THEN 'missing_source_evidence'
                            ELSE 'unexpected_view_exclusion' END AS reason
                FROM embedding.revision_jobs j
                JOIN ingestion.versions v ON v.id = j.version_id
                JOIN ingestion.documents d USING (study_id, family_id)
                LEFT JOIN embedding.indexing_candidates c ON c.job_id = j.id
                WHERE j.status = 'ready'
            )
            SELECT profile_sha256, reason, count(*) AS ready_jobs, count(DISTINCT version_id) AS revisions,
                   count(DISTINCT (study_id, family_id)) AS families, sum(occurrence_count) AS occurrences
            FROM ready GROUP BY profile_sha256, reason ORDER BY profile_sha256, reason
            """).fetchall()
    return {**registry, "ready_jobs": sum(row["ready_jobs"] for row in groups),
            "indexing_candidates": sum(row["ready_jobs"] for row in groups if row["reason"] == "candidate"),
            "by_profile_and_reason": groups}
