"""Stage embedding-ready occurrences for the desired registry revision."""

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from chunking.pipeline import chunk_document

from .batch import BatchStats, embed_chunks
from .cache import EmbeddingCache, configuration_fingerprint


class LeaseLost(RuntimeError):
    """The revision is no longer desired or this worker no longer owns its job."""


@dataclass(frozen=True)
class Claim:
    job_id: int
    version_id: int
    token: UUID
    record: dict
    fingerprint: str
    bundle: dict


def migrate_jobs(conn) -> None:
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('embedding.revision_jobs'))")
        conn.execute(Path(__file__).with_name("002_revisions.sql").read_text(encoding="utf-8"))


def profile_fingerprint(config, backend: str, chunking_fingerprint: str) -> str:
    fields = (config.model_name, config.model_revision, configuration_fingerprint(config, backend), chunking_fingerprint)
    return sha256(json.dumps(fields, separators=(",", ":")).encode()).hexdigest()


def _head(conn, study_id: str, family_id: str):
    return conn.execute("""
        SELECT desired_version_id, active_version_id, deleted_at
        FROM ingestion.documents WHERE study_id=%s AND family_id=%s FOR UPDATE
        """, (study_id, family_id)).fetchone()


def claim_revision(conn, study_id, family_id, profile, lease_seconds) -> tuple[str, Claim | None]:
    token = uuid4()
    with conn.transaction():
        head = _head(conn, study_id, family_id)
        if head is None:
            return "unknown_family", None
        version_id, _, deleted = head
        if deleted is not None:
            return "deleted", None
        version = conn.execute("""
            SELECT source_record, fingerprint FROM ingestion.versions
            WHERE id=%s AND status='extracted' AND present
            """, (version_id,)).fetchone()
        if version is None:
            return "needs_extraction", None
        row = conn.execute("""
            INSERT INTO embedding.revision_jobs (version_id, profile_sha256, status, lease_token, lease_until)
            VALUES (%s, %s, 'running', %s, clock_timestamp() + make_interval(secs => %s))
            ON CONFLICT (version_id, profile_sha256) DO UPDATE
            SET status='running', lease_token=EXCLUDED.lease_token, lease_until=EXCLUDED.lease_until, error=NULL
            WHERE revision_jobs.status='failed'
               OR (revision_jobs.status='running' AND revision_jobs.lease_until <= clock_timestamp())
            RETURNING id
            """, (version_id, profile, token, lease_seconds)).fetchone()
        if row is None:
            status, = conn.execute("""
                SELECT status FROM embedding.revision_jobs WHERE version_id=%s AND profile_sha256=%s
                """, (version_id, profile)).fetchone()
            return ("unchanged" if status == "ready" else "busy"), None
        bundle, = conn.execute("SELECT bundle FROM ingestion.versions WHERE id=%s", (version_id,)).fetchone()
        return "claimed", Claim(row[0], version_id, token, *version, bundle)


def _require_claim(conn, claim: Claim) -> None:
    head = _head(conn, claim.record["study_id"], claim.record["family_id"])
    if head is None or head[0] != claim.version_id or head[2] is not None:
        raise LeaseLost(f"Revision {claim.version_id} is no longer desired")
    if conn.execute("""
        SELECT 1 FROM embedding.revision_jobs
        WHERE id=%s AND status='running' AND lease_token=%s AND lease_until > clock_timestamp() FOR UPDATE
        """, (claim.job_id, claim.token)).fetchone() is None:
        raise LeaseLost(f"Lost lease for embedding job {claim.job_id}")


def renew_claim(conn, claim, lease_seconds):
    with conn.transaction():
        _require_claim(conn, claim)
        conn.execute("""
            UPDATE embedding.revision_jobs SET lease_until=clock_timestamp() + make_interval(secs => %s)
            WHERE id=%s
            """, (lease_seconds, claim.job_id))


def _chunk_delta(conn, claim, profile, chunks):
    study, family = claim.record["study_id"], claim.record["family_id"]
    previous = conn.execute("""
        SELECT j.id FROM embedding.revision_jobs j
        JOIN ingestion.versions v ON v.id=j.version_id
        JOIN ingestion.documents d USING (study_id, family_id)
        WHERE v.study_id=%s AND v.family_id=%s AND j.profile_sha256=%s
          AND j.status='ready' AND j.version_id<>%s
        ORDER BY (j.version_id IS NOT DISTINCT FROM d.active_version_id) DESC, j.ready_at DESC, j.id DESC
        LIMIT 1
        """, (study, family, profile, claim.version_id)).fetchone()
    old = conn.execute("""
        SELECT occurrence_id::text, content_sha256, provenance->>'content_type', provenance->>'section'
        FROM embedding.revision_occurrences WHERE job_id=%s ORDER BY ordinal
        """, (previous[0],)).fetchall() if previous else []
    new = [(c["occurrence_id"], c["content_sha256"], c["provenance"]["content_type"],
            c["provenance"]["section"]) for c in chunks]
    unchanged = Counter(row[1] for row in old) & Counter(row[1] for row in new)

    def unmatched(rows):
        remaining = unchanged.copy()
        groups = Counter()
        for _, digest, kind, section in rows:
            if remaining[digest]:
                remaining[digest] -= 1
            else:
                groups[kind, section] += 1
        return groups

    same = sum(unchanged.values())
    modified = sum((unmatched(old) & unmatched(new)).values())
    new_ids = {row[0] for row in new}
    obsolete = [row[0] for row in old if row[0] not in new_ids]
    return {"unchanged": same, "modified": modified, "added": len(new) - same - modified,
            "removed_content": len(old) - same - modified, "obsolete": len(obsolete), "obsolete_ids": obsolete}


def deleted_occurrences(conn, study_id, family_id) -> list[str]:
    """Report candidates for future deactivation without changing the index or deleting history."""
    return [row[0] for row in conn.execute("""
        SELECT DISTINCT o.occurrence_id::text FROM embedding.revision_occurrences o
        JOIN embedding.revision_jobs j ON j.id=o.job_id
        JOIN ingestion.versions v ON v.id=j.version_id
        JOIN ingestion.documents d USING (study_id, family_id)
        WHERE v.study_id=%s AND v.family_id=%s AND d.deleted_at IS NOT NULL ORDER BY 1
        """, (study_id, family_id))]


def _finish(conn, claim, profile, chunks, cache):
    with conn.transaction(), conn.cursor() as cursor:
        _require_claim(conn, claim)
        delta = _chunk_delta(conn, claim, profile, chunks)
        cursor.executemany("""
            INSERT INTO embedding.revision_occurrences
              (job_id, occurrence_id, content_sha256, cache_key, ordinal, provenance)
            VALUES (%s,%s,%s,%s,%s,%s)
            """, ((claim.job_id, c["occurrence_id"], c["content_sha256"], cache.key_for_content(c["content_sha256"]),
                   ordinal, Jsonb(c["provenance"])) for ordinal, c in enumerate(chunks)))
        # The FK requires the vector for every occurrence before the same transaction can become ready.
        conn.execute("""
            UPDATE embedding.revision_jobs SET status='ready', occurrence_count=%s, ready_at=clock_timestamp(),
                lease_token=NULL, lease_until=NULL
            WHERE id=%s
            """, (len(chunks), claim.job_id))
        return delta


def _fail(conn, claim, error):
    with conn.transaction():
        _require_claim(conn, claim)
        conn.execute("""
            UPDATE embedding.revision_jobs SET status='failed', error=%s, lease_token=NULL, lease_until=NULL
            WHERE id=%s
            """, (str(error)[:2000], claim.job_id))


def process_family(conn, study_id, family_id, tokenizer, embedder, *, lease_seconds=1800, batch_sizes=None):
    """Chunk the desired extracted revision, embed cache misses and stage its occurrences."""
    if not conn.autocommit or lease_seconds <= 0:
        raise ValueError("Use an autocommit connection and a positive lease duration")
    backend = embedder.device.type
    profile = profile_fingerprint(embedder.config, backend, tokenizer.config.fingerprint)
    status, claim = claim_revision(conn, study_id, family_id, profile, lease_seconds)
    if claim is None:
        if status == "deleted":
            obsolete = deleted_occurrences(conn, study_id, family_id)
            return {"status": status, "obsolete": len(obsolete), "obsolete_ids": obsolete}
        if status == "unchanged":
            row = conn.execute("""
                SELECT version_id, occurrence_count FROM embedding.indexing_candidates
                WHERE study_id=%s AND family_id=%s AND profile_sha256=%s
                """, (study_id, family_id, profile)).fetchone()
            if row is None:
                return {"status": "superseded_or_lease_lost"}
            return {"status": status, "version_id": row[0], "unchanged": row[1], "modified": 0,
                    "added": 0, "obsolete": 0, "gpu_computations_avoided": row[1]}
        return {"status": status}

    stats = BatchStats()
    cache = EmbeddingCache(conn, embedder.config, backend=backend)
    try:
        plan = chunk_document(claim.bundle, claim.record, tokenizer, revision_fingerprint=claim.fingerprint)
        if plan["status"] != "complete" or not plan["chunks"]:
            errors = plan["validation"]["errors"]
            raise ValueError(f"Revision has no complete chunk plan: {errors}")
        chunks = plan["chunks"]
        renew_claim(conn, claim, lease_seconds)
        next_renewal = monotonic() + lease_seconds / 3
        for _ in embed_chunks(chunks, embedder, stats=stats, batch_sizes=batch_sizes, cache=cache):
            if monotonic() >= next_renewal:
                renew_claim(conn, claim, lease_seconds)
                next_renewal = monotonic() + lease_seconds / 3
        if stats.completed != len(chunks):
            raise RuntimeError("The worker did not complete every occurrence")
        delta = _finish(conn, claim, profile, chunks, cache)
    except LeaseLost:
        return {"status": "superseded_or_lease_lost", "version_id": claim.version_id, "stats": asdict(stats)}
    except Exception as error:
        try:
            _fail(conn, claim, error)
        except LeaseLost:
            return {"status": "superseded_or_lease_lost", "version_id": claim.version_id, "stats": asdict(stats)}
        return {"status": "failed", "version_id": claim.version_id, "error": str(error), "stats": asdict(stats)}
    return {"status": "ready", "version_id": claim.version_id, "job_id": claim.job_id,
            **delta, "stats": asdict(stats),
            "cache_hit_rate": stats.cache_hits / len(chunks), "gpu_computations_avoided": len(chunks) - stats.cache_misses}
