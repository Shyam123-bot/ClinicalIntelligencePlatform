"""Coordinate staged Qdrant generations with authoritative PostgreSQL publication."""

from dataclasses import dataclass
from pathlib import Path
import re
from uuid import UUID, uuid4

import numpy as np
from psycopg import Connection
from qdrant_client import QdrantClient, models

from .collection import DENSE, SPARSE
from .points import batches
from .upsert import TEST_COLLECTION_PREFIX


def _require_test_collection(name: str) -> None:
    if not re.fullmatch(TEST_COLLECTION_PREFIX + r"[a-f0-9]{32}", name):
        raise ValueError("Publication testing requires a disposable indexing collection")


@dataclass(frozen=True)
class Generation:
    generation: UUID
    token: UUID
    study_id: str
    family_id: str
    version_id: int
    collection: str
    expected_count: int
    previous_generation: UUID | None


def migrate(conn: Connection) -> None:
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('indexing.publication'))")
        conn.execute(Path(__file__).with_name("001_publication.sql").read_text(encoding="utf-8"))


def _lock_document(conn, study: str, family: str):
    return conn.execute("""
        SELECT desired_version_id, deleted_at FROM ingestion.documents
        WHERE study_id=%s AND family_id=%s FOR UPDATE
        """, (study, family)).fetchone()


def _switch_pointer(conn, study: str, family: str, target: UUID, expected: UUID | None) -> None:
    if expected is None:
        row = conn.execute("""
            INSERT INTO indexing.publications (study_id, family_id, generation) VALUES (%s,%s,%s)
            ON CONFLICT (study_id, family_id) DO NOTHING RETURNING generation
            """, (study, family, target)).fetchone()
    else:
        row = conn.execute("""
            UPDATE indexing.publications SET generation=%s
            WHERE study_id=%s AND family_id=%s AND generation=%s RETURNING generation
            """, (target, study, family, expected)).fetchone()
    if row is None:
        raise ValueError("Active generation changed before publication")


def begin(conn: Connection, study: str, family: str, version: int, collection: str,
          count: int, source_sha256: str) -> Generation | None:
    _require_test_collection(collection)
    with conn.transaction():
        document = _lock_document(conn, study, family)
        if document != (version, None):
            raise ValueError("Revision is not the current desired document")
        head = conn.execute("""
            SELECT p.generation, g.version_id, g.status, g.collection, g.source_sha256
            FROM indexing.publications p JOIN indexing.generations g ON g.generation=p.generation
            WHERE p.study_id=%s AND p.family_id=%s
            """, (study, family)).fetchone()
        if head and head[1:] == (version, "published", collection, source_sha256):
            return None
        previous = head[0] if head else None
        token, generation = uuid4(), uuid4()
        conn.execute("""
            INSERT INTO indexing.generations
            (generation, study_id, family_id, version_id, collection, expected_count, source_sha256, worker_token,
             previous_generation, status)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,'staged')
            """, (generation, study, family, version, collection, count, source_sha256, token, previous))
    return Generation(generation, token, study, family, version, collection, count, previous)


def generation_filter(generation: UUID, *, eligible: bool | None = None) -> models.Filter:
    conditions = [models.FieldCondition(key="index_generation", match=models.MatchValue(value=str(generation)))]
    if eligible is not None:
        conditions.append(models.FieldCondition(key="publication_eligible", match=models.MatchValue(value=eligible)))
    return models.Filter(must=conditions)


def load_generation(conn: Connection, generation: UUID, token: UUID) -> Generation:
    """Reopen a job using the generation ID and worker token from its original claim."""
    row = conn.execute("""
        SELECT study_id, family_id, version_id, collection, expected_count, previous_generation
        FROM indexing.generations WHERE generation=%s AND worker_token=%s
        """, (generation, token)).fetchone()
    if row is None:
        raise ValueError("Generation or worker token does not match")
    return Generation(generation, token, *row)


def validate_staged(conn: Connection, client: QdrantClient, job: Generation, expected_points) -> None:
    """Compare every staged payload and vector against the independently assembled point stream."""
    _require_test_collection(job.collection)
    seen = 0
    for group in batches(expected_points, 128):
        stored = {str(row.id): row for row in client.retrieve(job.collection, [str(p.id) for p in group],
                                                               with_payload=True, with_vectors=True)}
        if len(stored) != len(group):
            raise ValueError("Staged generation has missing or duplicate points")
        for point in group:
            row = stored.get(str(point.id))
            if row is None or row.payload != point.payload or row.payload.get("publication_eligible") is not False:
                raise ValueError(f"Staged payload mismatch for {point.id}")
            if (row.payload.get("revision_id") != job.version_id
                    or row.payload.get("study_id") != job.study_id or row.payload.get("family_id") != job.family_id
                    or row.payload.get("index_generation") != str(job.generation)
                    or set(row.vector) != {DENSE, SPARSE}):
                raise ValueError("Staged point revision or vector names disagree")
            expected_sparse = point.vector[SPARSE]
            actual_sparse = row.vector[SPARSE]
            if (expected_sparse.indices != actual_sparse.indices
                    or len(expected_sparse.values) != len(actual_sparse.values)
                    or any(abs(a - b) > 1e-6 for a, b in zip(expected_sparse.values, actual_sparse.values))):
                raise ValueError("Staged sparse vector mismatch")
            original = np.asarray(point.vector[DENSE], dtype=np.float64)
            actual = np.asarray(row.vector[DENSE], dtype=np.float64)
            norm = np.linalg.norm(original)
            if (original.shape != (1024,) or actual.shape != (1024,) or not np.isfinite(original).all()
                    or not np.isfinite(actual).all()
                    or not norm or np.max(np.abs(actual - original / norm)) > 0.00025):
                raise ValueError("Staged dense vector mismatch")
            seen += 1
    if (seen != job.expected_count or
            client.count(job.collection, count_filter=generation_filter(job.generation), exact=True).count != seen):
        raise ValueError("Staged generation is incomplete")
    with conn.transaction():
        row = conn.execute("""
            UPDATE indexing.generations SET status='validated'
            WHERE generation=%s AND worker_token=%s AND status='staged'
              AND expected_count=%s AND version_id=%s AND collection=%s AND study_id=%s AND family_id=%s
            RETURNING generation
            """, (job.generation, job.token, seen, job.version_id, job.collection, job.study_id, job.family_id)).fetchone()
        if row is None:
            raise ValueError("Generation is stale or no longer staged")


def publish(conn: Connection, client: QdrantClient, job: Generation, expected: UUID | None) -> None:
    """Prepare remote eligibility, then atomically switch the authoritative PostgreSQL pointer."""
    _require_test_collection(job.collection)
    with conn.transaction():
        document = _lock_document(conn, job.study_id, job.family_id)
        pointer = conn.execute("""
            SELECT generation FROM indexing.publications WHERE study_id=%s AND family_id=%s
            """, (job.study_id, job.family_id)).fetchone()
        active = pointer[0] if pointer else None
        row = conn.execute("""
            SELECT status, worker_token, previous_generation, collection, expected_count FROM indexing.generations
            WHERE generation=%s AND study_id=%s AND family_id=%s AND version_id=%s FOR UPDATE
            """, (job.generation, job.study_id, job.family_id, job.version_id)).fetchone()
        binding = (job.token, expected, job.collection, job.expected_count)
        if document and document[1] is None and active == job.generation and row == ("published", *binding):
            return
        if (document != (job.version_id, None) or active != expected or row != ("validated", *binding)
                or job.previous_generation != expected):
            raise ValueError("Publication rejected because the revision, worker or active generation changed")
        update = client.set_payload(job.collection, {"publication_eligible": True},
                                    points=generation_filter(job.generation), wait=True)
        if update.status != models.UpdateStatus.COMPLETED:
            raise RuntimeError("Qdrant eligibility update did not complete")
        total = client.count(job.collection, count_filter=generation_filter(job.generation), exact=True).count
        eligible = client.count(job.collection, count_filter=generation_filter(job.generation, eligible=True),
                                exact=True).count
        if total != job.expected_count or eligible != total:
            raise ValueError("Qdrant eligible point count differs from validated count")
        _switch_pointer(conn, job.study_id, job.family_id, job.generation, expected)
        if expected is not None:
            conn.execute("UPDATE indexing.generations SET status='retired' WHERE generation=%s AND status='published'",
                         (expected,))
        conn.execute("UPDATE indexing.generations SET status='published' WHERE generation=%s", (job.generation,))


def retrieval_scope(conn: Connection, study: str, family: str,
                    allowed_scopes: set[str]) -> tuple[str, models.Filter, models.SearchParams]:
    if not allowed_scopes:
        raise ValueError("At least one authorized access scope is required")
    rows = conn.execute("""
        SELECT p.family_id, g.version_id, g.generation, g.collection
        FROM indexing.publications p
        JOIN indexing.generations g ON g.generation=p.generation AND g.status='published'
        JOIN ingestion.documents d ON (d.study_id,d.family_id)=(p.study_id,p.family_id)
        WHERE p.study_id=%s AND d.deleted_at IS NULL
        """, (study,)).fetchall()
    target = next((row for row in rows if row[0] == family), None)
    if target is None:
        raise ValueError("No published generation for this document")
    _, version, generation, collection = target
    shared = [
        models.FieldCondition(key="study_id", match=models.MatchValue(value=study)),
        models.FieldCondition(key="publication_eligible", match=models.MatchValue(value=True)),
        models.FieldCondition(key="access_scope", match=models.MatchAny(any=sorted(allowed_scopes))),
    ]
    result_filter = models.Filter(must=[
        *shared,
        models.FieldCondition(key="family_id", match=models.MatchValue(value=family)),
        models.FieldCondition(key="revision_id", match=models.MatchValue(value=version)),
        models.FieldCondition(key="index_generation", match=models.MatchValue(value=str(generation))),
    ])
    corpus = models.Filter(must=[*shared, models.FieldCondition(
        key="index_generation",
        match=models.MatchAny(any=sorted(str(row[2]) for row in rows if row[3] == collection)),
    )])
    return collection, result_filter, models.SearchParams(idf=models.IdfCorpusParams(corpus=corpus))


def retrieval_filter(conn: Connection, study: str, family: str, allowed_scopes: set[str]) -> models.Filter:
    return retrieval_scope(conn, study, family, allowed_scopes)[1]


def rollback(conn: Connection, client: QdrantClient, study: str, family: str,
             target: UUID, expected: UUID) -> None:
    """Restore a retained, validated generation with a compare-and-swap."""
    with conn.transaction():
        document = _lock_document(conn, study, family)
        pointer = conn.execute("""
            SELECT generation FROM indexing.publications WHERE study_id=%s AND family_id=%s
            """, (study, family)).fetchone()
        row = conn.execute("""
            SELECT status, collection, expected_count FROM indexing.generations
            WHERE generation=%s AND study_id=%s AND family_id=%s FOR UPDATE
            """, (target, study, family)).fetchone()
        if document is None or document[1] is not None or pointer != (expected,) or row is None or row[0] != "retired":
            raise ValueError("Rollback target or current publication changed")
        _require_test_collection(row[1])
        if client.count(row[1], count_filter=generation_filter(target, eligible=True), exact=True).count != row[2]:
            raise ValueError("Rollback generation is no longer complete")
        _switch_pointer(conn, study, family, target, expected)
        conn.execute("UPDATE indexing.generations SET status='retired' WHERE generation=%s AND status='published'",
                     (expected,))
        conn.execute("UPDATE indexing.generations SET status='published' WHERE generation=%s", (target,))


def retire_deleted(conn: Connection, study: str, family: str) -> None:
    """Remove a deleted family's authoritative pointer before remote cleanup."""
    with conn.transaction():
        document = _lock_document(conn, study, family)
        if document is None or document[1] is None:
            raise ValueError("Family is not deleted")
        row = conn.execute("""
            DELETE FROM indexing.publications WHERE study_id=%s AND family_id=%s RETURNING generation
            """, (study, family)).fetchone()
        if row is not None:
            conn.execute("UPDATE indexing.generations SET status='retired' WHERE generation=%s", row)


def mark_failed(conn: Connection, job: Generation) -> None:
    with conn.transaction():
        updated = conn.execute("""
            UPDATE indexing.generations SET status='failed'
            WHERE generation=%s AND worker_token=%s AND status IN ('staged','validated') RETURNING generation
            """, (job.generation, job.token)).fetchone()
        if updated is None:
            raise ValueError("Generation cannot be marked failed by this worker")


def cleanup(conn: Connection, client: QdrantClient, generation: UUID) -> None:
    """Delete retired or failed points while preventing a concurrent rollback."""
    with conn.transaction():
        family = conn.execute("""
            SELECT study_id, family_id FROM indexing.generations WHERE generation=%s
            """, (generation,)).fetchone()
        if family is None:
            raise ValueError("Unknown indexing generation")
        _lock_document(conn, *family)
        row = conn.execute("""
            SELECT status, collection FROM indexing.generations WHERE generation=%s FOR UPDATE
            """, (generation,)).fetchone()
        if row is None or row[0] not in ("retired", "failed"):
            raise ValueError("Only retired or failed generations can be cleaned up")
        _require_test_collection(row[1])
        result = client.delete(row[1], points_selector=generation_filter(generation), wait=True)
        if (result.status != models.UpdateStatus.COMPLETED
                or client.count(row[1], count_filter=generation_filter(generation), exact=True).count):
            raise RuntimeError("Qdrant cleanup did not complete")
