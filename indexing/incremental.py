"""Stage a ready registry revision using the dense cache and an append-only BM25 vocabulary."""

from hashlib import sha256
from pathlib import Path

from psycopg.types.json import Jsonb
from qdrant_client import models

from chunking.pipeline import input_fingerprint
from chunking.saved import iter_validated_plans
from embedding.cache import EmbeddingCache, profile_fingerprint
from ingestion.contracts import ChunkOccurrence

from .collection import DENSE, SPARSE
from .incremental_bm25 import FrozenVocabulary
from .payload import PAYLOAD_VERSION, build_payload, read_registry_revisions
from .points import DENSE_BACKEND, DENSE_CONFIG, SparseBundle, batches, dense_batch, point_id
from .publication import Generation, begin, publish, retire_deleted, validate_staged
from .sparse import Candidate
from .upsert import upload_staged


def _load_ready(conn, root, study, family):
    head = conn.execute("""
        SELECT d.desired_version_id, d.deleted_at, v.document_id, v.fingerprint
        FROM ingestion.documents d
        LEFT JOIN ingestion.versions v ON v.id=d.desired_version_id AND v.present
        WHERE d.study_id=%s AND d.family_id=%s
        """, (study, family)).fetchone()
    if head is None:
        raise ValueError("Unknown document family")
    version, deleted, document, revision_fingerprint = head
    if deleted is not None:
        return None
    if document is None:
        raise ValueError("Desired revision is unavailable")
    plan, = iter_validated_plans(root, {document})
    config = plan["chunking_config_fingerprint"]
    profile = profile_fingerprint(DENSE_CONFIG, DENSE_BACKEND, config)
    row = conn.execute("""
        SELECT c.job_id, c.occurrence_count, j.saved_plan_sha256
        FROM embedding.indexing_candidates c JOIN embedding.revision_jobs j ON j.id=c.job_id
        WHERE c.version_id=%s AND c.profile_sha256=%s
        """, (version, profile)).fetchone()
    if (row is None or row[1] != len(plan["chunks"])
            or row[2] not in (None, plan["output_sha256"])):
        raise ValueError("Desired revision has no matching ready embedding job")
    if (plan["document"]["study_id"], plan["document"]["family_id"], plan["document"]["revision_fingerprint"]) != (
            study, family, revision_fingerprint):
        raise ValueError("Saved plan differs from the desired revision")
    anchors = ",".join(f"{i}:{chunk['occurrence_id']}:{chunk['content_sha256']}"
                       for i, chunk in enumerate(plan["chunks"]))
    candidate = Candidate(document, study, family, version, row[0], revision_fingerprint, profile,
                          row[2], row[1], sha256(anchors.encode()).hexdigest())
    return plan, candidate


def _vocabulary(conn, collection, bundle, chunks):
    with conn.transaction():
        seed = FrozenVocabulary.from_snapshot(bundle.model)
        conn.execute("""
            INSERT INTO indexing.vocabularies (collection,seed_sha256,metadata) VALUES (%s,%s,%s)
            ON CONFLICT (collection) DO NOTHING
            """, (collection, bundle.snapshot_sha256, Jsonb(seed.metadata())))
        fingerprint, metadata = conn.execute("""
            SELECT seed_sha256, metadata FROM indexing.vocabularies WHERE collection=%s FOR UPDATE
            """, (collection,)).fetchone()
        if fingerprint != bundle.snapshot_sha256:
            raise ValueError("Collection is bound to a different BM25 epoch")
        vocabulary = FrozenVocabulary.from_metadata(metadata)
        extended = vocabulary.extend(chunk.text for chunk in chunks)
        if extended != vocabulary:
            conn.execute("UPDATE indexing.vocabularies SET metadata=%s WHERE collection=%s",
                         (Jsonb(extended.metadata()), collection))
        return extended


def prepare_revision(conn, root: Path, bundle: SparseBundle, study: str, family: str,
                     collection: str) -> tuple[str, Generation | None]:
    loaded = _load_ready(conn, root, study, family)
    if loaded is None:
        retire_deleted(conn, study, family)
        return "deleted", None
    plan, candidate = loaded
    source = _source_fingerprint(plan, candidate, bundle)
    job = begin(conn, study, family, candidate.version_id, collection, candidate.occurrence_count, source)
    if job is None:
        return "unchanged", None
    return ("new" if job.previous_generation is None else "modified"), job


def _source_fingerprint(plan, candidate, bundle):
    return index_source_fingerprint(plan["output_sha256"], candidate.profile_sha256,
                                    candidate.job_id, bundle.snapshot_sha256)


def index_source_fingerprint(plan_sha256, profile, job_id, epoch):
    return input_fingerprint({"plan": plan_sha256, "embedding_profile": profile,
                              "embedding_job": job_id, "bm25_epoch": epoch,
                              "payload_version": PAYLOAD_VERSION})


def _points(conn, job, plan, candidate, chunks, vocabulary, batch_size):
    revision = read_registry_revisions(conn, [job.version_id])[job.version_id]
    cache = EmbeddingCache(conn, DENSE_CONFIG, backend=DENSE_BACKEND)
    generation = str(job.generation)
    for group in batches(enumerate(chunks), batch_size):
        items = [(candidate, ordinal, chunk) for ordinal, chunk in group]
        dense = dense_batch(conn, cache, items)
        for _, ordinal, chunk in items:
            if (chunk.provenance["ordinal"] != ordinal
                    or chunk.provenance["chunking_config_fingerprint"] != plan["chunking_config_fingerprint"]):
                raise ValueError("Chunk indexing provenance differs from the saved plan")
            yield models.PointStruct(
                id=point_id(generation, chunk.occurrence_id),
                payload=build_payload(chunk, revision, generation=generation),
                vector={DENSE: dense[chunk.content_sha256].tolist(),
                        SPARSE: models.SparseVector(**vocabulary.document_vector(chunk.text))},
            )


def index_revision(conn, client, root: Path, bundle: SparseBundle, job: Generation, *,
                   checkpoint: Path, target_sha256: str, batch_size: int = 128,
                   publish_now: bool = True) -> str:
    """Resume the same job after a lost response or process interruption."""
    row = conn.execute("""
        SELECT status, source_sha256 FROM indexing.generations
        WHERE generation=%s AND worker_token=%s AND version_id=%s AND collection=%s
          AND study_id=%s AND family_id=%s AND expected_count=%s
          AND previous_generation IS NOT DISTINCT FROM %s
        """, (job.generation, job.token, job.version_id, job.collection, job.study_id, job.family_id,
              job.expected_count, job.previous_generation)).fetchone()
    if row is None or row[0] not in ("staged", "validated", "published"):
        raise ValueError("Indexing generation is stale or unavailable")
    if row[0] == "published":
        return "published"
    loaded = _load_ready(conn, root, job.study_id, job.family_id)
    if loaded is None or loaded[1].version_id != job.version_id:
        raise ValueError("Indexing revision has been superseded or deleted")
    plan, candidate = loaded
    if row[1] != _source_fingerprint(plan, candidate, bundle):
        raise ValueError("Ready indexing inputs changed after the generation was reserved")
    if row[0] == "staged":
        chunks = [ChunkOccurrence(**chunk) for chunk in plan["chunks"]]
        vocabulary = _vocabulary(conn, job.collection, bundle, chunks)
        points = _points(conn, job, plan, candidate, chunks, vocabulary, batch_size)
        upload_staged(client, job.collection, points, generation=str(job.generation), source_sha256=row[1],
                      target_sha256=target_sha256, checkpoint=checkpoint, expected_count=job.expected_count,
                      batch_size=batch_size)
        validate_staged(conn, client, job, _points(conn, job, plan, candidate, chunks, vocabulary, batch_size))
    if publish_now:
        publish(conn, client, job, job.previous_generation)
        return "published"
    return "validated"
