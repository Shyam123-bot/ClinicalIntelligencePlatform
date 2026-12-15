"""Validate dense embeddings against saved chunk plans in a read-only PostgreSQL snapshot."""

import argparse
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic

from dotenv import load_dotenv
import numpy as np
import psycopg

from chunking.schema import DocumentMetadata, occurrence_id

from .batch import iter_validated_plans
from .cache import EmbeddingCache, NORM_TOLERANCE, configuration_fingerprint
from .config import EmbeddingConfig
from .incremental import profile_fingerprint, registered_plan_version


@dataclass
class Audit:
    counts: Counter = field(default_factory=Counter)
    errors: Counter = field(default_factory=Counter)
    examples: list[dict] = field(default_factory=list)
    norm_min: float = float("inf")
    norm_max: float = 0.0

    def error(self, code, document, occurrence=None):
        self.errors[code] += 1
        if len(self.examples) < 100:
            self.examples.append({"code": code, "document_id": document, "occurrence_id": occurrence})


def _check_vector(row, expected_key, digest, config, fingerprint, audit, document, identifier):
    key, stored_digest, name, revision, stored_fingerprint, dimensions, dtype, data = row
    before = sum(audit.errors.values())
    if key != expected_key:
        audit.error("wrong_cache_key", document, identifier)
    if data is None:
        audit.error("missing_vector", document, identifier)
        return
    audit.counts["vectors_checked"] += 1
    if stored_digest != bytes.fromhex(digest):
        audit.error("vector_content_hash_mismatch", document, identifier)
    if (name, revision) != (config.model_name, config.model_revision):
        audit.error("model_identity_mismatch", document, identifier)
    if stored_fingerprint != fingerprint:
        audit.error("embedding_configuration_mismatch", document, identifier)
    expected_dtype = np.dtype("<f2" if config.precision == "fp16" else "<f4")
    if dimensions != config.dimensions:
        audit.error("wrong_dimensions", document, identifier)
    if dtype != expected_dtype.name:
        audit.error("wrong_dtype", document, identifier)
    if len(data) != config.dimensions * expected_dtype.itemsize:
        audit.error("wrong_byte_length", document, identifier)
    if dimensions != config.dimensions or dtype != expected_dtype.name or len(data) != dimensions * expected_dtype.itemsize:
        return
    vector = np.frombuffer(data, dtype=expected_dtype)
    if not np.isfinite(vector).all():
        audit.error("nonfinite_vector", document, identifier)
        return
    norm = float(np.linalg.norm(vector.astype(np.float64)))
    audit.norm_min = min(audit.norm_min, norm)
    audit.norm_max = max(audit.norm_max, norm)
    if abs(norm - 1) > NORM_TOLERANCE:
        audit.error("invalid_norm", document, identifier)
    if sum(audit.errors.values()) == before:
        audit.counts["valid_vectors"] += 1


def _check_occurrences(conn, job_id, plan, config, cache, fingerprint, batch_size, audit):
    document = DocumentMetadata(**plan["document"])
    doc_id = document.document_id
    chunking = plan["chunking_config_fingerprint"]
    with conn.cursor(name="embedding_validation_occurrences", binary=True) as cursor:
        cursor.itersize = batch_size
        cursor.execute("""
            SELECT o.ordinal, o.occurrence_id::text, o.content_sha256, o.provenance,
                   count(*) OVER (PARTITION BY o.occurrence_id), o.cache_key, e.content_sha256,
                   e.model_name, e.model_revision, e.configuration_sha256, e.dimensions, e.dtype, e.vector
            FROM embedding.revision_occurrences o
            LEFT JOIN embedding.dense_embeddings e ON e.cache_key=o.cache_key
            WHERE o.job_id=%s ORDER BY o.ordinal, o.occurrence_id
            """, (job_id,))
        rows = iter(cursor)
        row = next(rows, None)
        for ordinal, chunk in enumerate(plan["chunks"]):
            identifier = chunk["occurrence_id"]
            digest = sha256(chunk["text"].encode("utf-8")).hexdigest()
            source = chunk["provenance"]
            if digest != chunk["content_sha256"]:
                audit.error("plan_content_hash_mismatch", doc_id, identifier)
            if (identifier != occurrence_id(document, chunking, source["source_locations"],
                                            source.get("table_rows"), ordinal)
                    or source["ordinal"] != ordinal or source["chunking_config_fingerprint"] != chunking
                    or any(source.get(key) != value for key, value in plan["document"].items())):
                audit.error("invalid_saved_occurrence", doc_id, identifier)
            while row is not None and row[0] < ordinal:
                audit.error("unexpected_occurrence", doc_id, row[1])
                row = next(rows, None)
            if row is None or row[0] != ordinal:
                audit.error("missing_occurrence", doc_id, identifier)
                continue
            _, stored_id, stored_digest, provenance, occurrences, *vector_row = row
            if occurrences > 1:
                audit.error("duplicate_occurrence_id", doc_id, stored_id)
            if stored_id != identifier:
                audit.error("occurrence_id_mismatch", doc_id, identifier)
            if stored_digest != digest:
                audit.error("occurrence_content_hash_mismatch", doc_id, identifier)
            if provenance != source:
                audit.error("provenance_mismatch", doc_id, identifier)
            _check_vector(vector_row, cache.key_for_content(digest), digest, config, fingerprint, audit, doc_id, identifier)
            row = next(rows, None)
        while row is not None:
            audit.error("unexpected_occurrence", doc_id, row[1])
            row = next(rows, None)


def _check_publication(conn, audit, batch_size, document_ids):
    params = (sorted(document_ids) if document_ids is not None else None,)
    with conn.cursor(name="embedding_validation_publication") as cursor:
        cursor.itersize = batch_size
        cursor.execute("""
            WITH scope(ids) AS (VALUES (%s::text[])), expected AS (
                SELECT j.id AS job_id, v.id AS version_id, d.study_id, d.family_id, j.profile_sha256, j.occurrence_count
                FROM embedding.revision_jobs j
                JOIN ingestion.versions v ON v.id=j.version_id
                JOIN ingestion.documents d ON d.desired_version_id=v.id
                WHERE j.status='ready' AND v.present AND d.deleted_at IS NULL
                  AND (v.status='extracted' OR j.saved_plan_sha256 IS NOT NULL)
            )
            SELECT CASE WHEN c.job_id IS NULL THEN 'missing_indexing_candidate' ELSE 'unsafe_indexing_candidate' END,
                   v.document_id
            FROM expected e FULL JOIN embedding.indexing_candidates c
              USING (job_id, version_id, study_id, family_id, profile_sha256, occurrence_count)
            LEFT JOIN ingestion.versions v ON v.id=coalesce(e.version_id, c.version_id)
            CROSS JOIN scope
            WHERE (e.job_id IS NULL OR c.job_id IS NULL) AND (scope.ids IS NULL OR v.document_id=ANY(scope.ids))
            UNION ALL
            SELECT 'active_revision_without_complete_ready_job', v.document_id
            FROM ingestion.documents d JOIN ingestion.versions v ON v.id=d.active_version_id
            CROSS JOIN scope
            WHERE (scope.ids IS NULL OR v.document_id=ANY(scope.ids)) AND NOT EXISTS (
                SELECT 1 FROM embedding.revision_jobs j
                WHERE j.version_id=v.id AND j.status='ready'
                  AND (v.status='extracted' OR j.saved_plan_sha256 IS NOT NULL)
                  AND j.occurrence_count=(SELECT count(*) FROM embedding.revision_occurrences o WHERE o.job_id=j.id)
            )
            """, params)
        for code, doc_id in cursor:
            audit.error(code, doc_id)


def validate(conn, root, config, backend, *, batch_size=256, document_ids=None):
    if not conn.autocommit or not 1 <= batch_size <= 4096:
        raise ValueError("Use an autocommit connection and a validation batch size from 1 to 4096")
    started = monotonic()
    fingerprint = bytes.fromhex(configuration_fingerprint(config, backend))
    cache = EmbeddingCache(conn, config, backend=backend)
    audit = Audit()
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        for plan in iter_validated_plans(root, document_ids):
            doc_id = plan["document"]["document_id"]
            document_errors = sum(audit.errors.values())
            expected = len(plan["chunks"])
            audit.counts.update({"documents": 1, "required_occurrences": expected})
            try:
                version = registered_plan_version(conn, plan)
            except ValueError:
                audit.error("registry_metadata_mismatch", doc_id)
                continue
            if version is None or not version[2]:
                audit.error("unregistered_or_removed_revision", doc_id)
                continue
            profile = profile_fingerprint(config, backend, plan["chunking_config_fingerprint"])
            job = conn.execute("""
                SELECT id, status, occurrence_count, saved_plan_sha256 FROM embedding.revision_jobs
                WHERE version_id=%s AND profile_sha256=%s
                """, (version[0], profile)).fetchone()
            if job is None:
                audit.error("missing_embedding_job", doc_id)
                continue
            job_id, status, count, digest = job
            if status == "ready":
                audit.counts["ready_revisions"] += 1
            if status != "ready" or not expected or count != expected:
                audit.error("incomplete_revision", doc_id)
            if digest is not None and digest != plan["output_sha256"]:
                audit.error("saved_plan_fingerprint_mismatch", doc_id)
            before = sum(audit.errors.values())
            _check_occurrences(conn, job_id, plan, config, cache, fingerprint, batch_size, audit)
            if status == "ready" and sum(audit.errors.values()) != before:
                audit.error("invalid_ready_revision", doc_id)
            if sum(audit.errors.values()) == document_errors:
                audit.counts["documents_validated"] += 1
        _check_publication(conn, audit, batch_size, document_ids)
    counts = {name: audit.counts[name] for name in
              ("documents", "documents_validated", "required_occurrences", "ready_revisions", "vectors_checked", "valid_vectors")}
    return {**counts, "model_revision": config.model_revision, "configuration_sha256": fingerprint.hex(),
            "norm_tolerance": NORM_TOLERANCE,
            "norm_min": audit.norm_min if np.isfinite(audit.norm_min) else None,
            "norm_max": audit.norm_max if np.isfinite(audit.norm_min) else None,
            "error_count": sum(audit.errors.values()), "errors": dict(audit.errors), "examples": audit.examples,
            "elapsed_seconds": round(monotonic() - started, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=Path("data/chunks"))
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda",
                        help="Backend used to generate embeddings. No model or accelerator is needed to validate them.")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--document", action="append", help="Limit to selected document IDs")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    load_dotenv()
    if not (dsn := os.getenv("DATABASE_URL")):
        parser.error("Set DATABASE_URL to the target PostgreSQL connection string")
    try:
        config = EmbeddingConfig(device=args.device, precision=args.precision)
        with psycopg.connect(dsn, autocommit=True) as conn:
            report = validate(conn, args.chunks, config, args.device, batch_size=args.batch_size,
                              document_ids=set(args.document) if args.document else None)
    except (OSError, ValueError, KeyError, psycopg.Error) as error:
        parser.exit(2, f"Embedding validation failed: {error}\n")
    print(json.dumps(report, indent=2))
    return int(report["error_count"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
