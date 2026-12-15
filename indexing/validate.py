"""Audit the index against PostgreSQL in bounded batches using read-only calls."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sqlite3
from time import perf_counter
from uuid import UUID, uuid4

from dotenv import load_dotenv
import numpy as np
import psycopg
from qdrant_client import models
from qdrant_client.http.exceptions import ApiException

from chunking.saved import iter_validated_plans
from embedding.cache import EmbeddingCache, profile_fingerprint
from ingestion.contracts import ChunkOccurrence

from .collection import COLLECTION, DENSE, SPARSE, validate_collection
from .config import QdrantSettings
from .incremental import index_source_fingerprint
from .incremental_bm25 import FrozenVocabulary, tokenize
from .payload import build_payload, read_registry_revisions
from .payload_indexes import validate_payload_indexes
from .points import DENSE_BACKEND, DENSE_CONFIG, point_id
from .publication import generation_filter, retrieval_scope


@dataclass
class Findings:
    counts: Counter = field(default_factory=Counter)
    errors: Counter = field(default_factory=Counter)
    warnings: Counter = field(default_factory=Counter)
    examples: list = field(default_factory=list)

    def add(self, code, *, point=None, generation=None, detail=None, warning=False, count=1):
        (self.warnings if warning else self.errors)[code] += count
        if len(self.examples) < 100:
            self.examples.append({"code": code, "point_id": str(point) if point is not None else None,
                                  "generation": generation, "detail": detail, "warning": warning})


def _job_for_generation(conn, revision, source, epoch, chunks):
    jobs = conn.execute("""
        SELECT id, profile_sha256, saved_plan_sha256, occurrence_count FROM embedding.revision_jobs
        WHERE version_id=%s AND status='ready'
        """, (revision.id,)).fetchall()
    for job, profile, plan_hash, expected in jobs:
        if plan_hash is None:
            plan, = iter_validated_plans(chunks, {revision.document.document_id})
            plan_hash = plan["output_sha256"]
        if index_source_fingerprint(plan_hash, profile, job, epoch) == source:
            return job, profile, expected
    raise ValueError("No ready embedding job matches the generation fingerprint")


def _audit_point(report, row, occurrence, digest, provenance, revision, generation, status, dense, vocabulary, terms):
    report.counts["compared_points"] += 1
    payload = row.payload or {}
    location = {"point": row.id, "generation": generation}
    eligible = payload.get("publication_eligible")
    if (status == "published" and eligible is not True
            or status in ("staged", "failed") and eligible is not False):
        report.add("incorrect_eligibility", **location)
    if status == "validated" and eligible is True:
        report.add("prepared_without_publication", warning=True, **location)
    try:
        chunk = ChunkOccurrence(occurrence, digest, payload["text"], provenance)
        expected = build_payload(chunk, revision, generation=generation)
        if type(eligible) is not bool or payload != {**expected, "publication_eligible": eligible}:
            raise ValueError("Payload differs from registry occurrence and citation")
    except (KeyError, TypeError, ValueError) as exc:
        report.add("payload_integrity", detail=type(exc).__name__, **location)
    vectors = row.vector if isinstance(row.vector, dict) else {}
    try:
        actual = np.asarray(vectors[DENSE], dtype=np.float64)
        original = np.asarray(dense[digest], dtype=np.float64)
        norm = np.linalg.norm(actual)
        if (actual.shape != (1024,) or not np.isfinite(actual).all() or abs(norm - 1) > 0.002
                or np.dot(actual, original) / (norm * np.linalg.norm(original)) < 0.999999):
            report.add("dense_vector", **location)
    except (KeyError, TypeError, ValueError):
        report.add("dense_vector_missing_or_invalid", **location)
    try:
        actual = vectors[SPARSE]
        # Compare each stored weight with its term frequency under the frozen BM25 policy.
        frequencies = {terms[term]: count for term, count in Counter(tokenize(payload["text"])).items()}
        length = sum(frequencies.values())
        norm = vocabulary.k1 * (1 - vocabulary.b + vocabulary.b * length / vocabulary.average_length)
        if (actual.indices != sorted(frequencies) or len(actual.values) != len(frequencies)
                or any(not np.isclose(weight, frequencies[index] * (vocabulary.k1 + 1) / (frequencies[index] + norm),
                                      rtol=1e-6, atol=1e-7)
                       for index, weight in zip(actual.indices, actual.values))):
            report.add("sparse_vector", **location)
    except (KeyError, AttributeError, TypeError, ValueError):
        report.add("sparse_vector_missing_or_invalid", **location)


def _audit_filters(conn, client, collection, revision, generation, actual_count, report):
    document = revision.document
    study, family, scope = document.study_id, document.family_id, document.access_scope
    if not scope:
        report.add("missing_access_scope", generation=generation)
        return
    expected_gens = {row[0] for row in conn.execute("""
        SELECT g.generation::text FROM indexing.publications p
        JOIN indexing.generations g ON g.generation=p.generation
        JOIN ingestion.documents d ON d.study_id=p.study_id AND d.family_id=p.family_id
        WHERE p.study_id=%s AND g.collection=%s AND d.deleted_at IS NULL AND g.status='published'
        """, (study, collection))}
    try:
        target, result_filter, params = retrieval_scope(conn, study, family, {scope})
        corpus = params.idf.corpus
        denied = f"audit:unauthorized:{uuid4()}"
        _, denied_filter, denied_params = retrieval_scope(conn, study, family, {denied})
    except (AttributeError, ValueError):
        report.add("retrieval_contract", generation=generation)
        return

    def matches(query, expected):
        conditions = query.must
        if not isinstance(conditions, list) or query.should or query.must_not or query.min_should:
            return False
        return (len(conditions) == len(expected)
                and all(isinstance(condition, models.FieldCondition) and condition.key in expected
                        and condition.match == expected[condition.key] for condition in conditions)
                and {condition.key for condition in conditions} == expected.keys())

    common = {"study_id": models.MatchValue(value=study), "publication_eligible": models.MatchValue(value=True)}
    result = {**common, "family_id": models.MatchValue(value=family),
              "revision_id": models.MatchValue(value=revision.id),
              "index_generation": models.MatchValue(value=generation)}
    scoring = {**common, "index_generation": models.MatchAny(any=sorted(expected_gens))}
    if (target != collection
            or not matches(result_filter, {**result, "access_scope": models.MatchAny(any=[scope])})
            or not matches(denied_filter, {**result, "access_scope": models.MatchAny(any=[denied])})):
        report.add("retrieval_contract", generation=generation)
    elif (client.count(collection, count_filter=result_filter, exact=True).count != actual_count
          or client.count(collection, count_filter=denied_filter, exact=True).count):
        report.add("retrieval_filter_count", generation=generation)
    if (not matches(corpus, {**scoring, "access_scope": models.MatchAny(any=[scope])})
            or not matches(denied_params.idf.corpus, {**scoring, "access_scope": models.MatchAny(any=[denied])})):
        report.add("idf_contract", generation=generation)
    elif client.count(collection, count_filter=denied_params.idf.corpus, exact=True).count:
        report.add("idf_unauthorized_points", generation=generation)
    report.counts["filter_checks"] += 1


def _audit_generation(conn, client, collection, row, epoch, vocabulary, terms, cache, chunks, size, report):
    generation, version, status, expected, source, published, deleted, desired = row
    report.counts["generations"] += 1
    actual = client.count(collection, count_filter=generation_filter(UUID(generation)), exact=True).count
    report.counts["registered_points"] += actual
    if status in ("published", "validated", "staged"):
        report.counts["expected_points"] += expected
    if published != (status == "published") or published and deleted:
        report.add("publication_inconsistent", generation=generation)
    if status in ("validated", "staged") and (deleted or desired != version):
        report.add("stale_generation", generation=generation)
    if status in ("retired", "failed") and not actual:
        return
    if actual != expected:
        report.add("generation_count_mismatch", generation=generation, detail=f"expected {expected}, found {actual}",
                   warning=status in ("staged", "retired", "failed") and actual < expected)
    revision = read_registry_revisions(conn, [version])[version]
    try:
        job, profile, count = _job_for_generation(conn, revision, source, epoch, chunks)
    except (ValueError, KeyError, OSError) as exc:
        report.add("generation_source", generation=generation, detail=str(exc))
        return
    if count != expected:
        report.add("embedding_job_count_mismatch", generation=generation)
    last = -1
    total = present = 0
    while True:
        batch = conn.execute("""
            SELECT ordinal,occurrence_id::text,content_sha256,cache_key,provenance
            FROM embedding.revision_occurrences WHERE job_id=%s AND ordinal>%s ORDER BY ordinal LIMIT %s
            """, (job, last, size)).fetchall()
        if not batch:
            break
        last = batch[-1][0]
        total += len(batch)
        ids = [point_id(generation, item[1]) for item in batch]
        received = {str(item.id): item for item in client.retrieve(collection, ids, with_payload=True, with_vectors=True)}
        dense = cache.get_many({item[2] for item in batch})
        for identifier, (ordinal, occurrence, digest, key, provenance) in zip(ids, batch):
            if (key != cache.key_for_content(digest) or provenance.get("ordinal") != ordinal
                    or profile_fingerprint(DENSE_CONFIG, DENSE_BACKEND,
                                           provenance.get("chunking_config_fingerprint")) != profile):
                report.add("embedding_occurrence_binding", point=identifier, generation=generation)
            if identifier not in received:
                report.add("missing_point", point=identifier, generation=generation,
                           warning=status in ("staged", "failed", "retired"))
                continue
            present += 1
            _audit_point(report, received[identifier], occurrence, digest, provenance, revision,
                         generation, status, dense, vocabulary, terms)
    if total != expected:
        report.add("embedding_occurrence_count_mismatch", generation=generation)
    if actual > present:
        report.add("unexpected_generation_points", generation=generation, count=actual - present)
    if published and not deleted and status == "published":
        _audit_filters(conn, client, collection, revision, generation, expected, report)


def _scan_ids(conn, client, collection, revision, size, report, aliases_seen):
    """Detect orphan points and aliases with at most one Qdrant page in memory."""
    offset = None
    while True:
        points, offset = client.scroll(collection, limit=size, offset=offset, with_vectors=False,
                                       with_payload=["index_generation", "occurrence_id", "revision_id"])
        payloads = [point.payload or {} for point in points]
        ids = {p["index_generation"] for p in payloads if isinstance(p.get("index_generation"), str)}
        generations = dict(conn.execute("""
            SELECT generation::text, version_id FROM indexing.generations
            WHERE collection=%s AND generation::text=ANY(%s)
            """, (collection, sorted(ids))).fetchall())
        aliases = {}
        for point, payload in zip(points, payloads):
            gen, occ = payload.get("index_generation"), payload.get("occurrence_id")
            known = generations.get(gen) if isinstance(gen, str) else None
            if revision is not None and known != revision and payload.get("revision_id") != revision:
                continue
            report.counts["scanned_points"] += 1
            if known is None:
                report.add("orphan_point", point=point.id)
            elif payload.get("revision_id") != known:
                report.add("revision_mismatch", point=point.id, generation=gen)
            canonical = point_id(gen, occ) if isinstance(gen, str) and isinstance(occ, str) else None
            if str(point.id) != canonical:
                report.add("point_id_mismatch", point=point.id)
                if canonical:
                    aliases[str(point.id)] = canonical
        if aliases:
            canonical_points = client.retrieve(collection, sorted(set(aliases.values())), with_payload=False,
                                               with_vectors=False)
            found = {str(point.id) for point in canonical_points}
            for alias, canonical in aliases.items():
                inserted = aliases_seen.execute("INSERT OR IGNORE INTO aliases VALUES (?)", (canonical,)).rowcount
                if canonical in found or not inserted:
                    report.add("duplicate_occurrence", point=alias)
        if offset is None:
            break


def validate(conn, client, collection: str, *, revision: int | None = None, batch_size: int = 128,
             chunks: Path = Path("data/chunks")) -> dict:
    if type(batch_size) is not int or not 1 <= batch_size <= 512:
        raise ValueError("Batch size must be between 1 and 512")
    started = perf_counter()
    report = Findings()
    configuration = {}
    for label, check in (("collection_configuration", validate_collection), ("payload_indexes", validate_payload_indexes)):
        try:
            configuration[label] = check(client, collection)
        except ValueError as exc:
            report.add(label, detail=str(exc))
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        start_count = client.count(collection, exact=True).count
        report.counts["collection_points"] = start_count
        table, = conn.execute("SELECT to_regclass('indexing.generations')").fetchone()
        if table is None:
            report.add("publication_schema_missing", warning=start_count == 0 and revision is None)
        else:
            vocabulary_row = conn.execute("SELECT seed_sha256,metadata FROM indexing.vocabularies WHERE collection=%s",
                                          (collection,)).fetchone()
            epoch, vocabulary = None, None
            if vocabulary_row:
                epoch = vocabulary_row[0]
                try:
                    vocabulary = FrozenVocabulary.from_metadata(vocabulary_row[1])
                except (ValueError, KeyError, TypeError):
                    report.add("vocabulary_configuration")
            elif start_count:
                report.add("vocabulary_missing")
            terms = {term: i for i, term in enumerate(vocabulary.terms)} if vocabulary else {}
            cache = EmbeddingCache(conn, DENSE_CONFIG, backend=DENSE_BACKEND)
            cursor = None
            while True:
                rows = conn.execute("""
                    SELECT g.generation::text,g.version_id,g.status,g.expected_count,g.source_sha256,
                           p.generation IS NOT NULL,d.deleted_at IS NOT NULL,d.desired_version_id
                    FROM indexing.generations g JOIN ingestion.documents d USING (study_id,family_id)
                    LEFT JOIN indexing.publications p ON p.generation=g.generation
                    WHERE g.collection=%s AND (%s::bigint IS NULL OR g.version_id=%s)
                      AND (%s::uuid IS NULL OR g.generation>%s::uuid)
                    ORDER BY g.generation LIMIT %s
                    """, (collection, revision, revision, cursor, cursor, batch_size)).fetchall()
                if not rows:
                    break
                cursor = rows[-1][0]
                for row in rows:
                    _audit_generation(conn, client, collection, row, epoch, vocabulary, terms, cache, chunks,
                                      batch_size, report)
            with closing(sqlite3.connect("")) as aliases_seen:
                aliases_seen.execute("CREATE TABLE aliases (id TEXT PRIMARY KEY)")
                _scan_ids(conn, client, collection, revision, batch_size, report, aliases_seen)
            if revision is not None and not report.counts["generations"]:
                report.add("revision_not_indexed")
            if revision is None and (start_count != report.counts["registered_points"]
                                     or start_count != report.counts["scanned_points"]):
                report.add("collection_count_mismatch")
        if client.count(collection, exact=True).count != start_count:
            report.add("collection_changed_during_audit", warning=True)
    report.add("separate_database_snapshots", warning=True)
    return {"collection": collection, "revision": revision, "configuration": configuration, "counts": dict(report.counts),
            "errors": dict(report.errors), "warnings": dict(report.warnings), "examples": report.examples,
            "elapsed_seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", default=COLLECTION)
    parser.add_argument("--revision", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--chunks", type=Path, default=Path("data/chunks"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    load_dotenv()
    if not os.getenv("DATABASE_URL"):
        parser.error("DATABASE_URL is required")
    try:
        with (psycopg.connect(os.environ["DATABASE_URL"], autocommit=True, connect_timeout=10) as conn,
              closing(QdrantSettings.from_dotenv().client()) as client):
            report = validate(conn, client, args.collection, revision=args.revision,
                              batch_size=args.batch_size, chunks=args.chunks)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
            file.write("\n")
        print(json.dumps(report, indent=2))
        return int(bool(report["errors"]))
    except (psycopg.Error, OSError, ApiException, ValueError) as exc:
        parser.exit(1, f"Validation failed: {type(exc).__name__}\n")


if __name__ == "__main__":
    raise SystemExit(main())
