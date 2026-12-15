"""Exercise the read-only audit using existing artifacts in disposable schemas."""

from contextlib import closing
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from uuid import uuid4

from dotenv import load_dotenv
import numpy as np
import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
from qdrant_client import models

from chunking.saved import iter_validated_plans
from embedding.cache import EmbeddingCache, profile_fingerprint
from embedding.migrate import migrate as migrate_cache
from indexing.collection import DENSE, SPARSE, ensure_collection
from indexing.config import QdrantSettings
from indexing.incremental import index_source_fingerprint
from indexing.incremental_bm25 import FrozenVocabulary
from indexing.payload import build_payload, read_registry_revisions
from indexing.payload_indexes import ensure_payload_indexes
from indexing.points import DENSE_BACKEND, DENSE_CONFIG, SparseBundle, point_id
from indexing.publication import begin, publish, retrieval_scope, validate_staged
from indexing.validate import validate
from ingestion.contracts import ChunkOccurrence
from test_indexing_payload import FIXTURES
from test_publication import SchemaConnection


@unittest.skipUnless(os.getenv("INDEXING_VALIDATION_TEST") == "1", "Requires disposable Neon and Qdrant fixtures")
class IndexValidationTests(unittest.TestCase):
    def test_clean_collection_and_independent_corruptions(self):
        load_dotenv(".env")
        names = {key: f"val_{key}_{uuid4().hex}" for key in ("ingestion", "indexing", "embedding")}
        collection = "clinical_index_test_" + uuid4().hex
        with (psycopg.connect(os.environ["DATABASE_URL"], autocommit=True, connect_timeout=10) as raw,
              closing(QdrantSettings.from_dotenv().client(timeout=30)) as client):
            conn = SchemaConnection(raw, **names)
            try:
                for schema in ("ingestion", "indexing"):
                    raw.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(names[schema])))
                for schema, filename in (("ingestion", "001_registry.sql"), ("indexing", "001_publication.sql")):
                    statement = Path(schema, filename).read_text(encoding="utf-8")
                    conn.execute(statement.replace(f"CREATE SCHEMA IF NOT EXISTS {schema};", ""))
                migrate_cache(raw, schema=names["embedding"])
                conn.execute(Path("embedding/002_revisions.sql").read_text(encoding="utf-8"))
                ensure_collection(client, collection)
                ensure_payload_indexes(client, collection)
                points = self.seed(conn, raw, client, collection)
                self.inject(conn, client, collection, points)
            finally:
                try:
                    if client.collection_exists(collection):
                        client.delete_collection(collection)
                finally:
                    for schema in ("indexing", "embedding", "ingestion"):
                        raw.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(names[schema])))

    def seed(self, conn, raw, client, collection):
        bundle = SparseBundle.open(Path("data/indexing/bm25"))
        chosen_docs = {doc for doc, (label, _) in FIXTURES.items() if label in {"pdf", "word", "excel"}}
        selected = {}
        for plan in iter_validated_plans(Path("data/chunks"), chosen_docs):
            document = plan["document"]
            _, kind = FIXTURES[document["document_id"]]
            item = next(chunk for chunk in plan["chunks"] if chunk["provenance"]["content_type"] == kind)
            selected[item["occurrence_id"]] = (document, plan, ChunkOccurrence(**item))
        sparse = {row["occurrence_id"]: row for row in bundle.rows(set(selected))}
        source_cache = EmbeddingCache(raw, DENSE_CONFIG, backend=DENSE_BACKEND)
        dense = source_cache.get_many({chunk.content_sha256 for _, _, chunk in selected.values()})
        fixture_cache = EmbeddingCache(conn, DENSE_CONFIG, backend=DENSE_BACKEND, schema=conn.schemas["embedding"])
        fixture_cache.put_many(dense)
        conn.execute("INSERT INTO indexing.vocabularies VALUES (%s,%s,%s)", (
            collection, bundle.snapshot_sha256, Jsonb(FrozenVocabulary.from_snapshot(bundle.model).metadata())))
        points = []
        for doc, plan, chunk in selected.values():
            study, family = doc["study_id"], doc["family_id"]
            source = doc["source"]
            conn.execute("INSERT INTO ingestion.documents(study_id,family_id) VALUES (%s,%s)", (study, family))
            version, = conn.execute("""
                INSERT INTO ingestion.versions (study_id,family_id,document_id,source_path,sha256,revision,
                  effective_date,fingerprint,source_record)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id
                """, (study, family, doc["document_id"], source["path"], source["sha256"], doc["version"],
                      doc["effective_date"], doc["revision_fingerprint"],
                      Jsonb({"format": source["format"], "kind": doc["document_type"], "title": doc["title"],
                             "access_scope": doc["access_scope"], "effective_until": doc["effective_until"]}))).fetchone()
            conn.execute("UPDATE ingestion.documents SET desired_version_id=%s WHERE study_id=%s AND family_id=%s",
                         (version, study, family))
            profile = profile_fingerprint(DENSE_CONFIG, DENSE_BACKEND, plan["chunking_config_fingerprint"])
            job, = conn.execute("""
                INSERT INTO embedding.revision_jobs (version_id,profile_sha256,status,occurrence_count,ready_at,saved_plan_sha256)
                VALUES (%s,%s,'ready',1,now(),%s) RETURNING id
                """, (version, profile, plan["output_sha256"])).fetchone()
            conn.execute("""
                INSERT INTO embedding.revision_occurrences (job_id,occurrence_id,content_sha256,cache_key,ordinal,provenance)
                VALUES (%s,%s,%s,%s,%s,%s)
                """, (job, chunk.occurrence_id, chunk.content_sha256, fixture_cache.key_for_content(chunk.content_sha256),
                      chunk.provenance["ordinal"], Jsonb(chunk.provenance)))
            fingerprint = index_source_fingerprint(plan["output_sha256"], profile, job, bundle.snapshot_sha256)
            generation = begin(conn, study, family, version, collection, 1, fingerprint)
            identifier = str(generation.generation)
            revision = read_registry_revisions(conn, [version])[version]
            payload = build_payload(chunk, revision, generation=identifier)
            vectors = {DENSE: dense[chunk.content_sha256].tolist(), SPARSE: bundle.vector(sparse[chunk.occurrence_id], chunk)}
            point = models.PointStruct(id=point_id(identifier, chunk.occurrence_id), payload=payload, vector=vectors)
            client.upsert(collection, [point], wait=True)
            validate_staged(conn, client, generation, [point])
            publish(conn, client, generation, None)
            points.append(point.model_copy(update={"payload": {**payload, "publication_eligible": True}}))
        return points

    def inject(self, conn, client, collection, points):
        def audit(revision=None):
            return validate(conn, client, collection, revision=revision, batch_size=2)

        def put(point):
            client.upsert(collection, [point], wait=True)

        baseline = audit()
        self.assertEqual(baseline["errors"], {}, baseline)
        self.assertEqual(baseline["counts"]["compared_points"], 3)
        self.assertEqual(baseline["counts"]["filter_checks"], 3)
        cases = {}

        def detects(name, report, *codes):
            self.assertTrue(set(codes) <= report["errors"].keys(), report)
            cases[name] = {"errors": report["errors"], "elapsed_seconds": report["elapsed_seconds"]}

        point = points[0]
        revision = point.payload["revision_id"]
        single = audit(revision)
        self.assertFalse(single["errors"], single)
        self.assertEqual(single["counts"]["compared_points"], 1)
        client.delete(collection, points_selector=[point.id], wait=True)
        detects("missing", audit(revision), "missing_point", "generation_count_mismatch")
        put(point)

        dense = [0.0] * 1024
        dense[int(np.argmin(np.abs(point.vector[DENSE])))] = 1.0
        put(point.model_copy(update={"vector": {**point.vector, DENSE: dense}}))
        detects("dense", audit(revision), "dense_vector")
        put(point)

        citation = {**point.payload["citation"], "section": "invalid citation"}
        put(point.model_copy(update={"payload": {**point.payload, "citation": citation}}))
        detects("payload", audit(revision), "payload_integrity")
        put(point)

        sparse = point.vector[SPARSE].model_copy(update={"values": [v * 1.2 for v in point.vector[SPARSE].values]})
        put(point.model_copy(update={"vector": {**point.vector, SPARSE: sparse}}))
        detects("sparse", audit(revision), "sparse_vector")
        put(point)

        alias, orphan = str(uuid4()), str(uuid4())
        put(point.model_copy(update={"id": alias}))
        put(point.model_copy(update={"id": orphan, "payload": {**point.payload, "index_generation": str(uuid4())}}))
        detects("duplicate_and_orphan", audit(), "duplicate_occurrence", "orphan_point", "unexpected_generation_points")
        client.delete(collection, points_selector=[alias, orphan], wait=True)

        client.set_payload(collection, {"publication_eligible": False}, points=[point.id], wait=True)
        detects("eligibility", audit(revision), "incorrect_eligibility", "retrieval_filter_count")
        put(point)

        generation = point.payload["index_generation"]
        conn.execute("UPDATE indexing.generations SET status='staged' WHERE generation=%s", (generation,))
        detects("publication", audit(revision), "publication_inconsistent", "incorrect_eligibility")
        conn.execute("UPDATE indexing.generations SET status='published' WHERE generation=%s", (generation,))

        def broaden(*args, **kwargs):
            target, result, params = retrieval_scope(*args, **kwargs)
            result.must.pop(0)
            params.idf.corpus.must.pop(0)
            return target, result, params

        with patch("indexing.validate.retrieval_scope", side_effect=broaden):
            detects("broadened_filters", audit(revision), "retrieval_contract", "idf_contract")
        self.assertFalse(audit()["errors"])
        output = {"baseline": baseline, "single_revision": single, "injected_cases": cases}
        if path := os.getenv("INDEXING_VALIDATION_REPORT"):
            with Path(path).open("x", encoding="utf-8") as file:
                json.dump(output, file, indent=2)
        print(json.dumps({"points": baseline["counts"]["compared_points"], "seconds": baseline["elapsed_seconds"],
                          "single_seconds": single["elapsed_seconds"], "detected_cases": list(cases)}))
