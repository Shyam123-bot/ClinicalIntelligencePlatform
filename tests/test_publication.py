"""Exercise publication against isolated PostgreSQL schemas and disposable Qdrant."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import asdict
from hashlib import sha256
import json
from math import log
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from uuid import uuid4

from dotenv import load_dotenv
import numpy as np
import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
from qdrant_client import models

from indexing.collection import ensure_collection
from indexing.config import QdrantSettings
from indexing.incremental import index_revision, prepare_revision
from indexing.incremental_bm25 import FrozenVocabulary
from indexing.payload_indexes import ensure_payload_indexes
from indexing.points import DENSE_BACKEND, DENSE_CONFIG, SparseBundle, point_id
from indexing.publication import begin, cleanup, load_generation, mark_failed, publish, retrieval_filter, retrieval_scope, retire_deleted, rollback, validate_staged
from chunking.saved import output_fingerprint
from chunking.schema import DocumentMetadata, occurrence_id
from embedding.cache import EmbeddingCache, profile_fingerprint
from embedding.migrate import migrate as migrate_cache


class SchemaConnection:
    def __init__(self, conn, ingestion, indexing, embedding):
        self.conn = conn
        self.schemas = {"ingestion": ingestion, "indexing": indexing, "embedding": embedding}
        self.autocommit = conn.autocommit

    def transaction(self):
        return self.conn.transaction()

    def rewrite(self, query):
        statement = query if isinstance(query, str) else query.as_string(self.conn)
        for original, isolated in self.schemas.items():
            statement = statement.replace(original + ".", isolated + ".").replace(f'"{original}".', f'"{isolated}".')
        return statement

    def execute(self, query, params=None):
        return self.conn.execute(self.rewrite(query), params)

    @contextmanager
    def cursor(self, **kwargs):
        with self.conn.cursor(**kwargs) as cursor:
            class FixtureCursor:
                def execute(_, query, params=None):
                    return cursor.execute(self.rewrite(query), params)

                def executemany(_, query, params):
                    return cursor.executemany(self.rewrite(query), params)
            yield FixtureCursor()


@unittest.skipUnless(os.getenv("INDEXING_PUBLICATION_TEST") == "1", "Requires disposable PostgreSQL schemas and Qdrant Cloud")
class PublicationTests(unittest.TestCase):
    def test_lifecycle(self):
        load_dotenv()
        ident = uuid4().hex
        ing, idx, emb = "pub_ing_" + ident, "pub_idx_" + ident, "pub_emb_" + ident
        collection = "clinical_index_test_" + ident
        with (psycopg.connect(os.environ["DATABASE_URL"], autocommit=True, connect_timeout=10) as raw,
              closing(QdrantSettings.from_dotenv().client(timeout=30)) as client):
            try:
                raw.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(ing)))
                raw.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(idx)))
                conn = SchemaConnection(raw, ing, idx, emb)
                registry = Path("ingestion/001_registry.sql").read_text().replace("CREATE SCHEMA IF NOT EXISTS ingestion;", "")
                conn.execute(registry)
                conn.execute("ALTER TABLE ingestion.versions ALTER COLUMN id RESTART WITH 10")
                ddl = Path("indexing/001_publication.sql").read_text().replace("CREATE SCHEMA IF NOT EXISTS indexing;", "")
                conn.execute(ddl)
                migrate_cache(raw, schema=emb)
                jobs = Path("embedding/002_revisions.sql").read_text(encoding="utf-8")
                conn.execute(jobs)
                ensure_collection(client, collection)
                ensure_payload_indexes(client, collection)
                conn.execute("INSERT INTO ingestion.documents(study_id,family_id) VALUES ('STUDY','FAMILY')")
                for version in (1, 2, 3):
                    conn.execute("""
                        INSERT INTO ingestion.versions
                        (id,study_id,family_id,document_id,source_path,sha256,revision,effective_date,fingerprint,source_record)
                        OVERRIDING SYSTEM VALUE VALUES (%s,'STUDY','FAMILY',%s,'fixture.pdf',%s,%s,'2026-01-01',%s,'{}')
                        """, (version, f"DOC-{version}", "a"*64, version, str(version)*64))
                conn.execute("UPDATE ingestion.documents SET desired_version_id=1")

                def point(job, ident):
                    payload = {"study_id": "STUDY", "family_id": "FAMILY", "revision_id": job.version_id,
                               "index_generation": str(job.generation), "publication_eligible": False,
                               "access_scope": "STUDY/operations"}
                    return models.PointStruct(id=point_id(str(job.generation), ident), payload=payload,
                        vector={"dense": [1.0] + [0.0]*1023, "bm25": models.SparseVector(indices=[1], values=[1.0])})

                def staged(version):
                    job = begin(conn, "STUDY", "FAMILY", version, collection, 1, "a"*64)
                    item = point(job, str(uuid4()))
                    client.upsert(collection, [item], wait=True)
                    return job, item

                def matches(scopes):
                    try:
                        filt = retrieval_filter(conn, "STUDY", "FAMILY", scopes)
                    except ValueError:
                        return 0
                    return client.count(collection, count_filter=filt, exact=True).count

                first, p1 = staged(1)
                self.assertEqual(matches({"STUDY/operations"}), 0)
                with self.assertRaises(ValueError):
                    validate_staged(conn, client, first, [])
                validate_staged(conn, client, first, [p1])
                publish(conn, client, first, None)
                self.assertEqual(matches({"STUDY/operations"}), 1)
                self.assertEqual(matches({"OTHER"}), 0)
                self.assertIsNone(begin(conn, "STUDY", "FAMILY", 1, collection, 1, "a"*64))
                conn.execute("UPDATE ingestion.documents SET desired_version_id=2")
                second, p2 = staged(2)
                competitor, p3 = staged(2)
                validate_staged(conn, client, second, [p2])
                validate_staged(conn, client, competitor, [p3])
                publish(conn, client, second, first.generation)
                with self.assertRaises(ValueError):
                    publish(conn, client, competitor, first.generation)
                self.assertEqual(matches({"STUDY/operations"}), 1)
                mark_failed(conn, competitor)
                cleanup(conn, client, competitor.generation)
                rollback(conn, client, "STUDY", "FAMILY", first.generation, second.generation)
                self.assertEqual(matches({"STUDY/operations"}), 1)
                conn.execute("UPDATE ingestion.documents SET desired_version_id=3")
                stale, p4 = staged(3)
                validate_staged(conn, client, stale, [p4])
                conn.execute("UPDATE ingestion.documents SET desired_version_id=2")
                with self.assertRaises(ValueError):
                    publish(conn, client, stale, first.generation)
                mark_failed(conn, stale)
                cleanup(conn, client, stale.generation)
                conn.execute("UPDATE ingestion.documents SET deleted_at=now(), desired_version_id=NULL, active_version_id=NULL")
                self.assertEqual(matches({"STUDY/operations"}), 0)
                retire_deleted(conn, "STUDY", "FAMILY")
                cleanup(conn, client, first.generation)
                cleanup(conn, client, second.generation)
                self.assertEqual(client.count(collection, exact=True).count, 0)
                self.check_incremental(conn, client, collection)
            finally:
                if client.collection_exists(collection):
                    client.delete_collection(collection)
                raw.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(idx)))
                raw.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(emb)))
                raw.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(ing)))

    def check_incremental(self, conn, client, collection):
        bundle = SparseBundle.open(Path("data/indexing/bm25"))
        config = "0" * 64
        profile = profile_fingerprint(DENSE_CONFIG, DENSE_BACKEND, config)
        scope = {"NEW/operations"}
        conn.execute("INSERT INTO ingestion.documents (study_id,family_id) VALUES ('NEW','LAB')")
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / "NEW").mkdir()
        cache = EmbeddingCache(conn, DENSE_CONFIG, backend=DENSE_BACKEND)
        inventory = {}

        def save(revision, texts):
            document = f"LAB-{revision}"
            source = {"path": document + ".pdf", "sha256": "a" * 64, "format": "pdf"}
            metadata = DocumentMetadata(document, "LAB", "NEW", revision, str(revision) * 64,
                                        "2026-01-01", "NEW/operations", source, document_type="laboratory")
            version, = conn.execute("""
                INSERT INTO ingestion.versions (study_id,family_id,document_id,source_path,sha256,revision,
                  effective_date,fingerprint,source_record)
                VALUES ('NEW','LAB',%s,%s,%s,%s,'2026-01-01',%s,%s) RETURNING id
                """, (document, source["path"], source["sha256"], revision, metadata.revision_fingerprint,
                      Jsonb({"format": "pdf", "kind": "laboratory", "access_scope": metadata.access_scope}))).fetchone()
            chunks = []
            for ordinal, text in enumerate(texts):
                order = ordinal + 1
                loc = [{"element_order": order, "page": order, "bbox": [0, 0, 20, 20],
                        "coordinate_system": "top_left_points"}]
                content = sha256(text.encode()).hexdigest()
                if content not in cache.get_many([content]):
                    vec = np.zeros(1024, dtype=np.float16)
                    vec[len(inventory)] = 1
                    cache.put_many({content: vec})
                chunks.append({"text": text, "content_sha256": content,
                               "occurrence_id": occurrence_id(metadata, config, loc, None, ordinal),
                               "provenance": {**asdict(metadata), "content_type": "text", "section": None,
                                              "ordinal": ordinal, "chunking_config_fingerprint": config,
                                              "source_element_orders": [order], "source_locations": loc}})
            plan = {"document": asdict(metadata), "status": "complete", "validation": {"errors": []},
                    "chunking_config_fingerprint": config, "chunks": chunks}
            plan["output_sha256"] = output_fingerprint(plan)
            (root / "NEW" / f"{document}.json").write_text(json.dumps(plan), encoding="utf-8")
            inventory[document] = {"status": "validated", "chunks": len(chunks), "validation": {"errors": []}}
            (root / "final-validation-report.json").write_text(
                json.dumps({"errors": [], "selected": len(inventory), "documents": inventory}), encoding="utf-8")
            job, = conn.execute("""
                INSERT INTO embedding.revision_jobs (version_id,profile_sha256,status,occurrence_count,ready_at,saved_plan_sha256)
                VALUES (%s,%s,'ready',%s,now(),%s) RETURNING id
                """, (version, profile, len(chunks), plan["output_sha256"])).fetchone()
            for chunk in chunks:
                conn.execute("""
                    INSERT INTO embedding.revision_occurrences (job_id,occurrence_id,content_sha256,cache_key,ordinal,provenance)
                    VALUES (%s,%s,%s,%s,%s,%s)
                    """, (job, chunk["occurrence_id"], chunk["content_sha256"], cache.key_for_content(chunk["content_sha256"]),
                          chunk["provenance"]["ordinal"], Jsonb(chunk["provenance"])))
            conn.execute("UPDATE ingestion.documents SET desired_version_id=%s WHERE study_id='NEW' AND family_id='LAB'",
                         (version,))
            return chunks[0]

        def prepare():
            return prepare_revision(conn, root, bundle, "NEW", "LAB", collection)

        def run(job, service=client, publish_now=True):
            return index_revision(conn, service, root, bundle, job, checkpoint=root / f"{job.generation}.json",
                                  target_sha256="fixture", batch_size=1, publish_now=publish_now)

        class Interrupt:
            def __init__(self, method):
                self.method = method

            def __getattr__(self, name):
                real = getattr(client, name)
                if name != self.method:
                    return real

                def lost_reply(*args, **kwargs):
                    real(*args, **kwargs)
                    raise KeyboardInterrupt

                return lost_reply

        kept = save(1, ["specimen zzfixedterm", "courier delay"])
        status, first = prepare()
        self.assertEqual(status, "new")
        with self.assertRaises(KeyboardInterrupt):
            run(first, Interrupt("upsert"))
        with self.assertRaisesRegex(ValueError, "No published"):
            retrieval_scope(conn, "NEW", "LAB", scope)
        self.assertEqual(run(load_generation(conn, first.generation, first.token)), "published")
        self.assertEqual(prepare(), ("unchanged", None))

        def score(scoped=True):
            name, query_filter, params = retrieval_scope(conn, "NEW", "LAB", scope)
            metadata, = conn.execute("SELECT metadata FROM indexing.vocabularies WHERE collection=%s",
                                     (collection,)).fetchone()
            term = FrozenVocabulary.from_metadata(metadata).terms.index("zzfixedterm")
            query = models.SparseVector(indices=[term], values=[1])
            hits = client.query_points(name, query=query, using="bm25", query_filter=query_filter,
                                       search_params=params if scoped else None, with_payload=True).points
            self.assertEqual(len(hits), 1)
            return hits[0].payload["revision_id"], hits[0].score

        initial_score = score()
        current = save(2, ["specimen zzfixedterm", "courier delay zznewterm", "inventory zzauxiliary"])
        self.assertEqual(kept["content_sha256"], current["content_sha256"])
        self.assertNotEqual(kept["occurrence_id"], current["occurrence_id"])
        self.assertEqual(conn.execute("SELECT count(*) FROM embedding.dense_embeddings").fetchone(), (4,))
        status, replacement = prepare()
        self.assertEqual(status, "modified")
        self.assertEqual(run(replacement, publish_now=False), "validated")
        self.assertEqual(score(), initial_score)
        self.assertNotAlmostEqual(score(False)[1], initial_score[1], places=5)
        with self.assertRaises(KeyboardInterrupt):
            run(replacement, Interrupt("set_payload"))
        self.assertEqual(score(), initial_score)
        self.assertEqual(run(replacement), "published")
        replacement_score = score()
        self.assertEqual(replacement_score[0], replacement.version_id)
        self.assertAlmostEqual(replacement_score[1], initial_score[1] * log(1 + 2.5 / 1.5) / log(2), places=6)
        self.assertEqual(conn.execute("SELECT count(*) FROM embedding.dense_embeddings").fetchone(), (4,))

        save(3, ["specimen zzfixedterm", "courier delay zzthirdterm"])
        _, left = prepare()
        _, right = prepare()
        for job in (left, right):
            run(job, publish_now=False)
        barrier = Barrier(2)

        def compete(job):
            with (psycopg.connect(os.environ["DATABASE_URL"], autocommit=True, connect_timeout=10) as raw,
                  closing(QdrantSettings.from_dotenv().client(timeout=30)) as remote):
                worker = SchemaConnection(raw, **conn.schemas)
                barrier.wait(timeout=15)
                try:
                    publish(worker, remote, job, replacement.generation)
                except ValueError:
                    return False
                return True

        with ThreadPoolExecutor(max_workers=2) as workers:
            won = list(workers.map(compete, (left, right)))
        self.assertEqual(sorted(won), [False, True])
        winner, loser = (left, right) if won[0] else (right, left)
        self.assertEqual(score()[0], winner.version_id)
        mark_failed(conn, loser)
        cleanup(conn, client, loser.generation)

        rollback(conn, client, "NEW", "LAB", replacement.generation, winner.generation)
        self.assertEqual(score(), replacement_score)
        conn.execute("""
            UPDATE ingestion.documents SET deleted_at=now(), desired_version_id=NULL
            WHERE study_id='NEW' AND family_id='LAB'
            """)
        self.assertEqual(prepare(), ("deleted", None))
        with self.assertRaisesRegex(ValueError, "No published"):
            retrieval_scope(conn, "NEW", "LAB", scope)
        for job in (first, replacement, winner):
            cleanup(conn, client, job.generation)
            cleanup(conn, client, job.generation)
        self.assertEqual(client.count(collection, exact=True).count, 0)
