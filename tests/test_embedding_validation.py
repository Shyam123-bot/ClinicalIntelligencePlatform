"""Exercise validation with existing saved chunks and a disposable PostgreSQL database."""

import os
from contextlib import nullcontext
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import psycopg
import torch

from embedding.batch import iter_validated_plans
from embedding.config import EmbeddingConfig
from embedding.incremental import migrate_jobs, process_saved_plan
from embedding.migrate import migrate
from embedding.validate import validate
from ingestion import registry


ROOT = Path("data/chunks")
SOURCE = Path("data/documents")
INCIDENT = "OPS-A-INC-20251231-v01"
CONFIG = EmbeddingConfig(device="cuda:0", precision="fp16")


class FixtureWorker:
    config = CONFIG
    device = torch.device("cuda:0")

    def encode(self, texts, *, batch_size):
        vectors = np.zeros((len(texts), 1024), dtype=np.float16)
        vectors[:, 0] = 1
        return vectors


@unittest.skipUnless(os.getenv("EMBEDDING_VALIDATION_TEST_DSN"), "Use an empty disposable PostgreSQL database")
class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = psycopg.connect(os.environ["EMBEDDING_VALIDATION_TEST_DSN"], autocommit=True)
        cls.addClassCleanup(cls.conn.close)
        if cls.conn.execute("SELECT to_regnamespace('ingestion'), to_regnamespace('embedding')").fetchone() != (None, None):
            raise RuntimeError("Validation tests require an empty disposable database")
        registry.migrate(cls.conn)
        migrate(cls.conn)
        migrate_jobs(cls.conn)

    def setUp(self):
        self.conn.execute("TRUNCATE ingestion.documents, embedding.dense_embeddings CASCADE")
        self.stage(ROOT, {INCIDENT}, FixtureWorker())

    def stage(self, root, ids, worker):
        plans = list(iter_validated_plans(root, ids))
        registry.reconcile(self.conn, SOURCE, {(p["document"]["study_id"], p["document"]["family_id"]) for p in plans})
        metrics = patch.multiple(torch.cuda, init=lambda: None, memory_stats=lambda _: {}, reset_peak_memory_stats=lambda _: None,
                                 max_memory_allocated=lambda _: 0, max_memory_reserved=lambda _: 0)
        with metrics if isinstance(worker, FixtureWorker) else nullcontext():
            for plan in plans:
                result = process_saved_plan(self.conn, plan, worker)
                self.assertEqual(result["status"], "ready", result)
                self.assertEqual(process_saved_plan(self.conn, plan, worker)["status"], "unchanged")

    def audit(self, ids=None):
        return validate(self.conn, ROOT, CONFIG, "cuda", batch_size=2, document_ids=ids or {INCIDENT})

    def test_valid_vectors_and_occurrences(self):
        report = self.audit()
        self.assertEqual(report["error_count"], 0, report)
        self.assertEqual((report["required_occurrences"], report["valid_vectors"]), (13, 13))
        self.assertEqual((report["norm_min"], report["norm_max"]), (1.0, 1.0))

    def test_missing_occurrence_in_ready_revision(self):
        self.conn.execute("DELETE FROM embedding.revision_occurrences WHERE ordinal=0")
        self.assertEqual(self.audit()["errors"], {"missing_occurrence": 1, "invalid_ready_revision": 1})

    def test_duplicate_occurrence(self):
        self.conn.execute("ALTER TABLE embedding.revision_occurrences DROP CONSTRAINT revision_occurrences_pkey")
        try:
            self.conn.execute("""
                INSERT INTO embedding.revision_occurrences
                SELECT job_id, occurrence_id, content_sha256, cache_key, 99, provenance
                FROM embedding.revision_occurrences WHERE ordinal=0
                """)
            self.assertEqual(self.audit()["errors"], {
                "duplicate_occurrence_id": 1, "unexpected_occurrence": 1, "invalid_ready_revision": 1})
        finally:
            self.conn.execute("DELETE FROM embedding.revision_occurrences WHERE ordinal=99")
            self.conn.execute("ALTER TABLE embedding.revision_occurrences ADD PRIMARY KEY (job_id, occurrence_id)")

    def test_incomplete_revision_never_becomes_candidate(self):
        self.conn.execute("UPDATE embedding.revision_jobs SET status='failed', ready_at=NULL, occurrence_count=NULL")
        self.assertEqual(self.audit()["errors"], {"incomplete_revision": 1})
        self.assertEqual(self.conn.execute("SELECT count(*) FROM embedding.indexing_candidates").fetchone(), (0,))

    def test_vector_corruption(self):
        key, original = self.conn.execute("SELECT cache_key, vector FROM embedding.dense_embeddings LIMIT 1").fetchone()
        zero = np.zeros(1024, dtype="<f2")
        nan = zero.copy()
        nan[0] = np.nan
        infinity = zero.copy()
        infinity[0] = np.inf
        for code, dtype, vector in (
            ("invalid_norm", "float16", zero), ("nonfinite_vector", "float16", nan),
            ("nonfinite_vector", "float16", infinity), ("wrong_dimensions", "float16", zero[:-1]),
            ("wrong_dtype", "float32", zero.astype("<f4")),
        ):
            with self.subTest(code=code, dtype=dtype):
                data = vector.tobytes()
                self.conn.execute("UPDATE embedding.dense_embeddings SET dimensions=%s, dtype=%s, vector=%s WHERE cache_key=%s",
                                  (len(vector), dtype, data, key))
                self.assertGreater(self.audit()["errors"].get(code, 0), 0)
                stored, = self.conn.execute("SELECT vector FROM embedding.dense_embeddings WHERE cache_key=%s", (key,)).fetchone()
                self.assertEqual(stored, data)
        self.conn.execute("UPDATE embedding.dense_embeddings SET dimensions=1024, dtype='float16', vector=%s WHERE cache_key=%s",
                          (original, key))

    def test_wrong_vector_identity(self):
        self.conn.execute("""
            UPDATE embedding.dense_embeddings SET model_revision='incorrect',
                content_sha256=decode(repeat('00', 32), 'hex'), configuration_sha256=decode(repeat('00', 32), 'hex')
            """)
        errors = self.audit()["errors"]
        for code in ("model_identity_mismatch", "vector_content_hash_mismatch", "embedding_configuration_mismatch"):
            self.assertEqual(errors[code], 13)

    def test_missing_vector(self):
        # Simulate broken integrity after restoring from a damaged backup.
        self.conn.execute("ALTER TABLE embedding.revision_occurrences DROP CONSTRAINT revision_occurrences_cache_key_fkey")
        try:
            self.conn.execute("DELETE FROM embedding.dense_embeddings")
            self.assertEqual(self.audit()["errors"], {"missing_vector": 13, "invalid_ready_revision": 1})
        finally:
            self.conn.execute("TRUNCATE embedding.revision_occurrences")
            self.conn.execute("""
                ALTER TABLE embedding.revision_occurrences ADD CONSTRAINT revision_occurrences_cache_key_fkey
                FOREIGN KEY (cache_key) REFERENCES embedding.dense_embeddings (cache_key)
                """)

    def test_superseded_saved_revision_is_excluded_and_unpublished(self):
        ids = {"OPS-A-BUD-v01", "OPS-A-BUD-v03"}
        self.stage(ROOT, ids, FixtureWorker())
        self.assertEqual(self.audit(ids)["error_count"], 0)
        self.assertEqual(self.conn.execute("""
            SELECT v.document_id FROM embedding.indexing_candidates c JOIN ingestion.versions v ON v.id=c.version_id
            WHERE c.family_id='OPS-A-BUD'
            """).fetchall(), [("OPS-A-BUD-v03",)])
        self.assertEqual(self.conn.execute("SELECT count(active_version_id) FROM ingestion.documents").fetchone(), (0,))
        old, = self.conn.execute("SELECT id FROM ingestion.versions WHERE document_id='OPS-A-BUD-v01'").fetchone()
        with self.assertRaises(psycopg.errors.CheckViolation):
            self.conn.execute("UPDATE ingestion.documents SET active_version_id=%s WHERE family_id='OPS-A-BUD'", (old,))
        newest, = self.conn.execute("SELECT desired_version_id FROM ingestion.documents WHERE family_id='OPS-A-BUD'").fetchone()
        self.conn.execute("""
            UPDATE ingestion.documents SET desired_version_id=%s, active_version_id=%s WHERE family_id='OPS-A-BUD'
            """, (old, old))
        self.conn.execute("UPDATE ingestion.documents SET desired_version_id=%s WHERE family_id='OPS-A-BUD'", (newest,))
        self.assertEqual(self.audit(ids)["error_count"], 0)
        # Simulate a future publication bug and make sure the validator flags the exposed old job.
        view, = self.conn.execute("SELECT pg_get_viewdef('embedding.indexing_candidates'::regclass)").fetchone()
        try:
            self.conn.execute("""
                CREATE OR REPLACE VIEW embedding.indexing_candidates AS
                SELECT v.study_id, v.family_id, j.id AS job_id, j.version_id, j.profile_sha256, j.occurrence_count
                FROM embedding.revision_jobs j JOIN ingestion.versions v ON v.id=j.version_id WHERE j.status='ready'
                """)
            self.assertEqual(self.audit(ids)["errors"], {"unsafe_indexing_candidate": 1})
        finally:
            self.conn.execute("CREATE OR REPLACE VIEW embedding.indexing_candidates AS " + view)

    @unittest.skipUnless(os.getenv("EMBEDDING_VALIDATION_TEST_CUDA") == "1", "Opt in to the small CUDA smoke test")
    def test_actual_pdf_word_and_excel_on_cuda(self):
        from embedding.__main__ import Worker

        self.conn.execute("TRUNCATE ingestion.documents, embedding.dense_embeddings CASCADE")
        ids = {"OPS-A-CUR-20260331-v01", INCIDENT, "OPS-A-SPR-20251231-v01"}
        self.stage(ROOT, ids, Worker(CONFIG))
        report = self.audit(ids)
        print(report, flush=True)
        self.assertEqual(report["error_count"], 0, report)
        self.assertEqual(report["valid_vectors"], 51)
