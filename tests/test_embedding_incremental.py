"""Test real registry and chunk revisions in an isolated disposable PostgreSQL database."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from docx import Document
import numpy as np
from openpyxl import Workbook
import psycopg
import torch

from chunking.config import ChunkingConfig
from chunking.tokenizer import ChunkTokenizer
from embedding.batch import BatchSizes
from embedding.config import EmbeddingConfig
from embedding.incremental import LeaseLost, _finish, claim_revision, migrate_jobs, process_family, profile_fingerprint, renew_claim
from embedding.migrate import migrate
from embedding.model import DenseEmbedder
from ingestion import registry
from ingestion.processing import process


class TestEmbedder:
    device = torch.device("cpu")
    config = EmbeddingConfig(device="cpu")

    def encode(self, texts, *, batch_size):
        output = np.zeros((len(texts), self.config.dimensions), dtype=np.float32)
        output[:, 0] = 1
        return output


class InterruptedEmbedder:
    def __init__(self, worker):
        self.worker, self.calls = worker, 0
        self.config, self.device = worker.config, worker.device

    def encode(self, texts, *, batch_size):
        self.calls += 1
        if self.calls == 2:
            raise KeyboardInterrupt
        return self.worker.encode(texts, batch_size=batch_size)


@unittest.skipUnless(os.getenv("EMBEDDING_REVISION_TEST_DSN"), "Set EMBEDDING_REVISION_TEST_DSN to a disposable database")
class RevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dsn = os.environ["EMBEDDING_REVISION_TEST_DSN"]
        cls.conn = psycopg.connect(cls.dsn, autocommit=True)
        cls.addClassCleanup(cls.conn.close)
        if cls.conn.execute("SELECT to_regnamespace('ingestion'), to_regnamespace('embedding')").fetchone() != (None, None):
            raise RuntimeError("Revision tests require an empty disposable database")
        registry.migrate(cls.conn)
        migrate(cls.conn)
        migrate_jobs(cls.conn)
        migrate_jobs(cls.conn)
        cls.tokenizer = ChunkTokenizer(ChunkingConfig())
        cls.worker = (DenseEmbedder(EmbeddingConfig(device="cuda:0", precision="fp16"))
                      if os.getenv("EMBEDDING_TEST_CUDA") == "1" else TestEmbedder())

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.study = "OPS-TEST"
        self.records = []

    def add_record(self, family, fmt):
        record = dict(study_id=self.study, family_id=family, document_id=family + "-v01",
                      version=1, effective_date="2026-01-01", path=f"{family}.{fmt}", format=fmt,
                      kind="osd" if fmt == "docx" else "budget", access_scope=f"{self.study}/operations")
        self.records.append(record)
        return self.root / record["path"]

    def scan(self):
        (self.root / "manifest.json").write_text(json.dumps({"documents": self.records}), encoding="utf-8")
        changes, jobs = registry.reconcile(self.conn, self.root)
        return changes, jobs

    def stage(self):
        changes, jobs = self.scan()
        self.assertTrue(all(status == "complete" for _, status in process(self.conn, self.root, self.root / "cache", jobs)))
        return changes

    def run_family(self, family, worker=None, *, conn=None):
        return process_family(conn or self.conn, self.study, family, self.tokenizer, worker or self.worker,
                              batch_sizes=BatchSizes((1, 1, 1, 1)))

    @staticmethod
    def write_word(path, sections):
        document = Document()
        for heading, paragraph in sections:
            document.add_heading(heading, 1)
            document.add_paragraph(paragraph)
        document.save(path)

    @staticmethod
    def write_excel(path, hours):
        workbook = Workbook()
        workbook.active.title = "Transport"
        workbook.active.append(["Route", "Hours"])
        workbook.active.append(["Scheduled pickup", hours])
        sheet = workbook.create_sheet("Laboratory")
        sheet.append(["Process", "Threshold"])
        sheet.append(["Accession", 19])
        workbook.save(path)
        workbook.close()

    def assert_counts(self, label, result, *, status="ready", unchanged=0, modified=0, added=0, obsolete=0, avoided=0):
        self.assertEqual(result["status"], status, result)
        expected = (unchanged, modified, added, obsolete, avoided)
        fields = ("unchanged", "modified", "added", "obsolete", "gpu_computations_avoided")
        self.assertEqual(tuple(result.get(key, 0) for key in fields), expected)
        stats = result.get("stats", {})
        print(json.dumps({"scenario": label, "status": status, **dict(zip(fields, expected)),
                          "cache_hit_rate": result.get("cache_hit_rate"), "cache_hits": stats.get("cache_hits", 0),
                          "gpu_misses": stats.get("cache_misses", 0)}), flush=True)

    def test_revision_lifecycle_and_interrupted_restart(self):
        word = self.add_record("GUIDE", "docx")
        sheet = self.add_record("SCHEDULE", "xlsx")
        original = [("Intake", "Record the incoming specimen code."),
                    ("Handling", "Store the package in the marked tray.")]
        self.write_word(word, original)
        self.write_excel(sheet, 12)
        self.assertEqual([change[2] for change in self.stage()], ["new", "new"])
        first = self.run_family("GUIDE")
        self.assert_counts("initial word", first, added=2)
        self.assert_counts("initial workbook", self.run_family("SCHEDULE"), added=2)
        self.assert_counts("unchanged", self.run_family("GUIDE"), status="unchanged", unchanged=2, avoided=2)

        updated = [("Intake", "Record the incoming specimen code and its receipt time."), original[1]]
        self.write_word(word, updated)
        self.stage()
        latest = self.run_family("GUIDE")
        self.assert_counts("paragraph edit", latest, unchanged=1, modified=1, obsolete=2, avoided=1)

        self.write_word(word, [*updated, ("Escalation", "Notify the duty coordinator for an unreadable seal.")])
        self.stage()
        self.assert_counts("section added", self.run_family("GUIDE"), unchanged=2, added=1, obsolete=2, avoided=2)

        self.write_excel(sheet, 15)
        self.stage()
        self.assert_counts("table cell edit", self.run_family("SCHEDULE"), unchanged=1, modified=1, obsolete=2, avoided=1)
        self.assertIsNone(self.conn.execute("""
            SELECT active_version_id FROM ingestion.documents WHERE study_id=%s AND family_id='GUIDE'
            """, (self.study,)).fetchone()[0])

        self.records.pop(0)
        self.assertIn((self.study, "GUIDE", "deleted", None), self.scan()[0])
        deleted = self.run_family("GUIDE")
        self.assert_counts("document deletion", deleted, status="deleted", obsolete=7)
        self.assertEqual(len(set(deleted["obsolete_ids"])), 7)
        self.assertEqual(self.conn.execute("""
            SELECT count(*) FROM embedding.indexing_candidates WHERE study_id=%s AND family_id='GUIDE'
            """, (self.study,)).fetchone(), (0,))

        pending = self.add_record("RESTART", "docx")
        self.write_word(pending, [("Seals", "Compare the barcode to the exception register."),
                                  ("Signoff", "Confirm the authorized courier signature."),
                                  ("Audit", "File the verified packet in the archive.")])
        self.stage()
        before, = self.conn.execute("SELECT count(*) FROM embedding.dense_embeddings").fetchone()
        with self.assertRaises(KeyboardInterrupt):
            self.run_family("RESTART", InterruptedEmbedder(self.worker))
        self.assertEqual(self.conn.execute("SELECT count(*) FROM embedding.dense_embeddings").fetchone(), (before + 1,))
        self.assertEqual(self.run_family("RESTART")["status"], "busy")
        self.conn.execute("""
            UPDATE embedding.revision_jobs SET lease_until=clock_timestamp() WHERE status='running'
            """)
        with psycopg.connect(self.dsn, autocommit=True) as restarted:
            self.assert_counts("restart", self.run_family("RESTART", conn=restarted), added=3, avoided=1)

    def test_stale_worker_cannot_finish_after_lease_or_desired_revision_changes(self):
        self.study = "OPS-LEASE"
        path = self.add_record("LEASE", "docx")
        self.write_word(path, [("Approval", "Keep the signed temperature record.")])
        self.stage()
        profile = profile_fingerprint(self.worker.config, self.worker.device.type, self.tokenizer.config.fingerprint)
        _, first = claim_revision(self.conn, self.study, "LEASE", profile, 1800)
        with psycopg.connect(self.dsn, autocommit=True) as other:
            self.assertEqual(claim_revision(other, self.study, "LEASE", profile, 1800), ("busy", None))
        self.conn.execute("UPDATE embedding.revision_jobs SET lease_until=clock_timestamp() WHERE id=%s", (first.job_id,))
        with psycopg.connect(self.dsn, autocommit=True) as other:
            _, second = claim_revision(other, self.study, "LEASE", profile, 1800)
        with self.assertRaises(LeaseLost):
            renew_claim(self.conn, first, 1800)
        self.write_word(path, [("Approval", "Keep both signed temperature records.")])
        self.stage()
        with self.assertRaises(LeaseLost):
            _finish(self.conn, second, profile, [], None)
        self.assert_counts("superseding revision", self.run_family("LEASE"), added=1)
        with self.assertRaises(LeaseLost):
            renew_claim(self.conn, second, 1800)
        self.assertNotEqual(self.conn.execute("""
            SELECT version_id FROM embedding.indexing_candidates WHERE study_id=%s
            """, (self.study,)).fetchone(), (second.version_id,))
