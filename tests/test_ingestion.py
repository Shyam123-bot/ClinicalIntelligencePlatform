"""Exercise the registry using a disposable PostgreSQL database and temporary documents."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

@unittest.skipUnless(os.getenv("INGESTION_TEST_DSN"), "Set INGESTION_TEST_DSN to a disposable PostgreSQL database")
class IngestionTests(unittest.TestCase):
    def test_reconcile_resume_and_preserve_history(self):
        from docx import Document
        import psycopg

        from ingestion.processing import process
        from ingestion.registry import claim, finish, migrate, reconcile

        dsn = os.environ["INGESTION_TEST_DSN"]
        with TemporaryDirectory() as directory, psycopg.connect(dsn, autocommit=True) as conn:
            self.assertIsNone(conn.execute("SELECT to_regnamespace('ingestion')::text").fetchone()[0])
            migrate(conn)
            migrate(conn)
            root = Path(directory)
            cache = root / "saved"
            source = root / "file.docx"
            manifest = root / "manifest.json"
            record = dict(study_id="STUDY", family_id="FAMILY", document_id="FAMILY-v01", version=1,
                          path=source.name, kind="osd", format="docx", effective_date="2026-01-01")
            key = ("STUDY", "FAMILY")

            def write_source(text):
                doc = Document()
                doc.add_heading("Operations", 1)
                doc.add_paragraph(text)
                doc.save(source)

            def inventory(*records):
                manifest.write_text(json.dumps({"documents": records}), encoding="utf-8")

            def pointer():
                return conn.execute("SELECT active_version_id, desired_version_id FROM ingestion.documents").fetchone()

            write_source("Original instructions")
            inventory(record)
            changes, [first] = reconcile(conn, root)
            self.assertEqual(changes, [(*key, "new", first)])
            self.assertEqual(list(process(conn, root, cache, [first])), [(first, "complete")])
            conn.execute("UPDATE ingestion.documents SET active_version_id = %s", (first,))
            self.assertEqual(reconcile(conn, root)[0], [(*key, "unchanged", first)])
            self.assertEqual(list(process(conn, root, cache, [first])), [])

            write_source("Corrected instructions")
            changes, [second] = reconcile(conn, root)
            self.assertEqual(changes, [(*key, "modified", second)])
            self.assertNotEqual(first, second)
            self.assertEqual(pointer(), (first, second))
            self.assertEqual(reconcile(conn, root)[0], [(*key, "unchanged", second)])

            token, _ = claim(conn, second)
            with psycopg.connect(dsn, autocommit=True) as other:
                self.assertIsNone(claim(other, second))
                other.execute("UPDATE ingestion.versions SET lease_until = clock_timestamp() WHERE id = %s", (second,))
                self.assertEqual(list(process(other, root, cache, [second])), [(second, "complete")])
            self.assertFalse(finish(conn, second, token, {"status": "failed"}))
            self.assertEqual(pointer(), (first, second))
            before, after = conn.execute("SELECT bundle FROM ingestion.versions ORDER BY id").fetchall()
            self.assertEqual(before[0]["elements"][-1]["text"], "Original instructions")
            self.assertEqual(after[0]["elements"][-1]["text"], "Corrected instructions")

            saved = cache / "STUDY" / "FAMILY-v02.json"
            saved.parent.mkdir(parents=True)
            third_record = {**record, "document_id": "FAMILY-v02", "version": 2, "effective_date": "2026-02-01"}
            inventory(record, third_record)
            with self.assertRaises(ValueError):
                reconcile(conn, root, {("STUDY", "UNKNOWN")})
            self.assertEqual(pointer(), (first, second))
            changes, [_, third] = reconcile(conn, root, {key})
            self.assertEqual(changes, [(*key, "modified", third)])
            cached = {**after[0], "document_id": "FAMILY-v02", "version": 2, "effective_date": "2026-02-01"}
            saved.write_text(json.dumps(cached), encoding="utf-8")
            self.assertEqual(list(process(conn, root, cache, [third])), [(third, "complete")])
            self.assertEqual(json.loads(saved.read_bytes()), cached)
            self.assertEqual(conn.execute("SELECT bundle FROM ingestion.versions WHERE id = %s", (third,)).fetchone()[0],
                             cached)

            source.unlink()
            with self.assertRaises(FileNotFoundError):
                reconcile(conn, root)
            self.assertEqual(pointer(), (first, third))
            inventory()
            self.assertEqual(reconcile(conn, root), ([(*key, "deleted", None)], []))
            self.assertEqual(pointer(), (None, None))
            self.assertEqual(reconcile(conn, root), ([], []))
            self.assertEqual(conn.execute("SELECT count(*) FROM ingestion.versions").fetchone()[0], 3)
