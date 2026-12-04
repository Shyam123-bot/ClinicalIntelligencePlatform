"""Exercise Phase 1 against the pinned BGE-M3 tokenizer."""

from dataclasses import asdict, replace
from hashlib import sha256
import json
import unittest

from chunking.config import ChunkingConfig
from chunking.schema import DocumentMetadata, build_occurrence
from chunking.tokenizer import ChunkTokenizer
from ingestion.contracts import ChunkOccurrence


class ConfigTests(unittest.TestCase):
    def test_invalid_settings(self):
        for changes in ({"target_tokens": 0}, {"max_tokens": 767}, {"overlap_tokens": -1},
                        {"overlap_tokens": 768}, {"target_tokens": 768.0},
                        {"overlap_tokens": False}, {"embedding_model": ""}, {"version": " "}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                ChunkingConfig(**changes)

    def test_fingerprint_covers_settings(self):
        config = ChunkingConfig()
        self.assertEqual(config.fingerprint, ChunkingConfig().fingerprint)
        for changes in ({"target_tokens": 700}, {"max_tokens": 1200}, {"overlap_tokens": 0},
                        {"version": "next"}, {"tokenizer_revision": "another"}):
            with self.subTest(changes=changes):
                self.assertNotEqual(config.fingerprint, replace(config, **changes).fingerprint)


class TokenizerTests(unittest.TestCase):
    def test_count_encode_decode_and_tokenizer_reuse(self):
        tokenizer = ChunkTokenizer(ChunkingConfig())
        ids = [33600, 31, 8999]
        self.assertEqual(tokenizer.encode("hello world"), ids)
        self.assertEqual(tokenizer.decode(ids), "hello world")
        self.assertEqual(tokenizer.count("hello world"), 3)
        self.assertEqual(tokenizer.count("hello world", add_special_tokens=True), 5)
        self.assertEqual(tokenizer.count("hello " * 1200, add_special_tokens=True), 2403)
        self.assertIs(tokenizer._tokenizer, ChunkTokenizer(ChunkingConfig(target_tokens=700))._tokenizer)

    def test_hard_limit_includes_prefix_and_special_tokens(self):
        tokenizer = ChunkTokenizer(ChunkingConfig())
        text = ("hello " * 511).rstrip()
        self.assertEqual(tokenizer.validate_input(text), 1024)
        with self.assertRaisesRegex(ValueError, "maximum is 1024"):
            tokenizer.validate_input(text, prefix="Study OPS-A\n")
        short = ChunkTokenizer(ChunkingConfig(target_tokens=4, max_tokens=4, overlap_tokens=0))
        with self.assertRaisesRegex(ValueError, "5 tokens"):
            short.validate_input("hello world")

    def test_split_preserves_source_and_uses_exact_prefixed_budget(self):
        tokenizer = ChunkTokenizer(ChunkingConfig(target_tokens=16, max_tokens=24, overlap_tokens=3))
        text = "  Sample\t01\n  \u4fdd\u5b58: 2 \u00b0C.\n" * 6
        prefix = "Lab report\n"
        parts = tokenizer.split(text, prefix=prefix)
        self.assertGreater(len(parts), 1)
        self.assertEqual("".join(parts), text)
        self.assertTrue(all(0 < tokenizer.validate_input(part, prefix=prefix) <= 16 for part in parts))
        self.assertEqual(tokenizer.overlap_tokens(text), tokenizer.encode(text)[-3:])
        self.assertEqual(ChunkTokenizer(ChunkingConfig(overlap_tokens=0)).overlap_tokens(text), [])
        with self.assertRaises(ValueError):
            tokenizer.split(text, prefix=prefix, budget=2)


class SchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = ChunkTokenizer(ChunkingConfig())

    def setUp(self):
        self.record = {"document_id": "OPS-A-PRO-v01", "family_id": "OPS-A-PRO", "study_id": "OPS-A",
                       "version": 1, "effective_date": "2026-01-01", "access_scope": "OPS-A/operations",
                       "path": "OPS-A/protocols/example.pdf", "format": "pdf", "sha256": "a" * 64,
                       "kind": "protocol", "status": "issued"}
        self.bundle = {field: self.record[field] for field in
                       ("document_id", "study_id", "version", "effective_date", "access_scope")}
        self.bundle.update(document_type="protocol", source={field: self.record[field] for field in
                                                            ("path", "format", "sha256")})
        self.document = DocumentMetadata.from_extraction(self.bundle, self.record)
        self.pdf = {"page": 1, "bbox": [1, 2, 10, 20], "coordinate_system": "top_left_points"}

    def test_manifest_and_registry_supply_revision_identity(self):
        registry_record = dict(self.record)
        del registry_record["status"]
        canonical = json.dumps(registry_record, sort_keys=True, separators=(",", ":"))
        fingerprint = sha256(canonical.encode()).hexdigest()
        self.assertEqual(self.document.revision_fingerprint, fingerprint)
        self.assertEqual(DocumentMetadata.from_extraction(self.bundle, registry_record,
                                                          revision_fingerprint=fingerprint), self.document)
        with self.assertRaisesRegex(ValueError, "family_id"):
            DocumentMetadata.from_extraction(self.bundle, {**self.record, "family_id": None})
        with self.assertRaisesRegex(ValueError, "provenance"):
            DocumentMetadata.from_extraction(self.bundle, {**self.record, "sha256": "b" * 64})

    def build(self, text="TAT was 36 hours.", *, ordinal=0, elements=None, **options):
        return build_occurrence(self.document, self.tokenizer, text, ordinal=ordinal,
                                elements=elements if elements is not None else [{"order": 4, "source_location": self.pdf}],
                                content_type="text", section="Lab results", prefix="Site 104\n", **options)

    def test_occurrence_and_content_have_independent_identity(self):
        original = self.build()
        self.assertIsInstance(original, ChunkOccurrence)
        self.assertEqual(original, self.build())
        self.assertNotEqual(original.occurrence_id, self.build(ordinal=1).occurrence_id)
        revised = self.build("TAT was 35 hours.")
        self.assertEqual(original.occurrence_id, revised.occurrence_id)
        self.assertNotEqual(original.content_sha256, revised.content_sha256)
        moved = self.build(elements=[{"order": 4, "source_location": {**self.pdf, "page": 2}}])
        self.assertNotEqual(original.occurrence_id, moved.occurrence_id)
        self.assertEqual(original.content_sha256, moved.content_sha256)
        self.assertEqual(original.text, "Site 104\nTAT was 36 hours.")
        self.assertEqual(original.content_sha256, sha256(original.text.encode("utf-8")).hexdigest())

    def test_serialization_preserves_pdf_word_and_excel_provenance(self):
        locations = {
            "pdf": [self.pdf, {**self.pdf, "page": 2}],
            "docx": [{"authored_page": 2, "block": 9}],
            "xlsx": [{"sheet": "Approved services", "range": "A4:B8"}],
        }
        for fmt, source_locations in locations.items():
            with self.subTest(fmt=fmt):
                primary = source_locations[0]
                element = {"order": 4, "source_location": primary, "source_locations": source_locations}
                record = {**self.record, "format": fmt, "path": f"OPS-A/example.{fmt}"}
                bundle = {**self.bundle, "source": {field: record[field] for field in ("path", "format", "sha256")}}
                self.document = DocumentMetadata.from_extraction(bundle, record)
                options = {"table_rows": (1, 5)} if fmt == "xlsx" else {"visual_verification": {"status": "unverified"}}
                chunk = self.build(elements=[element], **options)
                saved = json.loads(json.dumps(asdict(chunk)))["provenance"]
                self.assertEqual(saved, {**asdict(self.document), "content_type": "text", "section": "Lab results",
                                        "ordinal": 0, "source_element_orders": [4],
                                        "source_locations": [{"element_order": 4, **loc} for loc in source_locations],
                                        "token_count": self.tokenizer.validate_input(chunk.text),
                                        "embedding_prefix": "Site 104\n",
                                        "chunking_config_fingerprint": self.tokenizer.config.fingerprint,
                                        **({"table_rows": [1, 5]} if fmt == "xlsx" else options)})
