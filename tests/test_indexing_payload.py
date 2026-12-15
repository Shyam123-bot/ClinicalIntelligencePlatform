"""Verify revision-bound payloads, index setup and Cloud filters with saved chunks."""

from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
import os
import unittest
from unittest.mock import Mock
from uuid import uuid4

from qdrant_client import models

from chunking.saved import iter_validated_plans
from chunking.schema import DocumentMetadata
from indexing.collection import COLLECTION, DENSE, SPARSE, ensure_collection
from indexing.config import QdrantSettings
from indexing.payload import IDENTITY_FIELDS, RegistryRevision, build_payload, validate_payload
from indexing.payload_indexes import INDEXES, ensure_payload_indexes, validate_payload_indexes
from ingestion.contracts import ChunkOccurrence


FIXTURES = {"OPS-A-CUR-20260331-v01": ("pdf", "chart"), "OPS-A-OSD-v04": ("word", "text"),
            "OPS-A-BUD-v03": ("excel", "table"), "OPS-A-BUD-v02": ("historical", "table"),
            "OPS-B-BUD-v03": ("other_study", "table")}


def saved_samples():
    samples = {}
    for version_id, plan in enumerate(iter_validated_plans(Path("data/chunks"), set(FIXTURES)), 1):
        doc = DocumentMetadata(**plan["document"])
        name, kind = FIXTURES[doc.document_id]
        chunks = [ChunkOccurrence(**chunk) for chunk in plan["chunks"]
                  if chunk["provenance"]["content_type"] == kind and chunk["provenance"]["section"]]
        samples[name] = RegistryRevision(version_id + 1000, doc), chunks
    return samples


class PayloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = saved_samples()

    def test_saved_text_and_full_provenance_are_preserved(self):
        for name in ("pdf", "word", "excel"):
            revision, chunks = self.samples[name]
            original = chunks[0]
            payload = build_payload(original, revision, generation="fixture")
            self.assertFalse(payload["publication_eligible"])
            self.assertEqual(payload["revision_id"], revision.id)
            self.assertEqual(payload["document_version"], revision.document.version)
            self.assertEqual(payload["text"], original.text)
            self.assertEqual(payload["occurrence_id"], original.occurrence_id)
            self.assertEqual(payload["content_sha256"], original.content_sha256)
            expected = {key: value for key, value in original.provenance.items()
                        if key not in (*IDENTITY_FIELDS, "version", "content_type")}
            self.assertEqual(payload["citation"], expected)
            location = payload["citation"]["source_locations"][0]
            if name == "pdf":
                self.assertIn("page", location)
                self.assertIn("bbox", location)
                self.assertIn("visual_verification", payload["citation"])
            elif name == "word":
                self.assertIn("block", location)
                self.assertIsInstance(payload["citation"]["section"], str)
            else:
                self.assertIn("sheet", location)
                self.assertTrue(payload["citation"]["worksheet_ranges"]["rows"])

    def test_required_fields_and_strict_types(self):
        revision, chunks = self.samples["excel"]
        payload = build_payload(chunks[0], revision, generation="fixture")
        for key, wrong in (("revision_id", True), ("publication_eligible", "false"), ("document_version", "3"),
                           ("index_generation", " "), ("access_scope", None), ("text", "  ")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_payload({**payload, key: wrong}, revision)
        del payload["study_id"]
        with self.assertRaisesRegex(ValueError, "study_id"):
            validate_payload(payload, revision)

    def test_wrong_revision_scope_and_source_rejected(self):
        revision, chunks = self.samples["excel"]
        old_revision, _ = self.samples["historical"]
        with self.assertRaisesRegex(ValueError, "registry revision"):
            build_payload(chunks[0], old_revision, generation="fixture")
        payload = build_payload(chunks[0], revision, generation="fixture")
        with self.assertRaisesRegex(ValueError, "registry revision"):
            validate_payload({**payload, "access_scope": "OPS-A/restricted"}, revision)
        payload["citation"]["source"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "registry revision"):
            validate_payload(payload, revision)

    def test_text_occurrence_and_source_location_are_validated(self):
        revision, chunks = self.samples["pdf"]
        payload = build_payload(chunks[0], revision, generation="fixture")
        with self.assertRaisesRegex(ValueError, "text SHA-256"):
            validate_payload({**payload, "text": "changed"}, revision)
        with self.assertRaisesRegex(ValueError, "occurrence ID"):
            validate_payload({**payload, "occurrence_id": str(uuid4())}, revision)
        payload["citation"]["source_locations"][0]["page"] = True
        with self.assertRaisesRegex(ValueError, "citation locations"):
            validate_payload(payload, revision)


class PayloadIndexTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.schema = {}
        self.client.get_collection.return_value = SimpleNamespace(payload_schema=self.schema)

    def test_creates_missing_indexes_and_second_init_skips_writes(self):
        def create(name, field_name, field_schema, wait):
            params = field_schema if isinstance(field_schema, models.IntegerIndexParams) else None
            kind = models.PayloadSchemaType(params.type.value) if params else field_schema
            self.assertTrue(wait)
            self.schema[field_name] = models.PayloadIndexInfo(data_type=kind, params=params, points=0)

        self.client.create_payload_index.side_effect = create
        self.assertEqual(set(ensure_payload_indexes(self.client)["created"]), set(INDEXES))
        self.client.create_payload_index.reset_mock()
        self.assertEqual(ensure_payload_indexes(self.client)["created"], [])
        self.client.create_payload_index.assert_not_called()

    def test_missing_and_incompatible_indexes_report_without_writes(self):
        with self.assertRaisesRegex(ValueError, "Missing payload indexes"):
            validate_payload_indexes(self.client)
        self.schema["revision_id"] = models.PayloadIndexInfo(data_type="integer", points=0)
        with self.assertRaisesRegex(ValueError, "range=False"):
            ensure_payload_indexes(self.client)
        self.schema["study_id"] = models.PayloadIndexInfo(data_type="bool", points=0)
        with self.assertRaisesRegex(ValueError, "study_id"):
            ensure_payload_indexes(self.client)
        self.client.create_payload_index.assert_not_called()


@unittest.skipUnless(os.getenv("INDEXING_TEST_CLOUD") == "1", "Requires a disposable Qdrant Cloud collection")
class CloudPayloadTests(unittest.TestCase):
    def test_filtered_dense_and_sparse_search_and_citation_roundtrip(self):
        samples = saved_samples()
        word_rev, word_chunks = samples["word"]
        # The corpus has one access scope per study. Add same-study permission variation in this fixture.
        restricted = "OPS-A/restricted"
        samples["word"] = replace(word_rev, document=replace(word_rev.document, access_scope=restricted)), [
            replace(word_chunks[0], provenance={**word_chunks[0].provenance, "access_scope": restricted})]
        payloads = {key: {**build_payload(chunks[0], revision, generation="verified"), "publication_eligible": True}
                    for key, (revision, chunks) in samples.items()}
        revision, chunks = samples["excel"]
        payloads["unverified"] = build_payload(chunks[1], revision, generation="verified")
        payloads["older_generation"] = {**payloads["excel"], "index_generation": "older"}
        ids = {name: number for number, name in enumerate(payloads, 1)}
        dense = [1.0] + [0.0] * 1023
        sparse = models.SparseVector(indices=[17], values=[1.0])
        points = [models.PointStruct(id=ids[name], vector={DENSE: dense, SPARSE: sparse}, payload=payload)
                  for name, payload in payloads.items()]
        filters = [({"study_id": "OPS-A"}, set(payloads) - {"other_study"}),
                   ({"study_id": "OPS-A", "access_scope": "OPS-A/operations"}, set(payloads) - {"word", "other_study"}),
                   ({"revision_id": revision.id}, {"excel", "unverified", "older_generation"}),
                   ({"revision_id": revision.id, "publication_eligible": True}, {"excel", "older_generation"}),
                   ({"revision_id": revision.id, "publication_eligible": True, "index_generation": "verified"}, {"excel"}),
                   ({"document_id": revision.document.document_id, "document_type": "budget", "chunk_type": "table"},
                    {"excel", "unverified", "older_generation"}),
                   ({"study_id": "OPS-A", "access_scope": "OPS-B/operations"}, set())]
        name = f"clinical_payload_test_{uuid4().hex}"
        timings = {DENSE: [], SPARSE: []}
        with closing(QdrantSettings.from_dotenv().client()) as client:
            production_count = client.count(COLLECTION, exact=True).count
            self.assertFalse(client.collection_exists(name))
            try:
                ensure_collection(client, name)
                started = perf_counter()
                self.assertEqual(set(ensure_payload_indexes(client, name)["created"]), set(INDEXES))
                init_seconds = perf_counter() - started
                self.assertEqual(ensure_payload_indexes(client, name)["created"], [])
                client.upsert(name, points, wait=True)
                stored = {item.id: item.payload for item in client.retrieve(name, list(ids.values()), with_payload=True)}
                self.assertEqual(stored, {ids[key]: payload for key, payload in payloads.items()})
                for key, point_id in ids.items():
                    expected_revision = samples[key][0] if key in samples else revision
                    validate_payload(stored[point_id], expected_revision)
                for conditions, expected in filters:
                    query_filter = models.Filter(must=[models.FieldCondition(key=key, match=models.MatchValue(value=value))
                                                       for key, value in conditions.items()])
                    for vector_name, query in ((DENSE, dense), (SPARSE, sparse)):
                        started = perf_counter()
                        hits = client.query_points(name, using=vector_name, query=query, query_filter=query_filter,
                                                   limit=len(points), with_payload=True).points
                        timings[vector_name].append(perf_counter() - started)
                        self.assertEqual({hit.id for hit in hits}, {ids[key] for key in expected}, conditions)
                        self.assertTrue(all(hit.payload == stored[hit.id] for hit in hits))
            finally:
                client.delete_collection(name)
            self.assertFalse(client.collection_exists(name))
            self.assertEqual(client.count(COLLECTION, exact=True).count, production_count)
        print(f"Cloud payloads: {len(points)} round-trips; {2 * len(filters)} filtered searches; "
              f"index creation {init_seconds:.3f}s; median request times "
              f"dense {median(timings[DENSE]) * 1e3:.1f}ms, sparse {median(timings[SPARSE]) * 1e3:.1f}ms")
