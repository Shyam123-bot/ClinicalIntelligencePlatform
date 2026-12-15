"""Validate collection compatibility and opt in to a Qdrant Cloud smoke test."""

from contextlib import closing
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from qdrant_client import models
from qdrant_client.http.exceptions import UnexpectedResponse

from indexing.collection import check_health, ensure_collection, validate_collection
from indexing.config import QdrantSettings


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.client.collection_exists.return_value = True
        self.dense = models.VectorParams(size=1024, distance=models.Distance.COSINE, datatype=models.Datatype.FLOAT16)
        self.params = SimpleNamespace(vectors={"dense": self.dense},
                                      sparse_vectors={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
                                      shard_number=1, replication_factor=1)
        self.config = SimpleNamespace(params=self.params, hnsw_config=SimpleNamespace(m=16, ef_construct=100))
        self.client.get_collection.return_value = SimpleNamespace(config=self.config, status="green", points_count=7)

    def test_compatible_existing_collection_is_kept(self):
        self.assertEqual(ensure_collection(self.client)["points_count"], 7)
        self.client.create_collection.assert_not_called()
        self.client.delete_collection.assert_not_called()

    def test_incompatible_existing_collection_reports_mismatches_without_writes(self):
        self.params.vectors = {"dense": models.VectorParams(size=768, distance=models.Distance.DOT)}
        self.params.sparse_vectors = {"bm25": models.SparseVectorParams()}
        self.params.shard_number = 2
        self.params.replication_factor = 2
        self.config.hnsw_config.ef_construct = 50
        with self.assertRaises(ValueError) as error:
            ensure_collection(self.client)
        for field in ("size", "distance", "datatype", "sparse_modifier", "shard_number", "replication_factor", "ef_construct"):
            self.assertIn(field, str(error.exception))
        self.client.create_collection.assert_not_called()
        self.client.delete_collection.assert_not_called()

    def test_named_hnsw_override_is_validated(self):
        self.dense.hnsw_config = models.HnswConfigDiff(m=8)
        with self.assertRaisesRegex(ValueError, "dense_hnsw_m"):
            validate_collection(self.client)

    def test_concurrent_create_revalidates_the_winner(self):
        self.client.collection_exists.side_effect = [False, True]
        self.client.create_collection.side_effect = UnexpectedResponse(409, "Conflict", b"", {})
        self.assertFalse(ensure_collection(self.client)["created"])
        self.client.get_collection.assert_called_once_with("clinical_chunks")

    def test_missing_dotenv_settings_are_required_before_connection(self):
        with patch("indexing.config.dotenv_values", return_value={}), patch("indexing.config.QdrantClient") as client:
            with self.assertRaisesRegex(ValueError, "QDRANT_URL, QDRANT_API_KEY"):
                QdrantSettings.from_dotenv()
        client.assert_not_called()

    def test_cloud_url_requires_https_and_keeps_key_out_of_repr(self):
        with patch("indexing.config.dotenv_values", return_value={"QDRANT_URL": "http://example.test",
                                                                 "QDRANT_API_KEY": "fixture-key"}):
            with self.assertRaisesRegex(ValueError, "HTTPS"):
                QdrantSettings.from_dotenv()
        with patch("indexing.config.dotenv_values", return_value={"QDRANT_URL": "https://example.test/",
                                                                 "QDRANT_API_KEY": "fixture-key"}):
            settings = QdrantSettings.from_dotenv()
        self.assertEqual(settings.url, "https://example.test")
        self.assertNotIn("fixture-key", repr(settings))


@unittest.skipUnless(os.getenv("INDEXING_TEST_CLOUD") == "1", "Requires cloud credentials and disposable collection writes")
class CloudSmokeTest(unittest.TestCase):
    def test_insert_search_and_payload_across_clients(self):
        settings = QdrantSettings.from_dotenv()
        client = settings.client()
        self.addCleanup(client.close)
        check_health(client)

        name = f"clinical_chunks_test_{uuid4().hex}"
        self.assertFalse(client.collection_exists(name))
        self.addCleanup(client.delete_collection, name)
        self.assertTrue(ensure_collection(client, name)["created"])
        self.assertFalse(ensure_collection(client, name)["created"])

        ids = [str(uuid4()), str(uuid4())]
        dense = [[1.0, 0.0] + [0.0] * 1022, [0.0, 1.0] + [0.0] * 1022]
        sparse = [models.SparseVector(indices=[index], values=[1.0]) for index in (11, 99)]
        payloads = [{"document_id": f"SYNTHETIC-{i}", "source": {"page": i, "box": [1, 2, 3, 4]},
                     "tags": ["fixture"], "verified": False} for i in (1, 2)]
        points = [models.PointStruct(id=point_id, vector={"dense": dv, "bm25": sv}, payload=payload)
                  for point_id, dv, sv, payload in zip(ids, dense, sparse, payloads)]
        client.upsert(name, points, wait=True)

        def verify_points(reader):
            self.assertEqual(reader.count(name, exact=True).count, 2)
            for query, using, expected in ((dense[0], "dense", 0), (sparse[1], "bm25", 1)):
                hit, = reader.query_points(name, query=query, using=using, limit=1, with_payload=True).points
                self.assertEqual(hit.id, ids[expected])
                self.assertEqual(hit.payload, payloads[expected])
            stored = {point.id: point.payload for point in reader.retrieve(name, ids, with_payload=True)}
            self.assertEqual(stored, dict(zip(ids, payloads)))

        verify_points(client)
        with closing(settings.client()) as second_client:
            validate_collection(second_client, name)
            verify_points(second_client)
