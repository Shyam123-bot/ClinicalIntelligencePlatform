"""Check point joins, retry boundaries and checkpoint replay without external writes."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import UUID

import httpx
from qdrant_client import models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from indexing.bm25 import BM25
from indexing.collection import COLLECTION
from indexing.points import SparseBundle, batches, dense_batch, point_id
from indexing.upsert import TEST_COLLECTION_PREFIX, upload_staged
from ingestion.contracts import ChunkOccurrence


NAME = TEST_COLLECTION_PREFIX + "a" * 32
GENERATION = "fixture"


class TestStore:
    def __init__(self):
        self.points = {}
        self.calls = []

    def upsert(self, name, points, wait):
        if not wait:
            raise AssertionError("Upload must wait for confirmed writes")
        self.calls.append([point.id for point in points])
        self.points.update({str(point.id): point for point in points})
        return SimpleNamespace(status=models.UpdateStatus.COMPLETED)

    def retrieve(self, name, ids, **kwargs):
        return [self.points[key] for key in ids if key in self.points]

    def count(self, name, **kwargs):
        return SimpleNamespace(count=len(self.points))


def staged(index: int) -> models.PointStruct:
    occurrence = str(UUID(int=index))
    return models.PointStruct(id=point_id(GENERATION, occurrence), vector={"dense": [1.0], "bm25": {"indices": [1], "values": [1.0]}},
                              payload={"occurrence_id": occurrence, "index_generation": GENERATION, "publication_eligible": False})


class PointInputTests(unittest.TestCase):
    def test_generation_scopes_point_id_and_batches_keep_tail(self):
        self.assertEqual(staged(1).id, staged(1).id)
        self.assertNotEqual(staged(1).id, point_id("another", staged(1).payload["occurrence_id"]))
        self.assertEqual(list(batches(range(5), 2)), [[0, 1], [2, 3], [4]])
        with self.assertRaises(ValueError):
            list(batches([], 513))

    def test_sparse_join_checks_hash_and_rejects_corrupt_vectors(self):
        digest = "a" * 64
        chunk = ChunkOccurrence("fixture", digest, "aspirin aspirin", {})
        bundle = SparseBundle(Path("unused"), "", "", {}, BM25.fit([chunk.text]))
        valid = {"occurrence_id": chunk.occurrence_id, "content_sha256": digest, "indices": [0], "values": [1.1]}
        self.assertEqual(bundle.vector(valid, chunk).indices, [0])
        with self.assertRaisesRegex(ValueError, "differs"):
            bundle.vector({**valid, "content_sha256": "b" * 64}, chunk)
        for replacement in ({"indices": [1]}, {"values": [float("nan")]}, {"values": []},
                            {"indices": [0, 0], "values": [1.0, 1.0]}):
            with self.subTest(replacement=replacement), self.assertRaisesRegex(ValueError, "Invalid BM25"):
                bundle.vector({**valid, **replacement}, chunk)

    def test_wrong_cache_key_is_rejected_before_loading_vectors(self):
        candidate = SimpleNamespace(job_id=17)
        chunk = ChunkOccurrence("fixture", "a" * 64, "aspirin", {"ordinal": 0})
        cache, conn = Mock(), Mock()
        conn.transaction.return_value = nullcontext()
        cache.key_for_content.return_value = b"expected"
        conn.execute.return_value.fetchall.return_value = [(17, chunk.occurrence_id, 0, chunk.content_sha256,
                                                              b"wrong", chunk.provenance)]
        with self.assertRaisesRegex(ValueError, "Dense cache binding differs"):
            dense_batch(conn, cache, [(candidate, 0, chunk)])
        cache.get_many.assert_not_called()


class UpsertTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.options = {"generation": GENERATION, "source_sha256": "source", "target_sha256": "target",
                        "checkpoint": Path(temporary.name) / "checkpoint.json", "expected_count": 3, "batch_size": 2}
        self.store = TestStore()
        self.points = [staged(index) for index in (1, 2, 3)]

    def test_json_roundtrip_uses_the_same_point_ids_and_checkpoint(self):
        loaded = [models.PointStruct.model_validate_json(point.model_dump_json()) for point in self.points]
        self.assertEqual(upload_staged(self.store, NAME, loaded, **self.options).written, 3)
        self.assertEqual(upload_staged(self.store, NAME, self.points, **self.options).resumed, 3)
        self.assertEqual(set(self.store.points), {str(point.id) for point in self.points})

    def test_transient_failure_retries_same_ids(self):
        original = self.store.upsert
        rate_limit = UnexpectedResponse(429, "Too Many Requests", b"", httpx.Headers({"Retry-After": "1"}))
        timeout = ResponseHandlingException(httpx.ReadTimeout("lost reply"))
        committed_reply = original(NAME, self.points[:2], True)
        with (patch("indexing.upsert.sleep") as delay,
              patch.object(self.store, "upsert", side_effect=[rate_limit, timeout, committed_reply,
                                                            SimpleNamespace(status=models.UpdateStatus.WAIT_TIMEOUT),
                                                            original(NAME, self.points[2:], True)]) as write):
            stats = upload_staged(self.store, NAME, self.points, **self.options)
        self.assertEqual((stats.written, stats.retries, stats.requests), (3, 3, 5))
        self.assertTrue(all(call.args[1] == self.points[:2] for call in write.call_args_list[:3]))
        self.assertEqual(delay.call_count, 3)

    def test_restart_replays_uncertain_write_and_checks_source_binding(self):
        original = self.store.upsert

        def stop_after_second_write(name, points, wait):
            reply = original(name, points, wait)
            if len(self.store.calls) == 2:
                raise KeyboardInterrupt
            return reply

        with patch.object(self.store, "upsert", side_effect=stop_after_second_write), self.assertRaises(KeyboardInterrupt):
            upload_staged(self.store, NAME, self.points, **self.options)
        self.assertEqual(len(self.store.points), 3)
        with self.assertRaisesRegex(ValueError, "Checkpoint"):
            upload_staged(self.store, NAME, self.points, **{**self.options, "source_sha256": "different"})
        resumed = upload_staged(self.store, NAME, self.points, **{**self.options, "batch_size": 1})
        self.assertEqual((resumed.resumed, resumed.written, len(self.store.points)), (2, 1, 3))
        self.assertEqual(upload_staged(self.store, NAME, self.points, **self.options).written, 0)
        self.store.points.clear()
        with self.assertRaisesRegex(ValueError, "Checkpoint prefix"):
            upload_staged(self.store, NAME, self.points, **self.options)

    def test_permanent_error_and_production_or_eligible_points_do_not_retry(self):
        with self.assertRaisesRegex(ValueError, "disposable"):
            upload_staged(self.store, COLLECTION, self.points, **self.options)
        self.points[0].payload["publication_eligible"] = True
        with self.assertRaisesRegex(ValueError, "publication"):
            upload_staged(self.store, NAME, self.points, **self.options)
        self.assertFalse(self.store.calls)
        self.points[0].payload["publication_eligible"] = False
        with patch.object(self.store, "upsert", side_effect=UnexpectedResponse(401, "Unauthorized", b"", {})) as write:
            with self.assertRaises(UnexpectedResponse):
                upload_staged(self.store, NAME, self.points, **self.options)
            write.assert_called_once()
        self.assertFalse(self.options["checkpoint"].exists())
