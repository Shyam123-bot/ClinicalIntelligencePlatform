"""Verify the dense cache in a unique PostgreSQL schema per test."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import os
from threading import Barrier
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import psycopg
from psycopg import sql
import torch

from embedding.batch import BatchSizes, BatchStats, embed_chunks
from embedding.cache import EmbeddingCache
from embedding.config import EmbeddingConfig
from embedding.migrate import migrate
from test_embedding_batch import FakeEmbedder, item


FP16 = EmbeddingConfig(device="cuda:0", precision="fp16")


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def unit_vector(index=0):
    vector = np.zeros(1024, dtype=np.float16)
    vector[index] = 1
    return vector


class NormalizedEmbedder(FakeEmbedder):
    def encode(self, texts, *, batch_size):
        self.calls.append(batch_size)
        return np.stack([unit_vector(int(text)) for text in texts])


@unittest.skipUnless(os.getenv("EMBEDDING_TEST_DSN"), "Set EMBEDDING_TEST_DSN for PostgreSQL cache tests")
class CacheTests(unittest.TestCase):
    def setUp(self):
        self.dsn = os.environ["EMBEDDING_TEST_DSN"]
        self.schema = "embedding_test_" + uuid4().hex
        self.table = sql.Identifier(self.schema, "dense_embeddings")
        self.conn = self.connect()
        self.addCleanup(self.conn.close)
        self.addCleanup(self.drop_schema)
        migrate(self.conn, schema=self.schema)

    def connect(self):
        return psycopg.connect(self.dsn, autocommit=True, connect_timeout=10)

    def drop_schema(self):
        self.conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(self.schema)))

    def cache(self, config=FP16, backend="cuda", connection=None):
        return EmbeddingCache(connection or self.conn, config, backend=backend, schema=self.schema)

    def test_migrate_and_reopen_preserve_native_fp16_bytes(self):
        key, vector = digest("specimen"), unit_vector()
        self.assertEqual(self.cache().get_many([key]), {})
        self.cache().put_many({key: vector})
        migrate(self.conn, schema=self.schema)
        with self.connect() as reopened:
            row = self.cache(connection=reopened).put_many({key: unit_vector(1)})[key]
            self.assertEqual((row.dtype, row.tobytes()), (np.dtype("float16"), vector.tobytes()))
        rows = self.conn.execute(sql.SQL(
            "SELECT pg_typeof(vector)::text, octet_length(vector), dimensions, dtype FROM {}"
        ).format(self.table)).fetchall()
        self.assertEqual(rows, [("bytea", 2048, 1024, "float16")])

    def test_model_revision_precision_token_limit_and_backend_isolate_entries(self):
        key = digest("shipment")
        self.cache().put_many({key: unit_vector()})
        variants = ((replace(FP16, model_name="another/bge-m3"), "cuda"),
                    (replace(FP16, model_revision="b" * 40), "cuda"),
                    (replace(FP16, precision="fp32"), "cuda"),
                    (replace(FP16, max_input_tokens=512), "cuda"),
                    (replace(FP16, device="auto"), "mps"))
        for config, backend in variants:
            with self.subTest(config=config, backend=backend):
                self.assertEqual(self.cache(config, backend).get_many([key]), {})
        resolved = self.cache(replace(FP16, device="auto"))
        self.assertEqual(resolved.get_many([key])[key].tobytes(), unit_vector().tobytes())

    def test_invalid_second_write_rolls_back_first_write(self):
        cache = self.cache()
        first, second = sorted((digest("first"), digest("second")), key=cache._key)
        with self.assertRaisesRegex(ValueError, "Invalid vector"):
            cache.put_many({first: unit_vector(), second: unit_vector().astype(np.float32)})
        self.assertEqual(cache.get_many([first, second]), {})
        self.assertEqual(self.conn.execute(sql.SQL("SELECT count(*) FROM {}").format(self.table)).fetchone(), (0,))

    def test_corrupt_values_are_misses_then_repaired(self):
        cache = self.cache()
        key = digest("corrupt")
        nan_vector = unit_vector()
        nan_vector[0] = np.nan
        corruptions = [
            (1024, "float16", nan_vector.tobytes()),
            (1024, "float16", (unit_vector() * 2).tobytes()),
            (512, "float16", unit_vector()[:512].tobytes()),
            (1024, "float32", unit_vector().astype("<f4").tobytes()),
        ]
        for dims, dtype, binary in corruptions:
            with self.subTest(dims=dims, dtype=dtype, binary_prefix=binary[:2]):
                cache.put_many({key: unit_vector()})
                self.conn.execute(sql.SQL("UPDATE {} SET dimensions=%s, dtype=%s, vector=%s WHERE cache_key=%s"
                                          ).format(self.table), (dims, dtype, binary, cache._key(key)))
                with self.assertLogs("embedding.cache", "WARNING"):
                    self.assertEqual(cache.get_many([key]), {})
                expected = unit_vector(1)
                self.assertEqual(cache.put_many({key: expected})[key].tobytes(), expected.tobytes())
                self.assertEqual(cache.get_many([key])[key].tobytes(), expected.tobytes())

    def test_concurrent_insert_and_repair_return_one_canonical_vector(self):
        key = digest("shared")
        for state in ("empty", "corrupt"):
            with self.subTest(state=state):
                if state == "corrupt":
                    self.conn.execute(sql.SQL("UPDATE {} SET vector=%s").format(self.table), (bytes(2048),))
                rendezvous = Barrier(2, timeout=10)

                def worker(index):
                    with self.connect() as connection:
                        rendezvous.wait()
                        return self.cache(connection=connection).put_many({key: unit_vector(index)})[key].tobytes()

                with ThreadPoolExecutor(max_workers=2) as executor:
                    left, right = executor.map(worker, (1, 2))
                self.assertEqual(left, right)
                self.assertIn(left, (unit_vector(1).tobytes(), unit_vector(2).tobytes()))
                self.assertEqual(self.conn.execute(sql.SQL("SELECT count(*) FROM {}").format(self.table)).fetchone(), (1,))

    def test_worker_reuses_duplicates_with_distinct_access_scopes_after_reopen(self):
        source = [item(i) for i in range(4)]
        for i, (chunk, text) in enumerate(zip(source, ("1", "1", "2", "1"))):
            chunk.update(text=text, content_sha256=digest(text))
            chunk["provenance"].update(document_id="a" if i < 2 else "b", access_scope=f"scope-{i}")
        model = NormalizedEmbedder()
        model.device = torch.device("cuda:0")
        model.config = FP16
        with (patch("embedding.batch._cuda_ooms", return_value=0), patch("embedding.batch._memory_stats"),
              patch("embedding.batch.torch.cuda.reset_peak_memory_stats")):
            first = BatchStats()
            cold = list(embed_chunks(source, model, stats=first, batch_sizes=BatchSizes((2, 2, 2, 1)), cache=self.cache()))
            self.assertEqual(model.calls, [1, 1])
            self.assertEqual((first.cache_hits, first.cache_misses, first.cache_deduplicated), (1, 2, 1))
            second = BatchStats()
            with self.connect() as reopened:
                warm = list(embed_chunks(source, model, stats=second, batch_sizes=BatchSizes((4, 2, 2, 1)),
                                         cache=self.cache(connection=reopened)))
            self.assertEqual((second.cache_hits, second.cache_misses, second.attempts), (4, 0, 0))
            self.assertEqual(model.calls, [1, 1])
        for chunk, first_row, last_row in zip(source, cold, warm, strict=True):
            self.assertEqual((last_row.occurrence_id, last_row.provenance, last_row.content_sha256),
                             (chunk["occurrence_id"], chunk["provenance"], chunk["content_sha256"]))
            self.assertEqual(first_row.vector.tobytes(), last_row.vector.tobytes())
