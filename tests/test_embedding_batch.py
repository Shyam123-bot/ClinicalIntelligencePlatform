"""Exercise the streaming worker without allocating a model or GPU memory."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from chunking.__main__ import _signature
from embedding.batch import BatchSizes, BatchStats, embed_chunks, iter_validated_chunks
from embedding.config import EmbeddingConfig


def item(index, tokens=25):
    return {"occurrence_id": f"chunk-{index}", "content_sha256": f"hash-{index}", "text": str(index),
            "provenance": {"token_count": tokens, "source_locations": [{"page": index + 1}]}}


class FakeEmbedder:
    def __init__(self, capacity=None):
        self.device = torch.device("cpu")
        self.config = EmbeddingConfig(device="cpu")
        self.capacity = capacity
        self.calls = []

    def encode(self, texts, *, batch_size):
        self.calls.append(batch_size)
        if self.capacity is not None and batch_size > self.capacity:
            raise torch.OutOfMemoryError("injected allocator failure")
        dtype = "float16" if self.config.precision == "fp16" else "float32"
        return np.repeat(np.asarray(texts, dtype=dtype)[:, None], self.config.dimensions, axis=1)


class BatchProcessingTests(unittest.TestCase):
    def test_streaming_retries_same_occurrences_and_drains_partial_batch(self):
        chunks = [item(i) for i in range(7)]
        model, stats = FakeEmbedder(capacity=2), BatchStats()
        results = list(embed_chunks(iter(chunks), model, stats=stats, batch_sizes=BatchSizes((4, 2, 2, 1))))
        self.assertEqual(model.calls, [4, 2, 2, 2, 1])
        self.assertEqual([result.occurrence_id for result in results], [chunk["occurrence_id"] for chunk in chunks])
        for index, (result, source) in enumerate(zip(results, chunks)):
            self.assertEqual((result.content_sha256, result.provenance), (source["content_sha256"], source["provenance"]))
            self.assertEqual((result.vector[0], result.vector.shape, result.vector.dtype), (index, (1024,), np.float32))
        self.assertEqual((stats.completed, stats.oom_events, stats.retries, stats.failures), (7, 1, 1, 0))
        self.assertEqual((stats.drain_batches, stats.max_buffered_chunks, stats.final_batch_sizes[0]), (1, 4, 2))

    def test_terminal_oom_names_occurrence_and_records_failure(self):
        model, stats = FakeEmbedder(capacity=0), BatchStats()
        with self.assertRaisesRegex(RuntimeError, "chunk-9"):
            list(embed_chunks([item(9)], model, stats=stats))
        self.assertEqual((stats.completed, stats.oom_events, stats.failures), (0, 1, 1))
        self.assertIn("chunk-9", stats.last_error)

    def test_flag_internal_cuda_recovery_keeps_successful_outputs(self):
        model, stats = FakeEmbedder(), BatchStats()
        model.device = torch.device("cuda:0")
        model.config = replace(model.config, device="cuda:0", precision="fp16")
        with (patch("embedding.batch._cuda_ooms", side_effect=[0, 1, 1, 1]),
              patch("embedding.batch._memory_stats"), patch("embedding.batch.torch.cuda.reset_peak_memory_stats")):
            rows = list(embed_chunks([item(i) for i in range(6)], model, stats=stats,
                                     batch_sizes=BatchSizes((4, 2, 2, 1))))
        self.assertEqual(model.calls, [4, 2])
        self.assertEqual([row.occurrence_id for row in rows], [f"chunk-{i}" for i in range(6)])
        self.assertTrue(all(row.vector.dtype == np.float16 for row in rows))
        self.assertEqual((stats.completed, stats.library_recoveries, stats.retries), (6, 1, 0))

    def test_length_buckets_flush_independently_and_preserve_source(self):
        model, stats = FakeEmbedder(), BatchStats()
        chunks = [item(i, length) for i, length in enumerate([128, 129, 257, 513, 1024, 128])]
        rows = list(embed_chunks(iter(chunks), model, stats=stats, batch_sizes=BatchSizes((2, 2, 2, 2))))
        self.assertEqual([row.occurrence_id for row in rows], ["chunk-3", "chunk-4", "chunk-0", "chunk-5", "chunk-1", "chunk-2"])
        self.assertEqual(model.calls, [2, 2, 1, 1])
        self.assertEqual(stats.tokens, 2179)

    def test_validated_reader_rejects_tampered_document(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "OPS-A" / "d.json"
            path.parent.mkdir()
            bundle = {"document": {"study_id": "OPS-A", "document_id": "d"}, "chunks": [item(1)],
                      "status": "complete", "validation": {"errors": []}}
            bundle["output_sha256"] = _signature(bundle)
            report = {"errors": {}, "selected": 1, "documents": {"d": {"status": "validated", "chunks": 1,
                                                                    "validation": {"errors": []}}}}
            (root / "final-validation-report.json").write_text(json.dumps(report), encoding="utf-8")
            path.write_text(json.dumps(bundle), encoding="utf-8")
            self.assertEqual(list(iter_validated_chunks(root)), [item(1)])
            bundle["chunks"][0]["text"] = "modified"
            path.write_text(json.dumps(bundle), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differs from its validated output"):
                list(iter_validated_chunks(root))
