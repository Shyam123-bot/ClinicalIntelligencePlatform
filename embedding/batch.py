"""Stream verified chunk records through a single dense embedding worker."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from hashlib import sha256
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from chunking.__main__ import _signature

from .cache import EmbeddingCache
from .config import TOKEN_BUCKETS
from .model import DenseEmbedder


LOG = logging.getLogger(__name__)


def bucket_index(tokens: int) -> int:
    if type(tokens) is not int or not 1 <= tokens <= TOKEN_BUCKETS[-1][1]:
        raise ValueError(f"Invalid chunk token count {tokens!r}")
    return next(i for i, (_, upper) in enumerate(TOKEN_BUCKETS) if tokens <= upper)


@dataclass(frozen=True)
class BatchSizes:
    sizes: tuple[int, int, int, int]

    def __post_init__(self):
        if len(self.sizes) != len(TOKEN_BUCKETS) or any(type(size) is not int or size < 1 for size in self.sizes):
            raise ValueError("Provide four positive integer batch sizes")

    @classmethod
    def for_worker(cls, embedder: DenseEmbedder) -> "BatchSizes":
        if embedder.device.type == "cuda" and embedder.config.precision == "fp16":
            return cls((16, 4, 8, 4))
        return cls((4, 2, 2, 1))


@dataclass(frozen=True)
class EmbeddedChunk:
    occurrence_id: str
    content_sha256: str
    provenance: dict
    vector: np.ndarray


@dataclass
class BatchStats:
    completed: int = 0
    tokens: int = 0
    attempts: int = 0
    batches: int = 0
    drain_batches: int = 0
    oom_events: int = 0
    retries: int = 0
    library_recoveries: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    cache_deduplicated: int = 0
    failures: int = 0
    last_error: str | None = None
    max_buffered_chunks: int = 0
    final_batch_sizes: tuple[int, ...] = ()
    elapsed_seconds: float = 0.0
    inference_seconds: float = 0.0
    peak_allocated_bytes: int | None = None
    peak_reserved_bytes: int | None = None
    max_observed_mps_driver_bytes: int | None = None

    @property
    def chunks_per_second(self) -> float:
        return self.completed / self.elapsed_seconds if self.elapsed_seconds else 0.0

    @property
    def tokens_per_second(self) -> float:
        return self.tokens / self.elapsed_seconds if self.elapsed_seconds else 0.0


def _document_plan(path: Path, validated: dict) -> dict:
    bundle = json.loads(path.read_bytes())
    chunks = bundle["chunks"]
    document = bundle["document"]
    if (bundle["status"] != "complete" or bundle["validation"]["errors"]
            or document["document_id"] != path.stem or document["study_id"] != path.parent.name
            or len(chunks) != validated["chunks"] or bundle["output_sha256"] != _signature(bundle)):
        raise ValueError(f"Chunk file differs from its validated output: {path}")
    return bundle


def iter_validated_plans(root: Path, document_ids: set[str] | None = None) -> Iterator[dict]:
    """Retain the validation index and decode one document file at a time."""
    report = json.loads((root / "final-validation-report.json").read_bytes())
    pending = report["documents"]
    if (report["errors"] or not pending or len(pending) != report["selected"]
            or any(entry["status"] != "validated" or entry["validation"]["errors"] for entry in pending.values())):
        raise ValueError("A successful validation report is required")
    if document_ids is not None:
        if missing := document_ids - pending.keys():
            raise ValueError(f"Document absent from validation report: {min(missing)}")
        pending = {key: pending[key] for key in document_ids}
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            if document_ids is not None and path.stem not in document_ids:
                continue
            entry = pending.pop(path.stem, None)
            if entry is None:
                raise ValueError(f"Unexpected or duplicate document output: {path}")
            yield _document_plan(path, entry)
    if pending:
        raise ValueError(f"Missing {len(pending)} validated documents, including {next(iter(pending))}")


def iter_validated_chunks(root: Path) -> Iterator[dict]:
    for plan in iter_validated_plans(root):
        yield from plan["chunks"]


def _cuda_ooms(device: torch.device) -> int:
    return torch.cuda.memory_stats(device).get("num_ooms", 0) if device.type == "cuda" else 0


def _memory_stats(device: torch.device, stats: BatchStats) -> None:
    if device.type == "cuda":
        stats.peak_allocated_bytes = torch.cuda.max_memory_allocated(device)
        stats.peak_reserved_bytes = torch.cuda.max_memory_reserved(device)
    elif device.type == "mps":
        observed = torch.mps.driver_allocated_memory()
        stats.max_observed_mps_driver_bytes = max(stats.max_observed_mps_driver_bytes or 0, observed)


def _encode_batch(embedder: DenseEmbedder, chunks: list[dict], index: int,
                  limits: list[int], stats: BatchStats) -> Iterator[tuple[list[dict], np.ndarray]]:
    device = embedder.device
    dtype = np.dtype("float16" if embedder.config.precision == "fp16" else "float32")
    offset = 0
    while offset < len(chunks):
        batch = chunks[offset:offset + limits[index]]
        before = _cuda_ooms(device)
        started = perf_counter()
        stats.attempts += 1
        vectors = None
        try:
            vectors = embedder.encode([chunk["text"] for chunk in batch], batch_size=len(batch))
        except (RuntimeError, IndexError) as error:
            delta = _cuda_ooms(device) - before
            if not (delta or isinstance(error, torch.OutOfMemoryError) or
                    (device.type == "mps" and "out of memory" in str(error).lower())):
                raise
            stats.oom_events += max(1, delta)
            if len(batch) == 1:
                raise RuntimeError(f"{device} exhausted memory on occurrence {batch[0]['occurrence_id']}") from error
        else:
            if vectors.shape != (len(batch), embedder.config.dimensions) or vectors.dtype != dtype:
                raise RuntimeError(f"Unexpected dense output shape or dtype: {vectors.shape}, {vectors.dtype}")
        finally:
            stats.inference_seconds += perf_counter() - started
            _memory_stats(device, stats)

        if vectors is not None:
            delta = _cuda_ooms(device) - before
            if delta:
                # FlagEmbedding recovered internally. Keep its output, then lower later requests.
                stats.oom_events += delta
                stats.library_recoveries += 1
                limits[index] = max(1, len(batch) // 2)
            offset += len(batch)
            stats.batches += 1
            yield batch, vectors
            continue

        # The failed call produced no rows. Keep the same offset and release its traceback before retrying.
        limits[index] = max(1, len(batch) // 2)
        stats.retries += 1
        LOG.warning("OOM on %s in bucket %s. Retrying batch %d at size %d", device, TOKEN_BUCKETS[index],
                    len(batch), limits[index])
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()


def _emit(chunks: list[dict], vectors: Iterable[np.ndarray], stats: BatchStats) -> Iterator[EmbeddedChunk]:
    for chunk, vector in zip(chunks, vectors, strict=True):
        provenance = chunk["provenance"]
        stats.completed += 1
        stats.tokens += provenance["token_count"]
        yield EmbeddedChunk(chunk["occurrence_id"], chunk["content_sha256"], provenance, vector)


def _process_batch(embedder: DenseEmbedder, chunks: list[dict], index: int, limits: list[int],
                   stats: BatchStats, cache: EmbeddingCache | None) -> Iterator[EmbeddedChunk]:
    if cache is None:
        for batch, vectors in _encode_batch(embedder, chunks, index, limits, stats):
            yield from _emit(batch, vectors, stats)
        return

    unique = {}
    for chunk in chunks:
        content = chunk["content_sha256"]
        if sha256(chunk["text"].encode("utf-8")).hexdigest() != content:
            raise ValueError(f"Content hash differs from the embedding input for occurrence {chunk['occurrence_id']}")
        unique.setdefault(content, chunk)

    found = cache.get_many(unique)
    misses = [chunk for content, chunk in unique.items() if content not in found]
    hits = sum(chunk["content_sha256"] in found for chunk in chunks)
    stats.cache_hits += hits
    stats.cache_misses += len(misses)
    stats.cache_deduplicated += len(chunks) - hits - len(misses)
    for batch, vectors in _encode_batch(embedder, misses, index, limits, stats):
        found.update(cache.put_many({chunk["content_sha256"]: vector for chunk, vector in zip(batch, vectors, strict=True)}))

    yield from _emit(chunks, (found[chunk["content_sha256"]] for chunk in chunks), stats)


def embed_chunks(chunks: Iterable[dict], embedder: DenseEmbedder, *, stats: BatchStats,
                 batch_sizes: BatchSizes | None = None, cache: EmbeddingCache | None = None) -> Iterator[EmbeddedChunk]:
    """Yield completed embeddings in batch order with the original source metadata."""
    started = perf_counter()
    limits = list((batch_sizes or BatchSizes.for_worker(embedder)).sizes)
    pending = [[] for _ in TOKEN_BUCKETS]
    if embedder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(embedder.device)
    try:
        if cache is not None:
            cache.require_worker(embedder.config, embedder.device.type)
        for chunk in chunks:
            tokens = chunk["provenance"]["token_count"]
            if tokens > embedder.config.max_input_tokens:
                raise ValueError(f"Chunk {chunk['occurrence_id']} exceeds the worker token limit")
            index = bucket_index(tokens)
            bucket = pending[index]
            bucket.append(chunk)
            stats.max_buffered_chunks = max(stats.max_buffered_chunks, sum(map(len, pending)))
            if len(bucket) == limits[index]:
                yield from _process_batch(embedder, bucket, index, limits, stats, cache)
                bucket.clear()
        for index, bucket in enumerate(pending):
            if bucket:
                stats.drain_batches += 1
                yield from _process_batch(embedder, bucket, index, limits, stats, cache)
                bucket.clear()
    except Exception as error:
        stats.failures += 1
        stats.last_error = str(error)
        raise
    finally:
        stats.final_batch_sizes = tuple(limits)
        stats.elapsed_seconds = perf_counter() - started
        _memory_stats(embedder.device, stats)
