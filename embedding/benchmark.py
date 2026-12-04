"""Benchmark dense inference on a bounded, reproducible corpus sample."""

import argparse
from dataclasses import dataclass, replace
import gc
import json
import math
from pathlib import Path
from random import Random
from statistics import mean
import sys
from time import perf_counter

import numpy as np
import torch

from .config import EmbeddingConfig, TOKEN_BUCKETS as BUCKETS
from .model import DenseEmbedder, _load_model, resolve_device
from .verify import _sync


SIZES = (1, 4, 8, 16, 32, 64)
PER_BUCKET = 128
MIB = 2**20


@dataclass(frozen=True)
class Sample:
    occurrence_id: str
    text: str
    tokens: int


class BatchReduced(Exception):
    """FlagEmbedding retried a smaller physical batch."""


def select_samples(root: Path, seed: int):
    report = json.loads((root / "final-validation-report.json").read_bytes())
    documents = report["documents"]
    if report["errors"] or any(entry["status"] != "validated" for entry in documents.values()):
        raise ValueError("The chunk corpus must pass validation before benchmarking")
    counts = [0] * len(BUCKETS)
    pools = [[] for _ in BUCKETS]
    rng = Random(seed)
    for doc_id, entry in sorted(documents.items()):
        path = root / doc_id[:5] / f"{doc_id}.json"
        bundle = json.loads(path.read_bytes())
        if bundle["status"] != "complete" or len(bundle["chunks"]) != entry["chunks"]:
            raise ValueError(f"{doc_id} does not match its validated chunk count")
        for chunk in bundle["chunks"]:
            tokens = chunk["provenance"]["token_count"]
            if not 1 <= tokens <= BUCKETS[-1][1]:
                raise ValueError(f"Unexpected token count in {doc_id}: {tokens}")
            bucket = next(i for i, (_, high) in enumerate(BUCKETS) if tokens <= high)
            counts[bucket] += 1
            pool = pools[bucket]
            slot = counts[bucket] - 1 if len(pool) < PER_BUCKET else rng.randrange(counts[bucket])
            if slot < PER_BUCKET:
                sample = Sample(chunk["occurrence_id"], chunk["text"], tokens)
                if slot == len(pool):
                    pool.append(sample)
                else:
                    pool[slot] = sample
    if any(len(pool) != PER_BUCKET for pool in pools) or sum(counts) != report["total_chunks"]:
        raise ValueError("Corpus counts differ from validation or a bucket cannot supply 128 chunks")
    return [sorted(pool, key=lambda s: (s.tokens, s.occurrence_id)) for pool in pools], counts


def make_batches(pools, size: int):
    # Evenly sample the token-length distribution within each seeded reservoir.
    groups = [[pool[(2 * i + 1) * len(pool) // (2 * size)] for i in range(size)] for pool in pools]
    interleaved = [sample for quartet in zip(*groups) for sample in quartet]
    return groups, [interleaved[i:i + size] for i in range(0, len(interleaved), size)]


def set_memory_guard(device, headroom_mib: int) -> dict:
    headroom = headroom_mib * MIB
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        headroom = max(headroom, total // 5)
        limit = free - headroom
        if limit <= 0:
            raise RuntimeError("Insufficient available CUDA memory for the requested headroom")
        torch.cuda.set_per_process_memory_fraction(limit / total, device)
        return {"total_bytes": total, "initial_free_bytes": free, "headroom_bytes": headroom,
                "allocator_limit_bytes": limit}
    if device.type == "mps":
        recommended = torch.mps.recommended_max_memory()
        headroom = max(headroom, recommended // 5)
        limit = recommended - headroom
        if limit <= 0:
            raise RuntimeError("MPS recommended working set is smaller than the requested headroom")
        torch.mps.set_per_process_memory_fraction(limit / recommended)
        return {"recommended_working_set_bytes": recommended, "headroom_bytes": headroom,
                "allocator_limit_bytes": limit}
    return {}


def _oom_count(device) -> int:
    return torch.cuda.memory_stats(device).get("num_ooms", 0) if device.type == "cuda" else 0


def run_batch(embedder: DenseEmbedder, batch: list[Sample], guard: dict) -> tuple[dict, np.ndarray | None]:
    device = embedder.device
    width = max(sample.tokens for sample in batch)
    input_tokens = sum(sample.tokens for sample in batch)
    shapes = []

    def inspect_forward(_, args):
        ids = args[0]["input_ids"]
        if ids.device.type != device.type or (device.type == "cuda" and ids.device != device):
            raise BatchReduced("Forward moved away from the selected accelerator")
        if tuple(ids.shape) != (len(batch), width):
            raise BatchReduced(f"FlagEmbedding physical batch changed to {tuple(ids.shape)}")
        shapes.append(tuple(ids.shape))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    before = _oom_count(device)
    handle = embedder._model.model.register_forward_pre_hook(inspect_forward)
    result = {"status": "ok", "chunks": len(batch), "input_tokens": input_tokens,
              "max_input_tokens": width, "padded_tokens": len(batch) * width, "seconds": None, "dtype": None,
              "peak_allocated_bytes": None, "peak_reserved_bytes": None}
    vectors = None
    _sync(device)
    started = perf_counter()
    try:
        vectors = embedder.encode([sample.text for sample in batch], batch_size=len(batch))
        _sync(device)
        if not shapes:
            raise BatchReduced("No model forward pass was observed")
        result.update(seconds=perf_counter() - started, dtype=str(vectors.dtype))
    except Exception as error:
        oom_count = _oom_count(device) - before
        is_oom = isinstance(error, torch.OutOfMemoryError) or oom_count or "out of memory" in str(error).lower()
        if not is_oom and not isinstance(error, BatchReduced):
            raise
        result.update(status="oom" if is_oom else "batch_reduced", error=str(error))
    finally:
        handle.remove()
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device), free_after_bytes=free)
        if result["status"] == "ok" and free < guard["headroom_bytes"]:
            result.update(status="unsafe_headroom", error="Available CUDA memory fell below the reserve")
    elif device.type == "mps":
        result["driver_allocated_after_bytes"] = torch.mps.driver_allocated_memory()
    result["allocator_ooms"] = _oom_count(device) - before
    result["forward_calls"] = len(shapes)
    return result, vectors if result["status"] == "ok" else None


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"status": "not_run", "attempted_batches": 0}
    passed = [row for row in rows if row["status"] == "ok"]
    status = next((row["status"] for row in rows if row["status"] != "ok"), "ok")
    out = {"status": status, "attempted_batches": len(rows), "completed_batches": len(passed),
           "peak_allocated_bytes": max((r["peak_allocated_bytes"] for r in rows if r["peak_allocated_bytes"] is not None), default=None),
           "peak_reserved_bytes": max((r["peak_reserved_bytes"] for r in rows if r["peak_reserved_bytes"] is not None), default=None),
           "oom_failures": sum(r["status"] == "oom" for r in rows), "batches": rows}
    if passed:
        latencies = sorted(r["seconds"] for r in passed)
        total = sum(latencies)
        tokens, padded, chunks = (sum(row[key] for row in passed) for key in ("input_tokens", "padded_tokens", "chunks"))
        out.update(chunks=chunks, input_tokens=tokens, chunks_per_second=chunks / total,
                   input_tokens_per_second=tokens / total, mean_batch_seconds=mean(latencies),
                   p95_batch_seconds=latencies[math.ceil(len(latencies) * 0.95) - 1],
                   padding_fraction=(padded - tokens) / padded, dtype=passed[0]["dtype"])
    return out


def _schedule(pools):
    jobs = {(arm, size): batches for size in SIZES for arm, batches in _arms(pools, size)}
    # Cover the small sizes, then prioritize short-input batch 32 and 64.
    return sorted(jobs.items(), key=lambda item: (item[0][1] > 16,
                  item[0][1] if item[0][1] <= 16 else 0,
                  item[0][0] == "mixed", BUCKET_ORDER.index(item[0][0]), item[0][1]))


BUCKET_ORDER = tuple(f"{low}-{high}" for low, high in BUCKETS) + ("mixed",)


def _arms(pools, size):
    groups, mixed = make_batches(pools, size)
    return [*((bucket, [batch]) for bucket, batch in zip(BUCKET_ORDER, groups)), ("mixed", mixed)]


def _rows(entries):
    return [{"layout": arm, "batch_size": size, **row} for (arm, size), row in entries.items()]


def sweep(embedder, pools, guard, seconds, progress):
    entries, vectors = {}, {}
    stalled = set()
    for sample in (pools[0][PER_BUCKET // 2], pools[-1][-1]):
        warmup, _ = run_batch(embedder, [sample], guard)
        if warmup["status"] != "ok":
            return entries, vectors, [warmup]
    deadline = perf_counter() + seconds
    for (arm, size), batches in _schedule(pools):
        key = arm, size
        if arm in stalled or perf_counter() >= deadline:
            entries[key] = {"status": "blocked_by_smaller_batch" if arm in stalled else "time_budget", "attempted_batches": 0}
            continue
        if embedder.device.type == "cuda":
            # Compare each configuration from the same resident-weight allocator state.
            torch.cuda.empty_cache()
        rows, group_vectors = [], {}
        for batch in batches:
            row, dense = run_batch(embedder, batch, guard)
            rows.append(row)
            if dense is None:
                stalled.add(arm)
                break
            group_vectors.update((sample.occurrence_id, vector) for sample, vector in zip(batch, dense))
        entries[key] = summarize(rows)
        if entries[key]["status"] == "ok":
            vectors[key] = group_vectors
        print(f"{embedder.config.precision} {arm} batch={size} {entries[key]['status']}", file=sys.stderr, flush=True)
        progress(entries)
    for size in SIZES:
        bucket_rows = [entries[f"{low}-{high}", size] for low, high in BUCKETS]
        if all(row["status"] == "ok" for row in bucket_rows):
            key = "bucketed", size
            entries[key] = summarize([batch for row in bucket_rows for batch in row["batches"]])
            vectors[key] = {id_: vec for low, high in BUCKETS for id_, vec in vectors[f"{low}-{high}", size].items()}
        else:
            entries["bucketed", size] = {"status": "incomplete_buckets", "attempted_batches": 0}
    return entries, vectors, []


def cosine_metrics(left: dict, right: dict) -> dict:
    ids = sorted(left.keys() & right.keys())
    if not ids:
        return {"pairs": 0}
    a = np.asarray([left[id_] for id_ in ids], dtype=np.float64)
    b = np.asarray([right[id_] for id_ in ids], dtype=np.float64)
    scores = np.clip((a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)), -1, 1)
    return {"pairs": len(ids), "min": float(scores.min()), "mean": float(scores.mean()),
            "p05": float(np.quantile(scores, 0.05)), "max": float(scores.max())}


def benchmark(root, config, precisions, seed, seconds, headroom_mib, checkpoint):
    pools, corpus_counts = select_samples(root, seed)
    device = resolve_device(config.device)
    guard = set_memory_guard(device, headroom_mib)
    report = {"seed": seed, "model": config.model_name, "revision": config.model_revision, "device": str(device),
              "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
              "torch_version": torch.__version__, "memory_guard": guard, "seconds_per_precision": seconds,
              "buckets": [{"range": f"{low}-{high}", "corpus_count": count,
                           "sample": [{"occurrence_id": sample.occurrence_id, "tokens": sample.tokens} for sample in pool]}
                          for (low, high), count, pool in zip(BUCKETS, corpus_counts, pools)], "precision_runs": {}}
    outputs = {}
    for precision in precisions:
        if device.type == "cpu" and precision == "fp16":
            report["precision_runs"][precision] = {"status": "cpu_fp16_unsupported"}
            continue
        started = perf_counter()
        embedder = DenseEmbedder(replace(config, device=str(device), precision=precision))
        _sync(device)
        load_seconds = perf_counter() - started
        print(f"{precision} loaded in {load_seconds:.2f}s on {device}", file=sys.stderr, flush=True)
        run = {"status": "running", "load_seconds": load_seconds, "configurations": []}
        report["precision_runs"][precision] = run

        def progress(entries):
            run["configurations"] = _rows(entries)
            checkpoint(report)

        entries, vectors, failures = sweep(embedder, pools, guard, seconds, progress)
        outputs[precision] = vectors
        recommendations = {}
        for low, high in BUCKETS:
            bucket = f"{low}-{high}"
            candidates = [(size, row) for (arm, size), row in entries.items() if arm == bucket and row["status"] == "ok"]
            if candidates:
                size, row = max(candidates, key=lambda item: item[1]["chunks_per_second"])
                recommendations[bucket] = {"batch_size": size, "chunks_per_second": row["chunks_per_second"],
                                           "peak_reserved_bytes": row["peak_reserved_bytes"]}
        estimate = sum(count / recommendations[f"{low}-{high}"]["chunks_per_second"]
                       for (low, high), count in zip(BUCKETS, corpus_counts)) if len(recommendations) == len(BUCKETS) else None
        report["precision_runs"][precision] = {"status": "warmup_failed" if failures else "tested",
            "load_seconds": load_seconds, "wall_seconds": perf_counter() - started, "warmup_failures": failures,
            "config_fingerprint": embedder.config.fingerprint,
            "weight_dtypes": sorted({str(p.dtype) for p in embedder._model.model.parameters()}),
            "recommended_bucket_batches": recommendations, "estimated_local_corpus_seconds": estimate,
            "configurations": _rows(entries)}
        checkpoint(report)
        del embedder
        _load_model.cache_clear()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()
    left, right = (outputs.get(name, {}) for name in ("fp16", "fp32"))
    for run in report["precision_runs"].values():
        for row in run.get("configurations", []):
            key = row["layout"], row["batch_size"]
            row["fp16_vs_fp32_cosine"] = cosine_metrics(left.get(key, {}), right.get(key, {}))
    flattened = [{id_: vec for group in runs.values() for id_, vec in group.items()} for runs in (left, right)]
    report["fp16_vs_fp32_cosine"] = cosine_metrics(*flattened)
    report["unique_timed_chunks"] = {precision: len({id_ for group in runs.values() for id_ in group})
                                     for precision, runs in outputs.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=Path("data/chunks"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("both", "fp16", "fp32"), default="both")
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--seconds-per-precision", type=int, default=300)
    parser.add_argument("--headroom-mib", type=int, default=512)
    args = parser.parse_args()
    if args.seconds_per_precision < 1 or args.headroom_mib < 1:
        parser.error("The time budget and memory headroom must be positive")
    if args.report and args.report.resolve().is_relative_to(args.chunks.resolve()):
        parser.error("Save the report outside the chunk directory")
    precisions = ("fp16", "fp32") if args.precision == "both" else (args.precision,)
    def checkpoint(report):
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            temp = args.report.with_suffix(args.report.suffix + ".tmp")
            temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            temp.replace(args.report)

    report = benchmark(args.chunks, EmbeddingConfig(device=args.device), precisions, args.seed,
                       args.seconds_per_precision, args.headroom_mib, checkpoint)
    checkpoint(report)
    totals = {key: value for key, value in report.items() if key not in {"precision_runs", "buckets"}}
    for precision, run in report["precision_runs"].items():
        totals[precision] = {key: value for key, value in run.items() if key != "configurations"}
    print(json.dumps(totals if args.report else report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
