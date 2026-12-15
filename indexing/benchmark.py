"""Benchmark bounded staged upserts into a disposable Qdrant Cloud collection."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from hashlib import sha256
from itertools import islice
import json
from math import ceil
import os
from pathlib import Path
from random import Random
import re
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter
from uuid import uuid4

from dotenv import load_dotenv
import httpx
import numpy as np
import psutil
import psycopg
from qdrant_client import models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from .collection import COLLECTION, DENSE, SPARSE, check_health, ensure_collection
from .config import QdrantSettings
from .payload_indexes import ensure_payload_indexes
from .points import SparseBundle, batches, iter_points
from .sparse import candidate_plans, read_candidates, write_json
from .upsert import TEST_COLLECTION_PREFIX, upload_staged


SAMPLE_COUNTS = {"pdf": 688, "docx": 128, "xlsx": 208}
SAMPLE_STUDIES = "ABCD"
BATCH_SIZES = (64, 128, 256, 512)
SEED = 20261204


def prepare_sample(root: Path, bundle: SparseBundle, generation: str, spool: Path) -> dict:
    started = perf_counter()
    profile, = {candidate.profile_sha256 for candidate in bundle.candidates.values()}
    live = read_candidates(profile)
    if live != bundle.candidates:
        raise ValueError("Current candidate revisions and the saved BM25 snapshot differ")
    documents = {f"OPS-{study}-{kind}" for study in SAMPLE_STUDIES for kind in ("PRO-v03", "OSD-v04", "BUD-v03")}
    candidates = {key: live[key] for key in sorted(documents)}
    by_format = defaultdict(list)
    for plan in candidate_plans(root, candidates):
        by_format[plan["document"]["source"]["format"]].extend(row["occurrence_id"] for row in plan["chunks"])
    rng = Random(SEED)
    selected = {identifier for fmt, n in SAMPLE_COUNTS.items() for identifier in rng.sample(sorted(by_format[fmt]), n)}
    if len(selected) != sum(SAMPLE_COUNTS.values()):
        raise ValueError("Sample contains duplicate chunk occurrences")
    raw_bytes = 0
    formats = Counter()
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True, connect_timeout=10) as conn:
        points = iter_points(conn, root, bundle, candidates, generation=generation, selected=selected)
        with spool.open("w", encoding="utf-8", newline="\n") as file, closing(points):
            for point in points:
                formats[point.payload["citation"]["source"]["format"]] += 1
                raw_bytes += 2048 + 8 * len(point.vector[SPARSE].indices)
                file.write(point.model_dump_json() + "\n")
        with conn.transaction():
            conn.execute("SET TRANSACTION READ ONLY")
            active, = conn.execute("SELECT count(active_version_id) FROM ingestion.documents").fetchone()
    if formats != SAMPLE_COUNTS:
        raise ValueError("Assembled sample format counts differ")
    return {"formats": dict(formats), "documents": sorted(documents), "points": len(selected), "seed": SEED,
            "preparation_seconds": perf_counter() - started, "raw_vector_bytes": raw_bytes,
            "point_jsonl_bytes": spool.stat().st_size, "source_sha256": bundle.source_fingerprint(selected),
            "active_revisions": active, "embedding_profile": profile, "bm25_snapshot": bundle.snapshot_sha256}


def spool_points(path: Path):
    with path.open("rb") as file:
        for line in file:
            yield models.PointStruct.model_validate_json(line)


@contextmanager
def rss_sample():
    process = psutil.Process()
    start = process.memory_info().rss
    memory = {"baseline_bytes": start, "peak_bytes": start}
    stopped = Event()

    def sample():
        while not stopped.wait(0.01):
            memory["peak_bytes"] = max(memory["peak_bytes"], process.memory_info().rss)

    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield memory
    finally:
        stopped.set()
        thread.join()
        memory["peak_bytes"] = max(memory["peak_bytes"], process.memory_info().rss)
        memory["peak_delta_bytes"] = memory["peak_bytes"] - start


def cloud_resources(http: httpx.Client, name: str | None = None) -> dict:
    metrics = http.get("/metrics")
    metrics.raise_for_status()
    found = {}
    for key in ("memory_resident_bytes", "cpu_cores_used", 'quota_exceeded{resource="memory"}', 'quota_exceeded{resource="disk"}'):
        hit = re.search(rf"^{re.escape(key)}\s+([0-9.eE+-]+)$", metrics.text, re.MULTILINE)
        if not hit:
            raise ValueError(f"Missing Cloud metric {key}")
        found[key] = float(hit[1])
    if any(value for key, value in found.items() if key.startswith("quota_exceeded")) or found["memory_resident_bytes"] >= 750_000_000:
        raise RuntimeError("Cloud telemetry crossed the benchmark resource guard")
    if name:
        telemetry = http.get("/telemetry", params={"details_level": 3})
        telemetry.raise_for_status()
        collection = next(item for item in telemetry.json()["result"]["collections"]["collections"] if item["id"] == name)
        shards = [shard["local"] for shard in collection["shards"]]
        for key in ("num_points", "vectors_size_bytes", "payloads_size_bytes"):
            found[key] = sum(shard[key] for shard in shards)
    return found


def verify_points(client, name: str, expected_points, expected_count: int) -> dict:
    min_cosine, max_abs = 1.0, 0.0
    checked = 0
    for group in batches(expected_points, 64):
        rows = client.retrieve(name, [str(point.id) for point in group], with_payload=True, with_vectors=True)
        found = {str(row.id): row for row in rows}
        if len(found) != len(group):
            raise ValueError("Qdrant vector readback returned missing or duplicate IDs")
        for expected in group:
            row = found[str(expected.id)]
            if row.payload != expected.payload or set(row.vector) != {DENSE, SPARSE}:
                raise ValueError(f"Invalid Qdrant payload or named vectors for {expected.id}")
            sparse, source = row.vector[SPARSE], expected.vector[SPARSE]
            if (sparse.indices != source.indices or not np.array_equal(np.asarray(sparse.values, dtype=np.float32),
                                                                       np.asarray(source.values, dtype=np.float32))):
                raise ValueError(f"Qdrant sparse weights differ for {expected.id}")
            dense = np.asarray(row.vector[DENSE], dtype=np.float64)
            source = np.asarray(expected.vector[DENSE], dtype=np.float64)
            normalized = source / np.linalg.norm(source)
            norm = np.linalg.norm(dense)
            if dense.shape != (1024,) or not np.isfinite(dense).all() or abs(norm - 1) > 0.002:
                raise ValueError(f"Qdrant dense shape or norm is invalid for {expected.id}")
            cosine = float(np.dot(dense, normalized) / norm)
            absolute = float(np.max(np.abs(dense - normalized)))
            if cosine < 0.999999 or absolute > 0.00025:
                raise ValueError(f"Qdrant dense vector differs beyond FP16 cosine tolerance for {expected.id}")
            min_cosine, max_abs = min(min_cosine, cosine), max(max_abs, absolute)
            checked += 1
    if checked != expected_count or client.count(name, exact=True).count != expected_count:
        raise ValueError("Exact Qdrant coverage differs from the prepared sample")
    return {"verified_points": checked, "min_dense_cosine": min_cosine, "max_dense_absolute_error": max_abs}


def measure_arm(client, http, name: str, spool: Path, size: int, options: dict, requests: list) -> dict:
    ensure_collection(client, name)
    ensure_payload_indexes(client, name)
    requests.clear()
    with rss_sample() as memory, closing(spool_points(spool)) as points:
        started = perf_counter()
        stats = upload_staged(client, name, points, batch_size=size, **options)
        elapsed = perf_counter() - started
    row = {"batch_size": size, "points": stats.written, "requests": stats.requests, "retries": stats.retries,
           "elapsed_seconds": elapsed, "points_per_second": stats.written / elapsed,
           "mean_upsert_call_ms": stats.request_seconds / stats.requests * 1000, **memory}
    latencies = sorted(item[2] for item in requests)
    row.update(http_mean_ms=mean(latencies) * 1000, http_p95_ms=latencies[ceil(0.95 * len(latencies)) - 1] * 1000,
               request_body_bytes=sum(item[0] for item in requests), response_body_bytes=sum(item[1] for item in requests))
    count = client.count(name, exact=True).count
    if count != options["expected_count"]:
        raise ValueError("Exact test collection count differs after upload")
    row["exact_count"] = count
    row["cloud"] = cloud_resources(http, name)
    return row


def interruption_test(client, name: str, spool: Path, options: dict) -> dict:
    ensure_collection(client, name)
    ensure_payload_indexes(client, name)
    options = {**options, "expected_count": 39, "batch_size": 16}

    class Fault:
        def __init__(self, at: int, error: BaseException):
            self.calls, self.at, self.error = 0, at, error

        def __getattr__(self, name):
            return getattr(client, name)

        def upsert(self, *args, **kwargs):
            result = client.upsert(*args, **kwargs)
            self.calls += 1
            if self.calls == self.at:
                raise self.error
            return result

    def run(writer, settings):
        with closing(spool_points(spool)) as points:
            return upload_staged(writer, name, islice(points, 39), **settings)

    try:
        run(Fault(2, KeyboardInterrupt()), options)
    except KeyboardInterrupt:
        interrupted_count = client.count(name, exact=True).count
    else:
        raise ValueError("Interrupted write fixture did not interrupt")
    if interrupted_count != 32:
        raise ValueError("Interrupted fixture did not leave the expected two acknowledged server writes")
    fault = Fault(1, ResponseHandlingException(httpx.ReadTimeout("simulated lost upsert reply")))
    resumed = run(fault, options)
    repeated = run(client, {**options, "checkpoint": options["checkpoint"].with_suffix(".repeat")})
    completed = run(client, options)
    if (resumed.resumed, resumed.written, resumed.retries, repeated.written, completed.written) != (16, 23, 1, 39, 0):
        raise ValueError("Resume or retry did not match expected acknowledged progress")
    with closing(spool_points(spool)) as points:
        verified = verify_points(client, name, islice(points, 39), 39)
    return {"interrupted_remote_points": interrupted_count, "checkpoint_points": resumed.resumed,
            "resumed_writes": resumed.written, "retries": resumed.retries, "repeated_upserts": repeated.written,
            "completed_resume_writes": completed.written, **verified}


def benchmark(root: Path, bundle_path: Path, work: Path) -> dict:
    bundle = SparseBundle.open(bundle_path)
    settings = QdrantSettings.from_dotenv()
    generation = uuid4().hex
    name = TEST_COLLECTION_PREFIX + uuid4().hex
    spool = work / "sample.jsonl"
    sample = prepare_sample(root, bundle, generation, spool)
    print(f"Prepared {sample['points']} validated points", file=sys.stderr)
    requests = []

    def measure(request, call_next):
        if request.method != "PUT" or not request.url.path.endswith("/points"):
            return call_next(request)
        started = perf_counter()
        response = call_next(request)
        requests.append((len(request.content), len(response.content), perf_counter() - started))
        return response

    with (closing(settings.client(timeout=60)) as client,
          httpx.Client(base_url=settings.url, headers={"api-key": settings.api_key}, timeout=15) as http):
        client.http.client.add_middleware(measure)
        health, baseline = check_health(client), cloud_resources(http)
        production_points = client.count(COLLECTION, exact=True).count
        rows = []
        for size in BATCH_SIZES:
            options = {"generation": generation, "source_sha256": sample["source_sha256"],
                       "target_sha256": sha256(settings.url.encode()).hexdigest(), "expected_count": sample["points"],
                       "checkpoint": work / f"{size}.json"}
            try:
                rows.append(measure_arm(client, http, name, spool, size, options, requests))
                print(f"Verified exact point count for batch size {size}", file=sys.stderr)
                if size == BATCH_SIZES[-1]:
                    with closing(spool_points(spool)) as points:
                        verified = verify_points(client, name, points, sample["points"])
            finally:
                if client.collection_exists(name):
                    client.delete_collection(name)
        try:
            recovered = interruption_test(client, name, spool, {**options, "checkpoint": work / "interruption.json"})
        finally:
            if client.collection_exists(name):
                client.delete_collection(name)
        if client.collection_exists(name) or client.count(COLLECTION, exact=True).count != production_points:
            raise ValueError("Qdrant cleanup or production count verification failed")
        return {"qdrant": health, "production_points": production_points, "sample": sample, "baseline_cloud": baseline,
                "final_cloud": cloud_resources(http), "batch_results": rows, "readback": verified, "recovery": recovered,
                "test_collection_removed": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=Path("data/chunks"))
    parser.add_argument("--bm25", type=Path, default=Path("data/indexing/bm25"))
    parser.add_argument("--report", type=Path, default=Path("data/indexing/step4-benchmark.json"))
    args = parser.parse_args()
    load_dotenv()
    try:
        if not os.getenv("DATABASE_URL"):
            raise ValueError("Set DATABASE_URL in the environment or .env")
        if args.report.exists():
            raise ValueError("Choose a new report path")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.report.parent) as work:
            report = benchmark(args.chunks, args.bm25, Path(work))
        write_json(args.report, report)
    except (psycopg.Error, ResponseHandlingException, UnexpectedResponse, httpx.HTTPError) as error:
        parser.exit(1, f"Indexing benchmark service error: {type(error).__name__}\n")
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        parser.exit(1, f"Indexing benchmark: {error}\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
