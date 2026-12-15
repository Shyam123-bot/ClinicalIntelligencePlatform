"""Benchmark exact and HNSW search on a disposable copy of cached corpus vectors."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from uuid import uuid4

from dotenv import load_dotenv
import httpx
import numpy as np
import psycopg
from qdrant_client import QdrantClient, models

from .benchmark import cloud_resources, spool_points
from .collection import COLLECTION, DENSE, REPLICAS, SHARDS, SPARSE, SPARSE_VECTOR, VECTOR
from .config import QdrantSettings
from .payload_indexes import ensure_payload_indexes
from .points import SparseBundle, batches, iter_points
from .sparse import candidate_plans, read_candidates, write_json
from .upsert import TEST_COLLECTION_PREFIX, upload_staged


SEED = 20261204
BUILDS = tuple(product((8, 16, 32), (100, 200)))
SEARCH_EF = (32, 64, 128, 256)
TOP_K = (10, 50)
SWEEP_THRESHOLD = 10
DEFAULT_THRESHOLD = 10000
GRAPH_PATHS = {"unfiltered_hnsw", "filtered_large_cardinality", "filtered_acorn"}
SCAN_PATHS = {"unfiltered_plain", "filtered_plain", "filtered_small_cardinality",
              "unfiltered_exact", "filtered_exact"}


def select_occurrences(root, candidates, size, queries_per_study):
    strata = defaultdict(list)
    for plan in candidate_plans(root, candidates):
        document = plan["document"]
        key = (document["study_id"], document["source"]["format"])
        strata[key].extend(chunk["occurrence_id"] for chunk in plan["chunks"])
    rng = Random(SEED)
    studies = sorted({study for study, _ in strata})
    held_out = set()
    for study in studies:
        pool = sorted(occurrence for (label, _), items in strata.items() if label == study for occurrence in items)
        held_out.update(rng.sample(pool, queries_per_study))
    remaining = {key: sorted(set(items) - held_out) for key, items in sorted(strata.items())}
    total = sum(map(len, remaining.values()))
    if total < size:
        raise ValueError("Requested sample exceeds current occurrences after reserving queries")
    quotas = {key: size * len(items) / total for key, items in remaining.items()}
    allocations = {key: int(quota) for key, quota in quotas.items()}
    remainder = size - sum(allocations.values())
    for key in sorted(quotas, key=lambda item: (allocations[item] - quotas[item], item))[:remainder]:
        allocations[key] += 1
    sample = {occ for key, items in remaining.items() for occ in rng.sample(items, allocations[key])}
    if len(sample) != size or sample & held_out:
        raise RuntimeError("Sample and held-out IDs are not disjoint")
    if any(sum(n for (label, _), n in allocations.items() if label == study) < max(TOP_K) for study in studies):
        raise ValueError("Every study needs at least 50 indexed points for filtered Recall@50")
    return sample, held_out, allocations


def prepare(root, bundle, spool, generation, size, queries_per_study):
    profile, = {item.profile_sha256 for item in bundle.candidates.values()}
    live = read_candidates(profile)
    if live != bundle.candidates:
        raise ValueError("The current registry candidates differ from the saved BM25 snapshot")
    sample, held_out, allocations = select_occurrences(root, live, size, queries_per_study)
    queries = []
    hashes = set()
    written = 0
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True, connect_timeout=10) as conn:
        points = iter_points(conn, root, bundle, live, generation=generation, selected=sample | held_out)
        with spool.open("w", encoding="utf-8", newline="\n") as output, closing(points):
            for point in points:
                payload = point.payload
                if payload["occurrence_id"] in held_out:
                    queries.append({"occurrence_id": payload["occurrence_id"], "study": payload["study_id"],
                                    "vector": point.vector[DENSE], "content_sha256": payload["content_sha256"]})
                else:
                    output.write(point.model_dump_json() + "\n")
                    hashes.add(payload["content_sha256"])
                    written += 1
    if written != size or len(queries) != len(held_out):
        raise RuntimeError("Prepared corpus and query counts differ from selection")
    Random(SEED).shuffle(queries)
    return queries, {"points": written, "queries": len(queries), "seed": SEED,
                     "strata": [{"study": study, "format": fmt, "points": n}
                                for (study, fmt), n in allocations.items()],
                     "content_hash_overlap": sum(item["content_sha256"] in hashes for item in queries),
                     "snapshot_sha256": bundle.snapshot_sha256, "sample_sha256": bundle.source_fingerprint(sample),
                     "input_bytes": spool.stat().st_size, "query_occurrences": sorted(held_out)}


def study_filter(query, mode):
    if mode == "study":
        return models.Filter(must=[models.FieldCondition(key="study_id",
                                                         match=models.MatchValue(value=query["study"]))])
    return None


def exact_reference(client, name, queries):
    reference = {}
    for mode in ("unfiltered", "study"):
        answers = []
        for group in batches(queries, 8):
            requests = [models.QueryRequest(query=q["vector"], using=DENSE, filter=study_filter(q, mode),
                                            params=models.SearchParams(exact=True), limit=max(TOP_K),
                                            with_payload=False, with_vector=False) for q in group]
            answers.extend(client.query_batch_points(name, requests=requests))
        if len(answers) != len(queries) or any(len(answer.points) != max(TOP_K) for answer in answers):
            raise ValueError("Exact search returned incomplete ground truth")
        reference[mode] = [[(str(p.id), p.score) for p in answer.points] for answer in answers]
    return reference


def telemetry(http, name):
    response = http.get("/telemetry", params={"details_level": 5})
    response.raise_for_status()
    collection, = [item for item in response.json()["result"]["collections"]["collections"] if item["id"] == name]
    counters = Counter()
    sizes = Counter()
    dense_indexed = 0
    for shard in collection["shards"]:
        for segment in shard.get("local", {}).get("segments", []):
            info = segment.get("info", {})
            for key in ("ram_usage_bytes", "disk_usage_bytes"):
                if key in info:
                    sizes[key] += info[key]
            dense_indexed += info.get("vector_data", {}).get(DENSE, {}).get("num_indexed_vectors", 0)
            for index in segment.get("vector_index_searches", []):
                if index.get("index_name") == DENSE:
                    for key in GRAPH_PATHS | SCAN_PATHS:
                        counters[key] += index.get(key, {}).get("count", 0)
    return dense_indexed, sizes, counters


def wait_for_graph(client, http, name, expected):
    started = perf_counter()
    while perf_counter() - started < 240:
        info = client.get_collection(name)
        resources = cloud_resources(http)
        dense, sizes, _ = telemetry(http, name)
        if info.status == models.CollectionStatus.GREEN and dense == expected:
            return {"build_seconds": perf_counter() - started, "dense_indexed": dense,
                    "all_indexed_vectors": info.indexed_vectors_count, "segment_bytes": dict(sizes),
                    "cloud": resources}
        sleep(1)
    raise RuntimeError(f"Only {dense}/{expected} dense vectors were confirmed indexed")


def score_row(client, http, name, mode, k, ef, queries, expected, repeats):
    params = models.SearchParams(exact=False, hnsw_ef=ef)

    def search(query):
        return client.query_points(name, query=query["vector"], using=DENSE, limit=k,
                                   query_filter=study_filter(query, mode), search_params=params,
                                   with_payload=False, with_vectors=False).points

    for query in queries[:5]:
        search(query)
    _, _, before = telemetry(http, name)
    latency_ms, recalls, tied_recalls, result_counts = [], [], [], []
    started = perf_counter()
    for repeat in range(repeats):
        for shift in range(len(queries)):
            i = (shift + repeat * 7) % len(queries)
            request_start = perf_counter()
            points = search(queries[i])
            latency_ms.append((perf_counter() - request_start) * 1000)
            truth = dict(expected[i][:k])
            recalls.append(sum(str(p.id) in truth for p in points) / k)
            cutoff = expected[i][k - 1][1]
            tied_recalls.append(sum(str(p.id) in truth or abs(p.score - cutoff) <= 1e-6 for p in points) / k)
            result_counts.append(len(points))
    elapsed = perf_counter() - started
    _, _, after = telemetry(http, name)
    paths = after - before
    graph = sum(paths[key] for key in GRAPH_PATHS)
    scan = sum(paths[key] for key in SCAN_PATHS)
    route = ("mixed" if scan else "hnsw") if graph else ("scan" if scan else "unverified")
    if route == "unverified":
        raise RuntimeError("No dense search path counters changed during the measurement")
    p50, p95, p99 = map(float, np.percentile(latency_ms, (50, 95, 99)))
    return {"mode": mode, "k": k, "ef_search": ef, "queries": len(latency_ms),
            "recall": float(np.mean(recalls)), "tie_aware_recall": float(np.mean(tied_recalls)),
            "p50_ms": p50, "p95_ms": p95, "p99_ms": p99, "qps": len(latency_ms) / elapsed,
            "min_hits": min(result_counts), "path": route, "path_counts": dict(paths)}


def build_collection(client, http, name, m, ef, threshold, spool, work, generation, sample, endpoint):
    client.create_collection(name, vectors_config={DENSE: VECTOR}, sparse_vectors_config={SPARSE: SPARSE_VECTOR},
                             shard_number=SHARDS, replication_factor=REPLICAS,
                             hnsw_config=models.HnswConfigDiff(m=m, ef_construct=ef, full_scan_threshold=threshold,
                                                              max_indexing_threads=1),
                             optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0, default_segment_number=1))
    ensure_payload_indexes(client, name)
    started = perf_counter()
    with closing(spool_points(spool)) as points:
        upload_staged(client, name, points, generation=generation, source_sha256=sample["sample_sha256"],
                      target_sha256=sha256(endpoint.encode()).hexdigest(), checkpoint=work / f"{name}.json",
                      expected_count=sample["points"], batch_size=256)
    upload_seconds = perf_counter() - started
    started = perf_counter()
    client.update_collection(name, optimizer_config=models.OptimizersConfigDiff(indexing_threshold=512))
    measured = wait_for_graph(client, http, name, sample["points"])
    measured["build_seconds"] = perf_counter() - started
    config = client.get_collection(name).config.hnsw_config
    if (config.m, config.ef_construct, config.full_scan_threshold) != (m, ef, threshold):
        raise RuntimeError("Cloud collection did not retain requested HNSW settings")
    return {"m": m, "ef_construction": ef, "full_scan_threshold": threshold, "upload_seconds": upload_seconds,
            **measured}


def benchmark(args, work):
    settings = QdrantSettings.from_dotenv()
    generation = uuid4().hex
    spool = work / "sample.jsonl"
    bundle = SparseBundle.open(args.bm25)
    queries, sample = prepare(args.chunks, bundle, spool, generation, args.size, args.queries_per_study)
    print(f"Prepared {sample['points']} points and {sample['queries']} held-out queries", file=sys.stderr, flush=True)
    report = {"sample": sample, "repeats": args.repeats, "builds": [], "results": [], "complete": False}
    report_path = args.output / "results.json"
    reference = None
    with (closing(QdrantClient(url=settings.url, api_key=settings.api_key, prefer_grpc=args.grpc, timeout=60)) as client,
          httpx.Client(base_url=settings.url, headers={"api-key": settings.api_key}, timeout=25) as http):
        report["server_version"] = client.info().version
        report["transport"] = "gRPC" if args.grpc else "REST"
        report["baseline_cloud"] = cloud_resources(http)
        if client.count(COLLECTION, exact=True).count:
            raise ValueError("clinical_chunks is expected to be empty before this experiment")
        configurations = [(m, ef, SWEEP_THRESHOLD) for m, ef in BUILDS] + [(16, 100, DEFAULT_THRESHOLD)]
        for m, ef, threshold in configurations:
            cloud_resources(http)
            name = TEST_COLLECTION_PREFIX + uuid4().hex
            try:
                build = build_collection(client, http, name, m, ef, threshold, spool, work, generation, sample, settings.url)
                report["builds"].append(build)
                print(f"Graph verified for M={m}, ef_construction={ef}, full_scan_threshold={threshold}",
                      file=sys.stderr, flush=True)
                if reference is None:
                    reference = exact_reference(client, name, queries)
                    write_json(args.output / "exact-reference.json", {mode: dict(zip(
                        [q["occurrence_id"] for q in queries], answers)) for mode, answers in reference.items()})
                search_values = SEARCH_EF if threshold == SWEEP_THRESHOLD else (64,)
                for mode, k, search_ef in product(("unfiltered", "study"), TOP_K, search_values):
                    row = score_row(client, http, name, mode, k, search_ef, queries, reference[mode], args.repeats)
                    report["results"].append({"m": m, "ef_construction": ef, "full_scan_threshold": threshold, **row})
                    write_json(report_path, report)
                build["final_cloud"] = cloud_resources(http)
            finally:
                if client.collection_exists(name):
                    client.delete_collection(name)
                if client.collection_exists(name):
                    raise RuntimeError(f"Could not remove disposable collection {name}")
            build["removed"] = True
            write_json(report_path, report)
            print(f"Completed and removed M={m}, ef_construction={ef}, threshold={threshold}",
                  file=sys.stderr, flush=True)
        report["production_points"] = client.count(COLLECTION, exact=True).count
        if report["production_points"]:
            raise RuntimeError("Production point count changed during benchmark")
    with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=10) as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        report["active_revisions"], = conn.execute("SELECT count(active_version_id) FROM ingestion.documents").fetchone()
        report["publication_pointers"], = conn.execute("SELECT count(*) FROM indexing.publications").fetchone()
    report["complete"] = True
    write_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunks", type=Path, default=Path("data/chunks"))
    parser.add_argument("--bm25", type=Path, default=Path("data/indexing/bm25"))
    parser.add_argument("--size", type=int, default=10000)
    parser.add_argument("--queries-per-study", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--grpc", action="store_true")
    args = parser.parse_args()
    if not 1000 <= args.size <= 10000 or not 1 <= args.queries_per_study <= 8 or not 1 <= args.repeats <= 5:
        parser.error("Invalid bounded benchmark size, query count or repeat count")
    load_dotenv(".env")
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.output) as work:
        benchmark(args, Path(work))


if __name__ == "__main__":
    main()
