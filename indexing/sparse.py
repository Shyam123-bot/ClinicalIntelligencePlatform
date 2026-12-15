"""Build a local BM25 bundle for the current PostgreSQL indexing candidates."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from dotenv import load_dotenv
import psycopg
from psycopg.rows import dict_row

from chunking.pipeline import input_fingerprint
from chunking.saved import iter_validated_plans

from .bm25 import BM25


@dataclass(frozen=True)
class Candidate:
    document_id: str
    study_id: str
    family_id: str
    version_id: int
    job_id: int
    revision_fingerprint: str
    profile_sha256: str
    saved_plan_sha256: str | None
    occurrence_count: int
    occurrence_digest: str


def read_candidates(profile: str | None = None) -> dict[str, Candidate]:
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        raise ValueError("Set DATABASE_URL in the environment or .env")
    with psycopg.connect(dsn, connect_timeout=10, row_factory=dict_row) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        rows = conn.execute("""
            SELECT v.document_id, c.study_id, c.family_id, c.version_id, c.job_id, v.fingerprint AS revision_fingerprint,
                   c.profile_sha256, j.saved_plan_sha256, c.occurrence_count, o.stored_count, o.occurrence_digest
            FROM embedding.indexing_candidates c
            JOIN embedding.revision_jobs j ON j.id = c.job_id
            JOIN ingestion.versions v ON v.id = c.version_id
            CROSS JOIN LATERAL (
                SELECT count(*) AS stored_count, encode(sha256(convert_to(
                    string_agg(ordinal::text || ':' || occurrence_id::text || ':' || content_sha256, ',' ORDER BY ordinal),
                    'UTF8')), 'hex') AS occurrence_digest
                FROM embedding.revision_occurrences WHERE job_id = c.job_id
            ) o
            WHERE %s::text IS NULL OR c.profile_sha256 = %s
            ORDER BY c.study_id, v.document_id
            """, (profile, profile)).fetchall()
    if not rows:
        raise ValueError("No indexing candidates for the selected profile")
    if len({row["profile_sha256"] for row in rows}) != 1:
        raise ValueError("Multiple embedding profiles are ready. Select one with --profile.")
    selected = {}
    for row in rows:
        if row.pop("stored_count") != row["occurrence_count"] or not row["occurrence_digest"]:
            raise ValueError(f"Incomplete registered occurrences for {row['document_id']}")
        if row["document_id"] in selected:
            raise ValueError(f"Duplicate candidate document {row['document_id']}")
        selected[row["document_id"]] = Candidate(**row)
    return selected


def candidate_plans(root: Path, candidates: dict[str, Candidate]):
    for plan in iter_validated_plans(root, set(candidates)):
        document = plan["document"]
        candidate = candidates[document["document_id"]]
        chunks = plan["chunks"]
        anchors = ",".join(f"{i}:{c['occurrence_id']}:{c['content_sha256']}" for i, c in enumerate(chunks))
        if (document["study_id"] != candidate.study_id or document["family_id"] != candidate.family_id
                or document["revision_fingerprint"] != candidate.revision_fingerprint
                or (candidate.saved_plan_sha256 and plan["output_sha256"] != candidate.saved_plan_sha256)
                or len(chunks) != candidate.occurrence_count
                or sha256(anchors.encode()).hexdigest() != candidate.occurrence_digest):
            raise ValueError(f"Saved chunks differ from registry candidate {candidate.document_id}")
        if any(sha256(chunk["text"].encode()).hexdigest() != chunk["content_sha256"] for chunk in chunks):
            raise ValueError(f"A chunk text hash differs in {candidate.document_id}")
        yield plan


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def build_snapshot(root: Path, output: Path, candidates: dict[str, Candidate], *, registry_seconds: float = 0) -> dict:
    if not candidates:
        raise ValueError("No indexing candidates")
    if output.resolve().is_relative_to(root.resolve()) or output.exists():
        raise ValueError("Choose a new output directory outside the saved chunks")

    started = perf_counter()
    model = BM25.fit(chunk["text"] for plan in candidate_plans(root, candidates) for chunk in plan["chunks"])
    fitted_at = perf_counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        bundle = Path(staging) / "snapshot"
        bundle.mkdir()
        manifest = [asdict(candidates[key]) for key in sorted(candidates)]
        snapshot = input_fingerprint({"candidates": manifest, "model": model.metadata()})
        corpus = bundle / "corpus.json"
        write_json(corpus, {"schema_version": 1, "snapshot_sha256": snapshot, "candidates": manifest, "model": model.metadata()})
        formats = Counter()
        nonzeros = []
        vectors = bundle / "vectors.jsonl"
        with vectors.open("w", encoding="utf-8", newline="\n") as file:
            for plan in candidate_plans(root, candidates):
                formats[plan["document"]["source"]["format"]] += len(plan["chunks"])
                for chunk in plan["chunks"]:
                    vector = model.document_vector(chunk["text"])
                    nonzeros.append(len(vector["indices"]))
                    row = {"occurrence_id": chunk["occurrence_id"], "content_sha256": chunk["content_sha256"], **vector}
                    file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        encoded_at = perf_counter()

        if not nonzeros or len(nonzeros) != model.chunk_count:
            raise RuntimeError("BM25 output does not cover the selected chunks")
        nonzeros.sort()
        total_nnz = sum(nonzeros)
        total_seconds = encoded_at - started + registry_seconds
        report = {"snapshot_sha256": snapshot, "profile_sha256": manifest[0]["profile_sha256"],
                  "documents": len(candidates), "occurrences": model.chunk_count, "occurrences_by_format": dict(formats),
                  "vocabulary_size": len(model.vocabulary), "total_tokens": model.total_tokens,
                  "average_chunk_length": model.average_length, "k1": model.k1, "b": model.b,
                  "empty_vectors": nonzeros.count(0),
                  "nonzero_dimensions": {"total": total_nnz, "min": nonzeros[0], "mean": total_nnz / model.chunk_count,
                                         "median": median(nonzeros), "p95": nonzeros[math.ceil(0.95 * model.chunk_count) - 1],
                                         "max": nonzeros[-1]},
                  "raw_uint32_float32_bytes": total_nnz * 8, "vectors_jsonl_bytes": vectors.stat().st_size,
                  "corpus_json_bytes": corpus.stat().st_size, "registry_seconds": registry_seconds,
                  "fit_seconds": fitted_at - started, "generation_seconds": encoded_at - fitted_at,
                  "total_seconds": total_seconds, "occurrences_per_second": model.chunk_count / total_seconds}
        write_json(bundle / "report.json", report)
        bundle.rename(output)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=Path("data/chunks"))
    parser.add_argument("--output", type=Path, default=Path("data/indexing/bm25"))
    parser.add_argument("--profile", help="Select a ready embedding profile when multiple are present")
    parser.add_argument("--expect-documents", type=int)
    parser.add_argument("--expect-occurrences", type=int)
    args = parser.parse_args()
    load_dotenv()
    try:
        started = perf_counter()
        candidates = read_candidates(args.profile)
        observed = len(candidates), sum(candidate.occurrence_count for candidate in candidates.values())
        expected = args.expect_documents, args.expect_occurrences
        if any(want is not None and actual != want for actual, want in zip(observed, expected)):
            raise ValueError(f"Candidate snapshot has {observed} documents/occurrences; expected {expected}")
        report = build_snapshot(args.chunks, args.output, candidates, registry_seconds=perf_counter() - started)
    except psycopg.Error as error:
        parser.exit(1, f"BM25 registry audit failed: {type(error).__name__} ({error.sqlstate or 'connection error'})\n")
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"BM25 generation failed: {error}\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
