"""Join staged point inputs from the saved corpus, BM25 bundle and Neon."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
import json
from math import isfinite
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from psycopg import Connection
from qdrant_client import models

from chunking.pipeline import input_fingerprint
from embedding.cache import EmbeddingCache, profile_fingerprint
from embedding.config import EmbeddingConfig
from ingestion.contracts import ChunkOccurrence

from .bm25 import BM25
from .collection import DENSE, SPARSE
from .payload import PAYLOAD_VERSION, build_payload, read_registry_revisions
from .sparse import Candidate, candidate_plans


DENSE_CONFIG = EmbeddingConfig(device="cuda", precision="fp16")  # Identity of the stored vectors.
DENSE_BACKEND = "cuda"


def batches(items, size: int):
    if type(size) is not int or not 1 <= size <= 512:
        raise ValueError("Batch size must be an integer from 1 to 512")
    items = iter(items)
    while batch := list(islice(items, size)):
        yield batch


@dataclass(frozen=True)
class SparseBundle:
    vectors: Path
    snapshot_sha256: str
    vectors_sha256: str
    candidates: dict[str, Candidate]
    model: BM25

    @classmethod
    def open(cls, root: Path) -> "SparseBundle":
        catalog = json.loads((root / "corpus.json").read_bytes())
        snapshot = input_fingerprint({"candidates": catalog["candidates"], "model": catalog["model"]})
        if catalog["schema_version"] != 1 or catalog["snapshot_sha256"] != snapshot:
            raise ValueError("Invalid saved BM25 snapshot metadata")
        candidates = {row["document_id"]: Candidate(**row) for row in catalog["candidates"]}
        model = BM25.from_metadata(catalog["model"])
        if (not candidates or len(candidates) != len(catalog["candidates"])
                or sum(row.occurrence_count for row in candidates.values()) != model.chunk_count):
            raise ValueError("BM25 candidate inventory does not match the corpus counts")
        path = root / "vectors.jsonl"
        digest = sha256()
        with path.open("rb") as file:
            while block := file.read(1024 * 1024):
                digest.update(block)
        return cls(path, snapshot, digest.hexdigest(), candidates, model)

    def source_fingerprint(self, selected: set[str] | None = None) -> str:
        return input_fingerprint({"snapshot": self.snapshot_sha256, "sparse_vectors": self.vectors_sha256,
                                  "payload_version": PAYLOAD_VERSION, "occurrences": sorted(selected) if selected else None})

    def rows(self, selected: set[str] | None):
        digest = sha256()
        with self.vectors.open("rb") as file:
            for line in file:
                digest.update(line)
                row = json.loads(line)
                if selected is None or row["occurrence_id"] in selected:
                    yield row
        if digest.hexdigest() != self.vectors_sha256:
            raise ValueError("BM25 vector file changed while assembling points")

    def vector(self, row: dict, chunk: ChunkOccurrence) -> models.SparseVector:
        if (row["occurrence_id"], row["content_sha256"]) != (chunk.occurrence_id, chunk.content_sha256):
            raise ValueError(f"BM25 row differs from saved occurrence {chunk.occurrence_id}")
        indices, values = row["indices"], row["values"]
        if (not isinstance(indices, list) or not isinstance(values, list) or len(indices) != len(values)
                or any(type(idx) is not int or not 0 <= idx < len(self.model.vocabulary) for idx in indices)
                or indices != sorted(set(indices)) or any(type(weight) not in (int, float) or not isfinite(weight)
                   or not 0 < weight < self.model.k1 + 1 for weight in values)):
            raise ValueError(f"Invalid BM25 sparse vector for {chunk.occurrence_id}")
        return models.SparseVector(indices=indices, values=values)


def _saved_chunks(root: Path, candidates: dict[str, Candidate], selected: set[str] | None):
    seen = 0
    for plan in candidate_plans(root, candidates):
        candidate = candidates[plan["document"]["document_id"]]
        config = plan["chunking_config_fingerprint"]
        if candidate.profile_sha256 != profile_fingerprint(DENSE_CONFIG, DENSE_BACKEND, config):
            raise ValueError(f"Dense and chunking profile mismatch for {candidate.document_id}")
        for ordinal, item in enumerate(plan["chunks"]):
            if selected is not None and item["occurrence_id"] not in selected:
                continue
            if item["provenance"]["ordinal"] != ordinal or item["provenance"]["chunking_config_fingerprint"] != config:
                raise ValueError(f"Saved occurrence provenance mismatch for {item['occurrence_id']}")
            seen += 1
            yield candidate, ordinal, ChunkOccurrence(**item)
    if selected is not None and seen != len(selected):
        raise ValueError("Selected occurrences do not match the validated plans")


def dense_batch(conn: Connection, cache: EmbeddingCache, items: list):
    """Validate the occurrence-to-cache link and load one bounded set of native vectors."""
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        rows = conn.execute("""
            SELECT o.job_id, o.occurrence_id::text, o.ordinal, o.content_sha256, o.cache_key, o.provenance
            FROM embedding.revision_occurrences o
            JOIN embedding.indexing_candidates c ON c.job_id = o.job_id
            JOIN unnest(%s::bigint[], %s::uuid[]) AS wanted(job_id, occurrence_id)
              ON wanted.job_id = o.job_id AND wanted.occurrence_id = o.occurrence_id
            """, ([candidate.job_id for candidate, _, _ in items],
                  [chunk.occurrence_id for _, _, chunk in items])).fetchall()
        links = {(job_id, occurrence_id): tuple(values) for job_id, occurrence_id, *values in rows}
        if len(links) != len(items) or len(rows) != len(items):
            raise ValueError("Missing, stale or duplicate PostgreSQL occurrence links")
        for candidate, ordinal, chunk in items:
            expected = (ordinal, chunk.content_sha256, cache.key_for_content(chunk.content_sha256), chunk.provenance)
            if links.get((candidate.job_id, chunk.occurrence_id)) != expected:
                raise ValueError(f"Dense cache binding differs for {chunk.occurrence_id}")
        dense = cache.get_many(chunk.content_sha256 for _, _, chunk in items)
        if dense.keys() != {chunk.content_sha256 for _, _, chunk in items}:
            raise ValueError("Required FP16 vectors are missing or failed cache validation")
        return dense


def point_id(generation: str, occurrence_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, "clinical-intelligence/index/" + json.dumps([generation, occurrence_id])))


def iter_points(conn: Connection, root: Path, bundle: SparseBundle, candidates: dict[str, Candidate], *,
                generation: str, selected: set[str] | None = None, read_batch_size: int = 128):
    if not candidates or any(bundle.candidates.get(key) != candidate for key, candidate in candidates.items()):
        raise ValueError("Live Neon candidates differ from the saved BM25 snapshot")
    if selected == set() or (selected is None and candidates != bundle.candidates):
        raise ValueError("Supply occurrence IDs for a partial BM25 snapshot")
    with conn.transaction():
        conn.execute("SET TRANSACTION READ ONLY")
        revisions = read_registry_revisions(conn, [c.version_id for c in candidates.values()])
    cache = EmbeddingCache(conn, DENSE_CONFIG, backend=DENSE_BACKEND)
    joined = zip(_saved_chunks(root, candidates, selected), bundle.rows(selected), strict=True)
    for group in batches(joined, read_batch_size):
        dense = dense_batch(conn, cache, [item for item, _ in group])
        for (candidate, _, chunk), row in group:
            payload = build_payload(chunk, revisions[candidate.version_id], generation=generation)
            sparse = bundle.vector(row, chunk)
            yield models.PointStruct(id=point_id(generation, chunk.occurrence_id), payload=payload,
                                     vector={DENSE: dense[chunk.content_sha256].tolist(), SPARSE: sparse})
