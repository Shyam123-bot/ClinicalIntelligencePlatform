"""Write bounded batches of unpublished points with replay-safe checkpoints."""

from dataclasses import dataclass
from itertools import islice
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import perf_counter, sleep

import httpx
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from .collection import DENSE, SPARSE
from .points import batches, point_id


TEST_COLLECTION_PREFIX = "clinical_index_test_"
TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}


@dataclass
class UploadStats:
    resumed: int = 0
    written: int = 0
    retries: int = 0
    requests: int = 0
    request_seconds: float = 0.0


def _write_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(state, file, sort_keys=True)
            file.flush()
            os.fsync(file.fileno())
            file.close()
            temporary.replace(path)
        finally:
            file.close()
            temporary.unlink(missing_ok=True)


def _write_batch(client: QdrantClient, name: str, points: list[models.PointStruct],
                 max_attempts: int, stats: UploadStats) -> None:
    for attempt in range(max_attempts):
        delay = min(8, 0.5 * 2**attempt)
        started = perf_counter()
        try:
            result = client.upsert(name, points, wait=True)
        except UnexpectedResponse as error:
            if error.status_code not in TRANSIENT_STATUS or attempt + 1 == max_attempts:
                raise
            retry_after = error.headers.get("Retry-After", "")
            if retry_after.isdecimal():
                delay = max(delay, min(30, int(retry_after)))
        except ResponseHandlingException as error:
            if not isinstance(error.source, httpx.TransportError) or attempt + 1 == max_attempts:
                raise
        except httpx.TransportError:
            if attempt + 1 == max_attempts:
                raise
        else:
            if result.status == models.UpdateStatus.COMPLETED:
                return
            if result.status != models.UpdateStatus.WAIT_TIMEOUT or attempt + 1 == max_attempts:
                raise RuntimeError(f"Qdrant write did not complete: {result.status}")
        finally:
            stats.requests += 1
            stats.request_seconds += perf_counter() - started
        stats.retries += 1
        sleep(delay)


def upload_staged(client: QdrantClient, name: str, points, *, generation: str, source_sha256: str,
                  target_sha256: str, checkpoint: Path, expected_count: int, batch_size: int = 128,
                  max_attempts: int = 4) -> UploadStats:
    if not re.fullmatch(TEST_COLLECTION_PREFIX + r"[a-f0-9]{32}", name):
        raise ValueError("Step 4 uploads require a randomly named disposable indexing collection")
    if not generation.strip() or type(expected_count) is not int or expected_count <= 0 or not 1 <= max_attempts <= 8:
        raise ValueError("Invalid upload generation, expected count or retry limit")
    binding = {"collection": name, "generation": generation, "source_sha256": source_sha256,
               "target_sha256": target_sha256, "expected_count": expected_count}
    state = json.loads(checkpoint.read_bytes()) if checkpoint.exists() else {"binding": binding, "confirmed": 0, "last_id": None}
    confirmed = state["confirmed"]
    if (state["binding"] != binding or type(confirmed) is not int or not 0 <= confirmed <= expected_count
            or bool(state["last_id"]) != bool(confirmed)):
        raise ValueError("Checkpoint does not match this target, input or progress")

    generation_filter = models.Filter(must=[
        models.FieldCondition(key="index_generation", match=models.MatchValue(value=generation)),
        models.FieldCondition(key="publication_eligible", match=models.MatchValue(value=False)),
    ])
    stats = UploadStats(resumed=confirmed)
    points = iter(points)
    if confirmed:
        last = None
        for last in islice(points, confirmed):
            pass
        stored = client.retrieve(name, [state["last_id"]], with_payload=True, with_vectors=False)
        if (last is None or str(last.id) != state["last_id"] or len(stored) != 1 or stored[0].payload != last.payload
                or client.count(name, count_filter=generation_filter, exact=True).count < confirmed):
            raise ValueError("Checkpoint prefix differs from its source or Qdrant; replay with a fresh checkpoint")

    for group in batches(points, batch_size):
        if confirmed + len(group) > expected_count or len({str(point.id) for point in group}) != len(group):
            raise ValueError("Upload contains extra or duplicate point IDs")
        for point in group:
            payload = point.payload or {}
            if (payload.get("index_generation") != generation or payload.get("publication_eligible") is not False
                    or str(point.id) != point_id(generation, payload["occurrence_id"])
                    or not isinstance(point.vector, dict) or point.vector.keys() != {DENSE, SPARSE}):
                raise ValueError("Point identity, named vectors or staged publication status is invalid")
        _write_batch(client, name, group, max_attempts, stats)
        confirmed += len(group)
        state.update(confirmed=confirmed, last_id=str(group[-1].id))
        _write_checkpoint(checkpoint, state)
        stats.written += len(group)
    if confirmed != expected_count or client.count(name, count_filter=generation_filter, exact=True).count != expected_count:
        raise ValueError("Exact staged Qdrant point count differs from expected coverage")
    return stats
