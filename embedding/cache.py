"""Content-addressed PostgreSQL storage for native dense embedding vectors."""

from collections.abc import Iterable, Mapping
from hashlib import sha256
import json
import logging
import re

import numpy as np
from psycopg import Connection, sql

from ingestion.contracts import EmbeddingKey

from .config import EmbeddingConfig


LOG = logging.getLogger(__name__)
NORM_TOLERANCE = 0.002


def configuration_fingerprint(config: EmbeddingConfig, backend: str) -> str:
    """Identify output semantics without including scheduling or GPU ordinal."""
    if backend not in {"cuda", "mps", "cpu"} or (backend == "cpu" and config.precision == "fp16"):
        raise ValueError("Unsupported embedding cache backend or precision")
    if config.device != "auto" and config.device.split(":")[0] != backend:
        raise ValueError("Resolved backend differs from the configured device")
    settings = ("bge-m3-dense-cls-l2-v1", backend, config.precision, config.dimensions, config.max_input_tokens)
    return sha256(json.dumps(settings, separators=(",", ":")).encode("utf-8")).hexdigest()


def profile_fingerprint(config: EmbeddingConfig, backend: str, chunking_fingerprint: str) -> str:
    fields = (config.model_name, config.model_revision, configuration_fingerprint(config, backend), chunking_fingerprint)
    return sha256(json.dumps(fields, separators=(",", ":")).encode()).hexdigest()


class EmbeddingCache:
    """Use one autocommit connection per worker and short explicit write transactions."""

    def __init__(self, connection: Connection, config: EmbeddingConfig, *, backend: str, schema: str = "embedding"):
        if not connection.autocommit:
            raise ValueError("The cache requires an autocommit connection")
        self._connection = connection
        self._table = sql.Identifier(schema, "dense_embeddings")
        self._model = config.model_name
        self._revision = config.model_revision
        self._fingerprint = configuration_fingerprint(config, backend)
        self._config_bytes = bytes.fromhex(self._fingerprint)
        self._dimensions = config.dimensions
        self._dtype = np.dtype("float16" if config.precision == "fp16" else "float32")
        self._wire_dtype = self._dtype.newbyteorder("<")

    def require_worker(self, config: EmbeddingConfig, backend: str) -> None:
        if (config.model_name, config.model_revision, configuration_fingerprint(config, backend)) != (
                self._model, self._revision, self._fingerprint):
            raise ValueError("Cache namespace does not match the embedding worker")

    def _key(self, content_sha256: str) -> bytes:
        if not isinstance(content_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", content_sha256):
            raise ValueError("Expected a lowercase content SHA-256 digest")
        key = EmbeddingKey(content_sha256, self._model, self._revision, self._fingerprint)
        fields = (key.content_sha256, key.model, key.model_version, key.preprocessing_sha256)
        return sha256(json.dumps(fields, separators=(",", ":")).encode("utf-8")).digest()

    def key_for_content(self, content_sha256: str) -> bytes:
        return self._key(content_sha256)

    def _rows(self, keys: Iterable[bytes], *, lock: bool = False):
        if keys := sorted(keys):
            query = sql.SQL("""
                SELECT cache_key, content_sha256, model_name, model_revision,
                       configuration_sha256, dimensions, dtype, vector
                FROM {} WHERE cache_key = ANY(%s::bytea[]) ORDER BY cache_key
                """).format(self._table)
            if lock:
                query += sql.SQL(" FOR UPDATE")
            yield from self._connection.execute(query, (keys,))

    @staticmethod
    def _normalized(vector: np.ndarray) -> bool:
        return bool(np.isfinite(vector).all() and
                    abs(np.linalg.norm(vector.astype(np.float64)) - 1) <= NORM_TOLERANCE)

    def _decode(self, content: str, row: tuple) -> np.ndarray | None:
        expected = (bytes.fromhex(content), self._model, self._revision,
                    self._config_bytes, self._dimensions, self._dtype.name)
        if row[1:-1] != expected or len(row[-1]) != self._dimensions * self._dtype.itemsize:
            return None
        vector = np.frombuffer(row[-1], dtype=self._wire_dtype).astype(self._dtype, copy=False)
        return vector if self._normalized(vector) else None

    def get_many(self, content_hashes: Iterable[str]) -> dict[str, np.ndarray]:
        requested = {self._key(content): content for content in dict.fromkeys(content_hashes)}
        found = {}
        for row in self._rows(requested):
            content = requested[row[0]]
            vector = self._decode(content, row)
            if vector is None:
                LOG.warning("Invalid cached vector for %s. Treating it as a cache miss", content)
            else:
                found[content] = vector
        return found

    def _values(self, content: str, vector: np.ndarray) -> tuple:
        if (not isinstance(vector, np.ndarray) or vector.dtype != self._dtype
                or vector.shape != (self._dimensions,) or not self._normalized(vector)):
            raise ValueError(f"Invalid vector shape, dtype, finite values or L2 norm for content {content}")
        return (bytes.fromhex(content), self._model, self._revision, self._config_bytes,
                self._dimensions, self._dtype.name, vector.astype(self._wire_dtype, copy=False).tobytes())

    def put_many(self, vectors: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Commit a batch and return canonical bytes, repairing only rows still invalid under lock."""
        if not vectors:
            return {}
        requested = {self._key(content): content for content in vectors}
        with self._connection.transaction(), self._connection.cursor() as cursor:
            cursor.executemany(sql.SQL("""
                INSERT INTO {}
                (cache_key, content_sha256, model_name, model_revision, configuration_sha256, dimensions, dtype, vector)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT(cache_key) DO NOTHING
                """).format(self._table),
                ((key, *self._values(requested[key], vectors[requested[key]])) for key in sorted(requested)))
            found, corrupt = {}, []
            for row in self._rows(requested):
                key = row[0]
                vector = self._decode(requested[key], row)
                if vector is None:
                    corrupt.append(key)
                else:
                    found[requested[key]] = vector
            for row in self._rows(corrupt, lock=True):
                key, content = row[0], requested[row[0]]
                vector = self._decode(content, row)
                if vector is None:
                    cursor.execute(sql.SQL("""
                        UPDATE {} SET (content_sha256, model_name, model_revision, configuration_sha256,
                                       dimensions, dtype, vector) = (%s, %s, %s, %s, %s, %s, %s)
                        WHERE cache_key = %s
                        """).format(self._table), (*self._values(content, vectors[content]), key))
                    vector = vectors[content]
                found[content] = vector
            if found.keys() != vectors.keys():
                raise RuntimeError("Some database cache entries vanished during the write")
            return found
