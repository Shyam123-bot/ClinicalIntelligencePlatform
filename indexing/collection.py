"""Create and inspect the named vectors required by the clinical index."""

from importlib.metadata import version

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

COLLECTION = "clinical_chunks"
DENSE = "dense"
SPARSE = "bm25"
VECTOR = models.VectorParams(size=1024, distance=models.Distance.COSINE, datatype=models.Datatype.FLOAT16)
SPARSE_VECTOR = models.SparseVectorParams(modifier=models.Modifier.IDF)
HNSW = models.HnswConfigDiff(m=16, ef_construct=100)
SHARDS = 1
REPLICAS = 1


def check_health(client: QdrantClient) -> dict:
    server = client.info()
    client.get_collections()
    return {"connection": "ok", "server_version": server.version, "client_version": version("qdrant-client")}


def validate_collection(client: QdrantClient, name: str = COLLECTION) -> dict:
    info = client.get_collection(name)
    config = info.config
    params = config.params
    dense = params.vectors if isinstance(params.vectors, dict) else {}
    sparse = params.sparse_vectors or {}
    actual = {"dense_names": sorted(dense), "sparse_names": sorted(sparse),
              "shard_number": params.shard_number, "replication_factor": params.replication_factor,
              "hnsw_m": config.hnsw_config.m, "ef_construct": config.hnsw_config.ef_construct}
    expected = {"dense_names": [DENSE], "sparse_names": [SPARSE], "shard_number": SHARDS,
                "replication_factor": REPLICAS, "hnsw_m": HNSW.m, "ef_construct": HNSW.ef_construct,
                "size": VECTOR.size, "distance": VECTOR.distance, "datatype": VECTOR.datatype,
                "sparse_modifier": SPARSE_VECTOR.modifier}
    if vector := dense.get(DENSE):
        actual.update(size=vector.size, distance=vector.distance, datatype=vector.datatype)
        if override := vector.hnsw_config:
            # Qdrant can override collection-wide HNSW settings for one named vector.
            actual["dense_hnsw_m"] = override.m if override.m is not None else actual["hnsw_m"]
            actual["dense_ef_construct"] = (override.ef_construct if override.ef_construct is not None
                                            else actual["ef_construct"])
            expected.update(dense_hnsw_m=HNSW.m, dense_ef_construct=HNSW.ef_construct)
    if vector := sparse.get(SPARSE):
        actual["sparse_modifier"] = vector.modifier
    mismatches = [f"{key}: expected {value}, got {actual.get(key)}" for key, value in expected.items()
                  if actual.get(key) != value]
    if mismatches:
        raise ValueError(f"Incompatible collection {name!r}: " + "; ".join(mismatches))
    return {"name": name, "status": info.status, "points_count": info.points_count, **actual}


def ensure_collection(client: QdrantClient, name: str = COLLECTION) -> dict:
    created = False
    if not client.collection_exists(name):
        try:
            created = client.create_collection(name, vectors_config={DENSE: VECTOR},
                                               sparse_vectors_config={SPARSE: SPARSE_VECTOR}, hnsw_config=HNSW,
                                               shard_number=SHARDS, replication_factor=REPLICAS)
        except UnexpectedResponse as error:
            # Another initializer may have created it while we waited for the response.
            if error.status_code not in (400, 409) or not client.collection_exists(name):
                raise
    return {"created": created, **validate_collection(client, name)}
