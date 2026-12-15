"""Create and validate the Qdrant metadata indexes used by chunk filters."""

from qdrant_client import QdrantClient, models

from .collection import COLLECTION


INDEXES = dict.fromkeys(("study_id", "family_id", "access_scope", "document_id", "document_type", "chunk_type", "index_generation"),
                        models.PayloadSchemaType.KEYWORD)
INDEXES["revision_id"] = models.IntegerIndexParams(type=models.IntegerIndexType.INTEGER, lookup=True, range=False)
INDEXES["publication_eligible"] = models.PayloadSchemaType.BOOL


def _inspect(client: QdrantClient, name: str) -> tuple[dict[str, str], list[str]]:
    schema = client.get_collection(name).payload_schema or {}
    found, missing = {}, []
    for field, spec in INDEXES.items():
        if field not in schema:
            missing.append(field)
            continue
        actual = schema[field]
        expected = spec.type if isinstance(spec, models.IntegerIndexParams) else spec
        if actual.data_type.value != expected.value:
            raise ValueError(f"Incompatible payload index {field}: expected {expected.value}, got {actual.data_type.value}")
        if isinstance(spec, models.IntegerIndexParams) and (
            not isinstance(actual.params, models.IntegerIndexParams)
            or (actual.params.lookup, actual.params.range) != (spec.lookup, spec.range)
        ):
            raise ValueError(f"Incompatible payload index {field}: expected lookup=True, range=False")
        found[field] = actual.data_type.value
    return found, missing


def validate_payload_indexes(client: QdrantClient, name: str = COLLECTION) -> dict[str, str]:
    found, missing = _inspect(client, name)
    if missing:
        raise ValueError(f"Missing payload indexes: {', '.join(missing)}. Run python -B -m indexing init.")
    return found


def ensure_payload_indexes(client: QdrantClient, name: str = COLLECTION) -> dict:
    found, missing = _inspect(client, name)
    for field in missing:
        client.create_payload_index(name, field_name=field, field_schema=INDEXES[field], wait=True)
    return {"created": missing, "fields": validate_payload_indexes(client, name) if missing else found}
