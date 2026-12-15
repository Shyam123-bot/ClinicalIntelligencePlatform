"""Bind a Qdrant payload to a saved chunk and its authoritative registry revision."""

from dataclasses import dataclass
from hashlib import sha256
from typing import Annotated, Literal

from psycopg import Connection
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from chunking.schema import DocumentMetadata, occurrence_id
from chunking.validate import valid_source_location
from ingestion.contracts import ChunkOccurrence


PAYLOAD_VERSION = 1
NonBlank = Annotated[str, Field(pattern=r"\S")]
SHA256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
PositiveInt = Annotated[int, Field(gt=0, le=2**63 - 1)]
IDENTITY_FIELDS = ("study_id", "document_id", "family_id", "revision_fingerprint", "document_type",
                   "access_scope", "effective_date", "effective_until")


@dataclass(frozen=True)
class RegistryRevision:
    id: int
    document: DocumentMetadata


def read_registry_revisions(conn: Connection, revision_ids: list[int]) -> dict[int, RegistryRevision]:
    """Read exact version rows. The caller chooses candidates and owns the transaction."""
    with conn.cursor(row_factory=dict_row) as cursor:
        rows = cursor.execute("""
            SELECT id, study_id, document_id, family_id, revision AS version, fingerprint AS revision_fingerprint,
                   effective_date::text, source_record->>'effective_until' AS effective_until,
                   source_record->'access_scope' AS access_scope, source_record->'kind' AS document_type,
                   source_record->>'title' AS title,
                   jsonb_build_object('path', source_path, 'format', source_record->'format', 'sha256', sha256) AS source
            FROM ingestion.versions WHERE id = ANY(%s)
            """, (revision_ids,)).fetchall()
    revisions = {}
    for row in rows:
        revision_id = row.pop("id")
        revisions[revision_id] = RegistryRevision(revision_id, DocumentMetadata(**row))
    if missing := set(revision_ids) - revisions.keys():
        raise ValueError(f"Registry revision {min(missing)} does not exist")
    return revisions


class Citation(BaseModel):
    model_config = ConfigDict(strict=True, extra="allow", allow_inf_nan=False)
    __pydantic_extra__: dict[str, JsonValue] = Field(init=False)

    source: dict[str, str]
    title: str | None
    section: str | None
    ordinal: Annotated[int, Field(ge=0)]
    chunking_config_fingerprint: SHA256
    source_element_orders: Annotated[list[PositiveInt], Field(min_length=1)]
    source_locations: Annotated[list[dict[str, JsonValue]], Field(min_length=1)]
    table_rows: Annotated[list[PositiveInt], Field(min_length=2, max_length=2)] | None = None


class ChunkPayload(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    schema_version: PositiveInt
    occurrence_id: NonBlank
    content_sha256: SHA256
    study_id: NonBlank
    document_id: NonBlank
    family_id: NonBlank
    revision_id: PositiveInt
    document_version: PositiveInt
    revision_fingerprint: SHA256
    document_type: NonBlank
    chunk_type: NonBlank
    access_scope: NonBlank
    effective_date: NonBlank
    effective_until: NonBlank | None
    text: NonBlank
    citation: Citation
    index_generation: NonBlank
    publication_eligible: bool


def validate_payload(value: dict, revision: RegistryRevision) -> ChunkPayload:
    payload = ChunkPayload.model_validate(value)
    citation, document = payload.citation, revision.document
    if payload.schema_version != PAYLOAD_VERSION:
        raise ValueError(f"Unsupported payload schema version {payload.schema_version}")
    if (payload.revision_id != revision.id or payload.document_version != document.version
            or any(getattr(payload, key) != getattr(document, key) for key in IDENTITY_FIELDS)
            or citation.source != document.source or citation.title != document.title):
        raise ValueError("Payload document metadata differs from the registry revision")

    orders = citation.source_element_orders
    locations = citation.source_locations
    if (len(set(orders)) != len(orders)
            or any(type(loc.get("element_order")) is not int or not valid_source_location(loc, document.source["format"])
                   for loc in locations)
            or {loc["element_order"] for loc in locations} != set(orders)):
        raise ValueError("Payload has invalid citation locations or element orders")
    rows = citation.table_rows
    if (payload.chunk_type == "table") != (rows is not None) or (rows and rows[0] > rows[1]):
        raise ValueError("Payload has invalid table row bounds")
    expected = occurrence_id(document, citation.chunking_config_fingerprint, locations, rows, citation.ordinal)
    if payload.occurrence_id != expected or sha256(payload.text.encode("utf-8")).hexdigest() != payload.content_sha256:
        raise ValueError("Payload occurrence ID or text SHA-256 does not match")
    return payload


def build_payload(chunk: ChunkOccurrence, revision: RegistryRevision, *, generation: str) -> dict:
    citation = chunk.provenance.copy()
    identity = {key: citation.pop(key) for key in IDENTITY_FIELDS}
    payload = {**identity, "schema_version": PAYLOAD_VERSION, "occurrence_id": chunk.occurrence_id,
               "content_sha256": chunk.content_sha256, "revision_id": revision.id,
               "document_version": citation.pop("version"), "chunk_type": citation.pop("content_type"),
               "text": chunk.text, "citation": citation, "index_generation": generation, "publication_eligible": False}
    return validate_payload(payload, revision).model_dump(mode="json", exclude_unset=True)
