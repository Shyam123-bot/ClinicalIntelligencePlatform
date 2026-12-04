"""Construct the ingestion chunk contract from extraction and source metadata."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import PurePosixPath
import re
from uuid import NAMESPACE_URL, uuid5

from ingestion.contracts import ChunkOccurrence

from .tokenizer import ChunkTokenizer


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class DocumentMetadata:
    document_id: str
    family_id: str
    study_id: str
    version: int
    revision_fingerprint: str
    effective_date: str
    access_scope: str | None
    source: dict
    document_type: str | None = None
    title: str | None = None
    effective_until: str | None = None

    @classmethod
    def from_extraction(cls, document: dict, record: dict, *,
                        revision_fingerprint: str | None = None) -> "DocumentMetadata":
        """Use the registry fingerprint when supplied, or derive it from a matching manifest record."""
        family = record.get("family_id")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("Document metadata must provide a stable family_id")
        fields = ("document_id", "study_id", "version", "effective_date", "access_scope")
        identity = {field: document.get(field) for field in fields}
        if identity != {field: record.get(field) for field in fields} or any(
            identity[field] is None for field in fields[:-1]
        ):
            raise ValueError("Extraction metadata does not match the source record")
        source = {"path": PurePosixPath(record["path"]).as_posix(), "format": record["format"],
                  "sha256": record["sha256"]}
        if (document.get("source") != source or document.get("document_type") != record["kind"]
                or document.get("title") != record.get("title")):
            raise ValueError("Extraction provenance does not match the source record")
        if not re.fullmatch(r"[0-9a-f]{64}", source["sha256"]):
            raise ValueError("Source record must provide a SHA-256 checksum")
        if revision_fingerprint is None:
            # Match ingestion.registry.SOURCE_FIELDS without importing the database layer.
            revision_fields = (*fields, "family_id", "path", "kind", "format", "effective_until",
                               "title", "scan", "visual_exhibit")
            revision = {field: record[field] for field in revision_fields if field in record}
            revision.update(source)
            revision_fingerprint = sha256(_canonical(revision).encode("utf-8")).hexdigest()
        if not re.fullmatch(r"[0-9a-f]{64}", revision_fingerprint):
            raise ValueError("Revision fingerprint must be a SHA-256 hex digest")
        return cls(**identity, family_id=family, revision_fingerprint=revision_fingerprint, source=source,
                   document_type=record["kind"], title=record.get("title"),
                   effective_until=record.get("effective_until"))


def occurrence_id(document: DocumentMetadata, config_fingerprint: str, locations: list[dict],
                  table_rows: tuple[int, int] | list[int] | None, ordinal: int) -> str:
    anchor = (document.study_id, document.family_id, document.revision_fingerprint,
              config_fingerprint, locations, table_rows, ordinal)
    return str(uuid5(NAMESPACE_URL, "clinical-intelligence/chunk/" + _canonical(anchor)))


def build_occurrence(document: DocumentMetadata, tokenizer: ChunkTokenizer, text: str, *,
                     elements: list[dict], ordinal: int, content_type: str, section: str | None,
                     prefix: str = "", table_rows: tuple[int, int] | None = None,
                     visual_verification: dict | None = None) -> ChunkOccurrence:
    """Package an already chosen chunk with its exact embedding input and source provenance."""
    if not text.strip() or type(ordinal) is not int or ordinal < 0 or not elements or not content_type:
        raise ValueError("A chunk needs source text, elements, a content type and a nonnegative ordinal")
    if table_rows is not None:
        first, last = table_rows
        if type(first) is not int or type(last) is not int or not 0 < first <= last:
            raise ValueError("Table row bounds must be positive and in source order")
    orders, locations = [], []
    for element in elements:
        order, primary = element["order"], element["source_location"]
        if type(order) is not int or order <= 0 or order in orders or not primary:
            raise ValueError("Source elements must have distinct positive orders and locations")
        orders.append(order)
        extra = element.get("source_locations", [])
        locations.extend({"element_order": order, **deepcopy(location)}
                         for location in [primary, *(loc for loc in extra if loc != primary)])
    # The UUID describes the occurrence. The content digest describes only what the embedder sees.
    config_fingerprint = tokenizer.config.fingerprint
    identifier = occurrence_id(document, config_fingerprint, locations, table_rows, ordinal)
    embedding_input = prefix + text
    count = tokenizer.validate_input(embedding_input)
    provenance = {**asdict(document), "content_type": content_type, "section": section, "ordinal": ordinal,
                  "source_element_orders": orders, "source_locations": locations, "token_count": count,
                  "chunking_config_fingerprint": config_fingerprint, "embedding_prefix": prefix}
    if table_rows is not None:
        provenance["table_rows"] = list(table_rows)
    if visual_verification is not None:
        provenance["visual_verification"] = deepcopy(visual_verification)
    return ChunkOccurrence(identifier, sha256(embedding_input.encode("utf-8")).hexdigest(),
                           embedding_input, provenance)
