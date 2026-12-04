"""Data exchanged at the future chunk indexing and publication boundary."""

from dataclasses import dataclass
from datetime import date, datetime
from typing import Protocol


@dataclass(frozen=True)
class ChunkOccurrence:
    # Derive occurrence_id from stable family + version fingerprint + source anchor + ordinal.
    occurrence_id: str
    content_sha256: str
    text: str
    provenance: dict  # Unified JSON source locations, sections and artifact types.


@dataclass(frozen=True)
class EmbeddingKey:
    content_sha256: str
    model: str
    model_version: str
    preprocessing_sha256: str


@dataclass(frozen=True)
class StagedIndex:
    version_id: int
    generation: str


class ChunkIndexer(Protocol):
    def stage(self, version_id: int, previous_version_id: int | None,
              chunks: list[ChunkOccurrence], *, model: str, model_version: str,
              preprocessing_sha256: str) -> StagedIndex:
        """Stage per-occurrence provenance and reuse vectors by EmbeddingKey across versions."""
        ...


class Publication(Protocol):
    def publish(self, staged: StagedIndex, *, expected_active: int | None) -> bool:
        """Commit a validated generation only while its version remains desired and active matches."""
        ...

    def rollback(self, study_id: str, family_id: str, *, to: StagedIndex, expected_active: int) -> bool:
        """Restore a validated historical generation with a compare-and-swap on the active pointer."""
        ...

    def resolve(self, study_id: str, family_id: str, *, revision: int | None = None,
                effective_on: date | None = None, published_as_of: datetime | None = None) -> StagedIndex | None:
        """Return the authoritative published version and generation for retrieval filtering."""
        ...
