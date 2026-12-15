"""Preserve sparse term IDs and length normalization across incremental revisions."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from .bm25 import BM25, TOKENIZER, tokenize


@dataclass(frozen=True)
class FrozenVocabulary:
    terms: tuple[str, ...]
    average_length: float
    k1: float
    b: float

    def __post_init__(self):
        if (len(set(self.terms)) != len(self.terms) or any(not term for term in self.terms)
                or not isfinite(self.average_length) or self.average_length <= 0
                or not isfinite(self.k1) or self.k1 <= 0 or not isfinite(self.b) or not 0 <= self.b <= 1):
            raise ValueError("Invalid frozen BM25 vocabulary or parameters")

    @classmethod
    def from_snapshot(cls, model: BM25) -> "FrozenVocabulary":
        return cls(tuple(model.vocabulary), model.average_length, model.k1, model.b)

    def extend(self, texts: Iterable[str]) -> "FrozenVocabulary":
        observed = set()
        for text in texts:
            observed.update(tokenize(text))
        return FrozenVocabulary(self.terms + tuple(sorted(observed - set(self.terms))),
                                self.average_length, self.k1, self.b)

    def document_vector(self, text: str) -> dict:
        counts = Counter(tokenize(text))
        ids = {term: index for index, term in enumerate(self.terms)}
        if unknown := counts.keys() - ids.keys():
            raise ValueError(f"Vocabulary does not contain {len(unknown)} terms")
        norm = self.k1 * (1 - self.b + self.b * sum(counts.values()) / self.average_length)
        ordered = sorted((ids[term], frequency) for term, frequency in counts.items())
        return {"indices": [index for index, _ in ordered],
                "values": [frequency * (self.k1 + 1) / (frequency + norm) for _, frequency in ordered]}

    def metadata(self) -> dict:
        return {"schema_version": 1, "tokenizer": TOKENIZER, "terms_by_id": list(self.terms),
                "frozen_average_length": self.average_length, "k1": self.k1, "b": self.b}

    @classmethod
    def from_metadata(cls, value: dict) -> "FrozenVocabulary":
        if value["schema_version"] != 1 or value["tokenizer"] != TOKENIZER:
            raise ValueError("Incompatible incremental BM25 configuration")
        return cls(tuple(value["terms_by_id"]), value["frozen_average_length"], value["k1"], value["b"])
