"""CPU-only lexical tokenization and BM25 vectors for Qdrant's IDF modifier."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from math import isfinite
import re
import unicodedata


DASHES = "‐‑‒–—−"
DASH_TRANSLATION = str.maketrans(dict.fromkeys(DASHES, "-"))
NUMBER = r"[+-]?(?:\d+(?:[.,]\d+)*|\.\d+)"
UNIT = r"°[cfk]|%|(?:mmhg|mmol|mol|[npμmk]?g|[npμmcd]?l|[cmμk]?m[23]?|iu|units?|bpm|kpa|ms|hrs?|h|min|s)(?:/[a-zμ]+\d*)?"
TERM_PATTERN = re.compile(
    rf"(?<![\w./-])(?P<value>{NUMBER})\s*(?P<unit>{UNIT})(?![\w/-])"
    rf"|(?<![\w./-]){NUMBER}(?!\w|[.,]\d|[-_/]\w)"
    r"|°[cfk]\b|%|[^\W_]+(?:(?:[-_/]|(?<=\d)\.(?=\d))[^\W_]+)*\+?"
)
TOKENIZER = {"version": 1, "normalization": "NFKC followed by casefold", "dash_variants": DASHES,
             "term_pattern": TERM_PATTERN.pattern, "unicode_version": unicodedata.unidata_version}


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold().translate(DASH_TRANSLATION)
    terms = []
    for match in TERM_PATTERN.finditer(normalized):
        if match["value"] is not None:
            terms.extend((match["value"], match["unit"]))
        else:
            terms.append(match[0])
    return terms


@dataclass(frozen=True)
class BM25:
    chunk_count: int
    total_tokens: int
    document_frequency: dict[str, int]
    k1: float = 1.2
    b: float = 0.75

    def __post_init__(self):
        if not isfinite(self.k1) or self.k1 <= 0 or not 0 <= self.b <= 1:
            raise ValueError("BM25 requires finite k1 > 0 and 0 <= b <= 1")

    @classmethod
    def fit(cls, texts: Iterable[str], *, k1: float = 1.2, b: float = 0.75) -> "BM25":
        chunks = tokens = 0
        df = Counter()
        for text in texts:
            terms = tokenize(text)
            chunks += 1
            tokens += len(terms)
            df.update(set(terms))
        return cls(chunks, tokens, dict(sorted(df.items())), k1, b)

    @cached_property
    def vocabulary(self) -> dict[str, int]:
        return {term: i for i, term in enumerate(self.document_frequency)}

    @property
    def average_length(self) -> float:
        return self.total_tokens / self.chunk_count if self.chunk_count else 0.0

    def document_vector(self, text: str) -> dict:
        counts = Counter(tokenize(text))
        if not counts:
            return {"indices": [], "values": []}
        if counts.keys() - self.vocabulary.keys():
            raise ValueError("Document contains terms outside this BM25 vocabulary")
        length_norm = self.k1 * (1 - self.b + self.b * sum(counts.values()) / self.average_length)
        ordered = sorted((self.vocabulary[term], tf) for term, tf in counts.items())
        return {"indices": [idx for idx, _ in ordered],
                "values": [tf * (self.k1 + 1) / (tf + length_norm) for _, tf in ordered]}

    def query_vector(self, text: str) -> dict:
        indices = sorted({self.vocabulary[term] for term in tokenize(text) if term in self.vocabulary})
        return {"indices": indices, "values": [1.0] * len(indices)}

    def metadata(self) -> dict:
        return {"tokenizer": TOKENIZER, "k1": self.k1, "b": self.b, "idf": "qdrant_query_modifier",
                "query_term_weight": "binary", "chunk_count": self.chunk_count, "total_tokens": self.total_tokens,
                "average_chunk_length": self.average_length, "terms_by_id": list(self.document_frequency),
                "document_frequency_by_id": list(self.document_frequency.values())}

    @classmethod
    def from_metadata(cls, data: dict) -> "BM25":
        if (data["tokenizer"] != TOKENIZER or data["idf"] != "qdrant_query_modifier"
                or data["query_term_weight"] != "binary"):
            raise ValueError("Saved lexical configuration differs from this implementation")
        terms = data["terms_by_id"]
        df = dict(zip(terms, data["document_frequency_by_id"], strict=True))
        if len(df) != len(terms) or any(not term or not 1 <= count <= data["chunk_count"] for term, count in df.items()):
            raise ValueError("Invalid saved vocabulary or document frequencies")
        model = cls(data["chunk_count"], data["total_tokens"], df, data["k1"], data["b"])
        if model.average_length != data["average_chunk_length"]:
            raise ValueError("Saved corpus lengths disagree")
        return model
