"""Versioned settings shared by token budgeting and chunk metadata."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json


@dataclass(frozen=True)
class ChunkingConfig:
    embedding_model: str = "BAAI/bge-m3"
    tokenizer_revision: str = "5617a9f61b028005a4858fdac845db406aefb181"
    target_tokens: int = 768
    max_tokens: int = 1024
    overlap_tokens: int = 100
    version: str = "2"

    def __post_init__(self):
        for name in ("embedding_model", "tokenizer_revision", "version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        sizes = (self.target_tokens, self.max_tokens, self.overlap_tokens)
        if any(type(size) is not int for size in sizes):
            raise ValueError("Token sizes must be integers")
        if not 0 < self.target_tokens <= self.max_tokens:
            raise ValueError("Token sizes must satisfy 0 < target_tokens <= max_tokens")
        if not 0 <= self.overlap_tokens < self.target_tokens:
            raise ValueError("Overlap must satisfy 0 <= overlap_tokens < target_tokens")

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return sha256(encoded).hexdigest()
