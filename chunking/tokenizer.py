"""Tokenize embedding inputs and split oversized text without loading a model."""

from functools import cache
from threading import Lock

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from .config import ChunkingConfig


_load_lock = Lock()


@cache
def _load_tokenizer(model: str, revision: str) -> Tokenizer:
    path = hf_hub_download(model, "tokenizer.json", revision=revision, token=False)
    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


class ChunkTokenizer:
    def __init__(self, config: ChunkingConfig):
        self.config = config
        # The cache alone could run two concurrent misses for the same checkpoint.
        with _load_lock:
            self._tokenizer = _load_tokenizer(config.embedding_model, config.tokenizer_revision)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def count(self, text: str, *, add_special_tokens: bool = False) -> int:
        return len(self.encode(text, add_special_tokens=add_special_tokens))

    def decode(self, tokens: list[int], *, skip_special_tokens: bool = True) -> str:
        return self._tokenizer.decode(tokens, skip_special_tokens=skip_special_tokens)

    def overlap_tokens(self, text: str) -> list[int]:
        size = self.config.overlap_tokens
        return self.encode(text)[-size:] if size else []

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        """Return character spans in the original text, without special tokens."""
        return self._tokenizer.encode(text, add_special_tokens=False).offsets

    def validate_input(self, text: str, *, prefix: str = "") -> int:
        count = self.count(prefix + text, add_special_tokens=True)
        if count > self.config.max_tokens:
            raise ValueError(f"Embedding input has {count} tokens, maximum is {self.config.max_tokens}")
        return count

    def split(self, text: str, *, prefix: str = "", budget: int | None = None) -> list[str]:
        """Return contiguous source slices, each fitting the budget with prefix and specials."""
        limit = self.config.target_tokens if budget is None else budget
        if type(limit) is not int or not 0 < limit <= self.config.max_tokens:
            raise ValueError("Split budget must be positive and at most max_tokens")
        if not text:
            return []
        if self.count(prefix + text, add_special_tokens=True) <= limit:
            return [text]
        available = limit - self.count(prefix, add_special_tokens=True)
        if available <= 0:
            raise ValueError("Prefix and special tokens leave no room for source text")

        offsets = self.token_offsets(text)
        # Slicing the source preserves whitespace and Unicode that decoding can normalize.
        boundaries = sorted({0, len(text), *(left for left, right in offsets if left < right)})
        slices = []
        start = 0
        while start < len(boundaries) - 1:
            end = min(start + available, len(boundaries) - 1)
            # Prefix concatenation and new boundaries can change how the fragment tokenizes.
            while end > start:
                part = text[boundaries[start]:boundaries[end]]
                if self.count(prefix + part, add_special_tokens=True) <= limit:
                    break
                end -= 1
            if end == start:
                raise ValueError("A source token span cannot fit within the remaining budget")
            slices.append(part)
            start = end
        return slices
