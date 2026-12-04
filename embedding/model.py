"""Load a pinned FlagEmbedding model per worker and encode dense passages."""

from collections.abc import Sequence
from functools import lru_cache
import logging
import os
from threading import Lock

from huggingface_hub import snapshot_download
import numpy as np
import torch

from .config import EmbeddingConfig


_LOG = logging.getLogger(__name__)
_LOAD_LOCK = Lock()
_FILES = (
    "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "sentencepiece.bpe.model", "pytorch_model.bin", "sparse_linear.pt", "colbert_linear.pt",
)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda:0"
        elif torch.backends.mps.is_available():
            requested = "mps"
        else:
            _LOG.warning("No CUDA or MPS device detected. Auto selected CPU")
            requested = "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        index = 0 if device.index is None else device.index
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise RuntimeError(f"Requested cuda:{index} is unavailable")
        return torch.device("cuda", index)
    if device.type == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Requested MPS is unavailable")
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise RuntimeError("Unset PYTORCH_ENABLE_MPS_FALLBACK before starting an MPS worker")
    return device


@lru_cache(maxsize=1)
def _load_model(name: str, revision: str, device: torch.device, precision: str):
    from FlagEmbedding import BGEM3FlagModel

    path = snapshot_download(repo_id=name, revision=revision, allow_patterns=_FILES, token=False)
    dtype = torch.float16 if precision == "fp16" else torch.float32
    model = BGEM3FlagModel(path, devices=str(device), use_fp16=precision == "fp16", pooling_method="cls",
                           normalize_embeddings=True, trust_remote_code=False,
                           return_dense=True, return_sparse=False, return_colbert_vecs=False)
    model.model.to(device=device, dtype=dtype).eval()
    return model


class DenseEmbedder:
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.device = resolve_device(config.device)
        if self.device.type == "cpu" and config.precision == "fp16":
            raise ValueError("CPU inference requires fp32. Select a GPU or explicitly use fp32")
        with _LOAD_LOCK:
            self._model = _load_model(config.model_name, config.model_revision, self.device, config.precision)
        if self._model.model.model.config.hidden_size != config.dimensions:
            raise ValueError("Checkpoint hidden size differs from required dense dimensions")

    def token_ids(self, texts: list[str]) -> list[list[int]]:
        return self._model.tokenizer(texts, add_special_tokens=True, truncation=False, padding=False,
                                     verbose=False)["input_ids"]

    def encode(self, texts: Sequence[str], *, batch_size: int = 4) -> np.ndarray:
        if isinstance(texts, str):
            raise TypeError("Pass a sequence of text strings")
        items = list(texts)
        if not items or any(not isinstance(text, str) or not text.strip() for text in items):
            raise ValueError("Provide at least one nonblank string")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        for index, ids in enumerate(self.token_ids(items)):
            if len(ids) > self.config.max_input_tokens:
                raise ValueError(f"Input {index} has {len(ids)} tokens, maximum is {self.config.max_input_tokens}")
        with torch.inference_mode():
            outputs = self._model.encode(items, max_length=self.config.max_input_tokens,
                                         batch_size=min(batch_size, len(items)), return_dense=True,
                                         return_sparse=False, return_colbert_vecs=False)
        dense = outputs["dense_vecs"]
        if not isinstance(dense, np.ndarray) or dense.shape != (len(items), self.config.dimensions):
            raise RuntimeError("FlagEmbedding returned an unexpected dense embedding shape")
        return dense
