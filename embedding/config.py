"""Settings for a single BGE-M3 inference worker."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re


TOKEN_BUCKETS = ((1, 128), (129, 256), (257, 512), (513, 1024))


@dataclass(frozen=True)
class EmbeddingConfig:
    model_name: str = "BAAI/bge-m3"
    model_revision: str = "5617a9f61b028005a4858fdac845db406aefb181"
    device: str = "auto"
    precision: str = "fp32"
    max_input_tokens: int = 1024
    dimensions: int = 1024

    def __post_init__(self):
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a nonempty Hugging Face repository name")
        if not isinstance(self.model_revision, str) or not re.fullmatch(r"[0-9a-f]{40}", self.model_revision):
            raise ValueError("model_revision must be a full lowercase Git commit SHA")
        if not isinstance(self.device, str) or not re.fullmatch(r"auto|cpu|mps|cuda(?::[0-9]+)?", self.device):
            raise ValueError("device must be auto, cpu, mps, cuda or cuda:<index>")
        if self.precision not in ("fp16", "fp32"):
            raise ValueError("precision must be fp16 or fp32")
        if self.device == "cpu" and self.precision == "fp16":
            raise ValueError("CPU inference requires fp32")
        if type(self.max_input_tokens) is not int or not 1 <= self.max_input_tokens <= 1024:
            raise ValueError("max_input_tokens must be an integer from 1 to 1024")
        if type(self.dimensions) is not int or self.dimensions != 1024:
            raise ValueError("BGE-M3 dense embeddings require 1024 dimensions")

    @property
    def fingerprint(self) -> str:
        settings = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return sha256(settings.encode("utf-8")).hexdigest()
