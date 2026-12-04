"""Verify dense inference on five fixed chunks from the validated local corpus."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .config import EmbeddingConfig
from .model import DenseEmbedder, resolve_device


_SAMPLES = (
    ("short_narrative", "OPS-A-PRO-v03", 204),
    ("long_narrative", "OPS-C-PRO-v01", 132),
    ("table", "OPS-A-BUD-v01", 3),
    ("visual", "OPS-A-CUR-20251231-v01", 19),
    ("near_limit", "OPS-M-SPR-20260331-v01", 2),
)


def _select(root: Path) -> list[dict]:
    validation = json.loads((root / "final-validation-report.json").read_bytes())
    rows = []
    for category, doc_id, ordinal in _SAMPLES:
        if validation["documents"][doc_id]["status"] != "validated":
            raise ValueError(f"{doc_id} is missing successful validation")
        bundle = json.loads((root / doc_id[:5] / f"{doc_id}.json").read_bytes())
        chunk = bundle["chunks"][ordinal]
        provenance = chunk["provenance"]
        if bundle["status"] != "complete" or provenance["document_id"] != doc_id or provenance["ordinal"] != ordinal:
            raise ValueError(f"Unexpected sample at {doc_id} ordinal {ordinal}")
        rows.append({"category": category, "document_id": doc_id, "ordinal": ordinal,
                     "content_type": provenance["content_type"], "tokens": provenance["token_count"],
                     "occurrence_id": chunk["occurrence_id"], "text": chunk["text"]})
    return rows


def _sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def verify(root: Path, config: EmbeddingConfig) -> dict:
    samples = _select(root)
    texts = [sample.pop("text") for sample in samples]
    device = resolve_device(config.device)
    memory = {}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        memory.update(total_bytes=total, available_before_load_bytes=free)
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "mps":
        memory.update(recommended_working_set_bytes=torch.mps.recommended_max_memory(),
                      driver_allocated_before_load_bytes=torch.mps.driver_allocated_memory())

    started = perf_counter()
    embedder = DenseEmbedder(config)
    _sync(device)
    load_seconds = perf_counter() - started
    wrapper = embedder._model.model
    backbone = wrapper.model
    expected = [tuple(ids) for ids in embedder.token_ids(texts)]
    if [len(ids) for ids in expected] != [sample["tokens"] for sample in samples]:
        raise RuntimeError("Model tokenizer disagrees with validated chunk token counts")

    observed = Counter()

    def check_forward(_, args, kwargs):
        inputs = args[0]
        if inputs["input_ids"].device.type != device.type or (device.type == "cuda" and inputs["input_ids"].device != device):
            raise RuntimeError("Forward inputs moved to an unexpected device")
        if not torch.is_inference_mode_enabled() or wrapper.training or backbone.training:
            raise RuntimeError("Expected evaluation and inference mode")
        if not kwargs["return_dense"] or kwargs["return_sparse"] or kwargs["return_colbert_vecs"]:
            raise RuntimeError("Expected a dense-only forward pass")
        for ids, mask in zip(inputs["input_ids"].tolist(), inputs["attention_mask"].tolist()):
            observed[tuple(token for token, keep in zip(ids, mask) if keep)] += 1

    hook = wrapper.register_forward_pre_hook(check_forward, with_kwargs=True)
    try:
        started = perf_counter()
        vectors = embedder.encode(texts, batch_size=len(texts))
        _sync(device)
        first_seconds = perf_counter() - started
        if set(observed) != set(expected):
            raise RuntimeError("Actual forward passes did not use the exact complete source token sequences")
        before = observed.copy()
        try:
            embedder.encode(["specimen " * (config.max_input_tokens + 1)])
        except ValueError as error:
            if "maximum is" not in str(error) or observed != before:
                raise
        else:
            raise RuntimeError("Oversized input should be rejected before inference")
    finally:
        hook.remove()

    started = perf_counter()
    repeated = embedder.encode(texts[::-1], batch_size=len(texts))[::-1]
    _sync(device)
    repeat_seconds = perf_counter() - started

    # Use diagnostic copies for stable arithmetic. The returned embeddings retain their original dtype.
    a, b = vectors.astype(np.float64), repeated.astype(np.float64)
    norms = np.linalg.norm(a, axis=1)
    similarities = (a * b).sum(axis=1) / (norms * np.linalg.norm(b, axis=1))
    if not np.allclose(norms, 1, atol=0.002) or not np.all(similarities >= 0.999):
        raise RuntimeError("Unexpected vector norms or inconsistent results across reordered inputs")
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        memory.update(available_after_test_bytes=free, peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    elif device.type == "mps":
        memory.update(driver_allocated_after_test_bytes=torch.mps.driver_allocated_memory())
    return {
        "model": config.model_name, "revision": config.model_revision, "configuration_sha256": config.fingerprint,
        "device": str(device), "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
        "architecture": type(backbone).__name__, "layers": backbone.config.num_hidden_layers,
        "backbone_parameters": sum(p.numel() for p in backbone.parameters()),
        "loaded_parameters": sum(p.numel() for p in wrapper.parameters()),
        "weight_dtypes": sorted({str(p.dtype) for p in wrapper.parameters()}),
        "weight_devices": sorted({str(p.device) for p in wrapper.parameters()}),
        "embedding_dtype": str(vectors.dtype), "embedding_shape": list(vectors.shape),
        "memory": memory, "load_seconds": round(load_seconds, 3), "first_inference_seconds": round(first_seconds, 3),
        "reordered_repeat_seconds": round(repeat_seconds, 3), "vector_norms": norms.tolist(),
        "same_input_cosine": similarities.tolist(), "exact_forward_token_sequences": True,
        "oversized_input_rejected_before_forward": True, "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=Path("data/chunks"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="fp32", choices=("fp16", "fp32"))
    args = parser.parse_args()
    config = EmbeddingConfig(device=args.device, precision=args.precision)
    print(json.dumps(verify(args.chunks, config), indent=2))


if __name__ == "__main__":
    main()
