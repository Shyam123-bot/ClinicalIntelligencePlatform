"""Verify the streaming worker on 256 actual validated chunks."""

import argparse
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .batch import BatchSizes, BatchStats, bucket_index, embed_chunks, iter_validated_chunks
from .config import EmbeddingConfig
from .model import DenseEmbedder
from .verify import _sync


QUOTAS = (63, 65, 67, 61)


def sample_chunks(root: Path) -> list[dict]:
    selected, remaining = [], list(QUOTAS)
    with closing(iter_validated_chunks(root)) as stream:
        for chunk in stream:
            index = bucket_index(chunk["provenance"]["token_count"])
            if remaining[index]:
                selected.append(chunk)
                remaining[index] -= 1
            if not any(remaining):
                return selected
    raise ValueError(f"Insufficient validated chunks: per-bucket deficits are {remaining}")


def _run(embedder, chunks, batch_sizes, expected_tokens):
    stats, results = BatchStats(), {}
    expected = {chunk["occurrence_id"]: chunk for chunk in chunks}
    observed_tokens, observed_sizes = set(), set()

    def inspect_inputs(_, args):
        source = args[0]
        ids, mask = source["input_ids"], source["attention_mask"]
        if ids.device.type != embedder.device.type or (embedder.device.type == "cuda" and ids.device != embedder.device):
            raise AssertionError(f"Model inputs were moved to {ids.device}")
        observed_sizes.add(len(ids))
        for row, valid in zip(ids.tolist(), mask.tolist()):
            observed_tokens.add(tuple(token for token, keep in zip(row, valid) if keep))

    hook = embedder._model.model.register_forward_pre_hook(inspect_inputs)
    try:
        for item in embed_chunks(iter(chunks), embedder, stats=stats, batch_sizes=batch_sizes):
            source = expected[item.occurrence_id]
            if (item.occurrence_id in results or item.content_sha256 != source["content_sha256"]
                    or item.provenance != source["provenance"]):
                raise AssertionError("Duplicate or mismatched embedding association")
            results[item.occurrence_id] = item.vector
    finally:
        hook.remove()
    if set(results) != expected.keys() or stats.completed != len(chunks):
        raise AssertionError("An input occurrence has no embedding")
    if observed_tokens != expected_tokens or not np.isfinite(list(results.values())).all():
        raise AssertionError("Forward passes changed the source tokens or returned nonfinite vectors")
    if stats.max_buffered_chunks > sum(batch_sizes.sizes) or stats.drain_batches == 0:
        raise AssertionError("The queue bound or incomplete-batch drain was not verified")
    return results, {**asdict(stats), "chunks_per_second": stats.chunks_per_second,
                     "tokens_per_second": stats.tokens_per_second, "physical_batch_sizes": sorted(observed_sizes)}


def verify(root: Path, config: EmbeddingConfig, batch_sizes: BatchSizes | None) -> dict:
    chunks = sample_chunks(root)
    started = perf_counter()
    embedder = DenseEmbedder(config)
    _sync(embedder.device)
    load_seconds = perf_counter() - started
    batches = batch_sizes or BatchSizes.for_worker(embedder)
    alternate = BatchSizes((7, 3, 5, 2) if batches.sizes != (7, 3, 5, 2) else (5, 2, 3, 1))
    texts = [chunk["text"] for chunk in chunks]
    tokens = embedder.token_ids(texts)
    if len({chunk["occurrence_id"] for chunk in chunks}) != len(chunks):
        raise AssertionError("Sample contains duplicate IDs")
    for chunk, ids in zip(chunks, tokens):
        if (len(ids) != chunk["provenance"]["token_count"]
                or sha256(chunk["text"].encode()).hexdigest() != chunk["content_sha256"]):
            raise AssertionError("Input hash or token count differs from the validated chunk")
    expected = set(map(tuple, tokens))
    embedder.encode([texts[0]])
    primary, stats = _run(embedder, chunks, batches, expected)
    if embedder.device.type == "cuda":
        torch.cuda.empty_cache()
    secondary, alternative_stats = _run(embedder, chunks, alternate, expected)

    a = np.asarray([primary[chunk["occurrence_id"]] for chunk in chunks], dtype=np.float64)
    b = np.asarray([secondary[chunk["occurrence_id"]] for chunk in chunks], dtype=np.float64)
    cosines = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    if not np.all(cosines >= 0.999):
        raise AssertionError("Embeddings disagree between batch configurations")
    return {"device": str(embedder.device), "model_load_seconds": load_seconds, "model_loads_requested": 1,
            "precision": config.precision, "dtype": str(next(iter(primary.values())).dtype), "shape": list(a.shape),
            "examples_per_bucket": QUOTAS, "unique_occurrences_verified": len(primary),
            "source_documents_in_sample": len({chunk["provenance"]["document_id"] for chunk in chunks}),
            "complete_forward_tokens_verified": True,
            "min_cosine": float(cosines.min()), "mean_cosine": float(cosines.mean()),
            "primary_batch_sizes": batches.sizes, "primary": stats,
            "alternate_batch_sizes": alternate.sizes, "alternate": alternative_stats}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=Path("data/chunks"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp32")
    parser.add_argument("--batch-sizes", nargs=4, type=int)
    args = parser.parse_args()
    sizes = BatchSizes(tuple(args.batch_sizes)) if args.batch_sizes else None
    result = verify(args.chunks, EmbeddingConfig(device=args.device, precision=args.precision), sizes)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
