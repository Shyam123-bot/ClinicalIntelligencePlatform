# Dense embeddings, Step 1

The worker runs BGE-M3 locally and returns one 1,024-dimensional dense vector per input. It checks the exact token IDs with the checkpoint's tokenizer, including special tokens, before calling FlagEmbedding. Inputs over the configured limit raise an error. The worker keeps the dtype returned by FlagEmbedding and reuses its loaded model for the same checkpoint, device and precision.

`auto` chooses CUDA first, then MPS, and logs a warning if neither accelerator is available. An unavailable explicit accelerator raises an error. CPU inference requires FP32. Use FP16 for the 4 GiB NVIDIA verification run. Disable PyTorch's MPS CPU fallback before starting an MPS worker.

The verification command reads five fixed chunk records from `data/chunks/` and checks that their source documents passed validation. It confirms that the actual forward passes receive the complete token sequences. It repeats the same inputs in reverse order and compares the vectors in original order. Only diagnostic measurements are printed. Model loading time includes cache lookup and transfer to the accelerator.

## NVIDIA on Windows

Run these commands from the repository root in a clean environment. Use the [official PyTorch wheel index](https://pytorch.org/get-started/previous-versions/#v291) that matches your driver. The local verification uses CUDA 12.8.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-embedding.txt
.\.venv\Scripts\python.exe -B -m embedding.verify --device cuda:0 --precision fp16
```

## NVIDIA on Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r requirements-embedding.txt
.venv/bin/python -B -m embedding.verify --device cuda:0 --precision fp16
```

## Apple Silicon on macOS

Use a native ARM64 Python and the macOS PyTorch wheel. The MPS path is implemented and has yet to be verified on a Mac. Start with FP32 and use the same local chunk files as the Windows run. [PyTorch MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.9.1
.venv/bin/python -m pip install -r requirements-embedding.txt
unset PYTORCH_ENABLE_MPS_FALLBACK
.venv/bin/python -B -m embedding.verify --device mps --precision fp32
```

The first run downloads the pinned public checkpoint, approximately 2.3 GB. Set `HF_HUB_OFFLINE=1` in the worker environment after it is cached to run offline. Dataset text stays local.

## Step 2 performance benchmark

Use the same environment and completed chunk corpus as Step 1. The benchmark reads the validation report, selects 128 reproducible chunks from each of four token-length buckets, and writes metrics and sample IDs without writing vectors.

```powershell
python -B -m embedding.benchmark --device cuda:0 --report .local/embedding/cuda-benchmark.json
```

On Apple Silicon, run `python -B -m embedding.benchmark --device mps --precision fp32` first. Use `--device cpu --precision fp32` for an intentional CPU baseline. Explicit accelerator selection fails when the requested accelerator is unavailable.

FlagEmbedding sorts inputs and pads to batch length inside each call. Mixed and bucketed measurements use the same selected inputs partitioned into separate calls so the sorter cannot erase the comparison. Each size measures one batch per bucket and four mixed batches. The bucketed total combines the four bucket results. With one batch in a bucket, its mean and P95 are the same observation.

Each precision has two untimed warm-up calls. The elapsed time includes token validation, FlagEmbedding’s batch probe and the returned array transfer. Padding fraction is padding tokens divided by all positions in the padded inputs. CUDA reports allocator peaks and stops increasing a layout or bucket after a failed batch while preserving at least 20% VRAM headroom at startup. The soft sweep deadline is checked between configurations, with model loading measured separately.

The corpus estimate weights the measured bucket throughput by the local chunk length distribution. It measures local inference and excludes indexing, storage, and cloud infrastructure.

## Step 3 streaming batches

Pass `iter_validated_chunks(root)` to `embed_chunks()` with one `DenseEmbedder` per worker. The reader checks the validation report and each document's stored integrity hash. It holds the validation index and decodes a single document at a time. The worker holds at most the sum of the four configured batch sizes in its queues. Consume each yielded vector before requesting more work to keep downstream memory bounded.

Pass `BatchSizes((16, 4, 8, 4))` to set the caps for token ranges 1–128, 129–256, 257–512 and 513–1,024. The default CUDA FP16 profile uses the measured RTX 3050 Ti sizes. Other configurations start at `(4, 2, 2, 1)` and accept explicit overrides. A recoverable OOM lowers that bucket's cap on the same device. A one-item failure reports its occurrence and stops. Each result carries its original occurrence ID, content hash, provenance, and native dtype. Results arrive in batch completion order.

Run the bounded CUDA check from the repository root.

```powershell
python -B -m embedding.verify_batch --device cuda:0 --precision fp16
```

Use `--batch-sizes` followed by four integers to override the primary profile. Use `--device mps --precision fp32` to verify the same sample on Apple Silicon. The verifier compares 256 occurrences across two batch configurations and prints metrics without saving vectors.

## Step 4 PostgreSQL cache

Set `DATABASE_URL` using the same environment or `.env` configuration as ingestion. Apply the idempotent migration to create `embedding.dense_embeddings`.

```powershell
python -B -m embedding.migrate
```

Pass one autocommit connection per embedding worker. The example processes 16 validated occurrences and can be run again to exercise warm-cache reads.

```python
from contextlib import closing
from itertools import islice
import os
from pathlib import Path

from dotenv import load_dotenv
import psycopg

from embedding.batch import BatchStats, embed_chunks, iter_validated_chunks
from embedding.cache import EmbeddingCache
from embedding.config import EmbeddingConfig
from embedding.model import DenseEmbedder

config = EmbeddingConfig(device="cuda:0", precision="fp16")
worker = DenseEmbedder(config)
stats = BatchStats()
load_dotenv()
with (psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection,
      closing(iter_validated_chunks(Path("data/chunks"))) as chunks):
    cache = EmbeddingCache(connection, config, backend=worker.device.type)
    for result in embed_chunks(islice(chunks, 16), worker, stats=stats, cache=cache):
        print(result.occurrence_id, result.vector.dtype)
print(stats)
```

The cache hashes the exact input text, model name, pinned revision, and a configuration fingerprint. That fingerprint covers the resolved backend family, precision, dimensions, token limit, and the versioned CLS/L2 inference policy. Batch caps, occurrence IDs, and GPU ordinals are outside the cache key. Update the policy version when preprocessing, pooling, normalization, or runtime changes alter the expected vectors.

Each PostgreSQL row stores a native-width little-endian `BYTEA` vector and its metadata. A 1,024-dimensional FP16 vector uses 2,048 bytes. At 62,249 unique inputs, the raw payload would be about 127.5 MB. At two to three million unique inputs, it would be about 4.1–6.1 GB. Budget separately for rows, indexes, and database storage overhead.

Workers share one key per content and configuration. Indexed reads use a single parameterized lookup per batch. Inserts commit together with `ON CONFLICT DO NOTHING`, and competing writers read back the canonical bytes. Invalid dimensions, dtype, nonfinite values, or norms outside 0.002 of unit length become misses. Repair locks the affected row and rechecks it before writing, so an already repaired vector stays in place. Concurrent workers may still infer the same cold input before either commits. Occurrence IDs, access scopes, and source locations remain on the chunk records. [PostgreSQL INSERT semantics](https://www.postgresql.org/docs/current/sql-insert.html)

The PostgreSQL table is shared by workers on Neon or Azure. It stores embeddings for reuse by the application. Run the focused integration tests by setting `EMBEDDING_TEST_DSN` to an authorized test database. The tests create and remove uniquely named schemas.

```powershell
python -B -m unittest discover -s tests -p 'test_embedding*.py' -v
```
