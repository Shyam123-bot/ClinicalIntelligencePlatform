# Dense embedding pipeline

This module turns validated [chunk occurrences](../chunking/README.md) into reusable dense vectors and stores them in PostgreSQL. Step 7 validated **all 62,249 occurrences across 1,075 document revisions**. Exact-content reuse reduced the work to **26,539 unique vectors**, avoiding **57.37% of GPU computations**. The database contains ready embedding jobs and indexing candidates; all active revision pointers remained unset. [Execution report](../data/embedding/step7/execution-report.json) · [Read-only validation report](../data/embedding/step7/validation-report.json)

## Architecture and model choice

```mermaid
flowchart LR
    C[Validated chunk plans] --> W[Worker with one model and four length queues]
    R[(Document registry)] --> W
    W --> K{Content cache hit?}
    K -->|Hit| P[Reuse stored vector]
    K -->|Miss| M[BGE-M3 on CUDA]
    M --> D[(PostgreSQL dense vector cache)]
    D --> P
    P --> J[Commit ordered occurrences and mark revision ready]
    J --> V[Read-only validator]
    J --> I[Desired revision indexing candidates]
    I -. Future indexing and publication .-> A[Authorized published version]
```

| Configuration | Current behavior |
|---|---|
| Checkpoint | `BAAI/bge-m3@5617a9f61b028005a4858fdac845db406aefb181` |
| Encoder | XLM-RoBERTa-large backbone, 24 layers and 1,024 hidden channels; verification counted 567,754,752 backbone parameters and 568,805,377 loaded parameters |
| Runtime | Torch `2.9.1`, FlagEmbedding `1.3.5`, Transformers `4.55.4` |
| Embedding | CLS pooling, L2-normalized dense output, 1,024 values; sparse and ColBERT outputs disabled |
| Input length | 1–1,024 tokens including special tokens; the BGE-M3 checkpoint supports a broader context than this project's cap |
| Device and precision | Step 7 used explicit `cuda:0` with FP16. `auto` prefers CUDA, then MPS, then CPU with a warning. Explicit unavailable devices fail. CPU requires FP32; the MPS route is implemented and has no saved Mac benchmark in this repository. |
| Batch caps | `(16, 4, 8, 4)` for CUDA FP16 in buckets 1–128, 129–256, 257–512 and 513–1,024; other profiles start at `(4, 2, 2, 1)` |
| PostgreSQL representation | `BYTEA` in little-endian FP16 or FP32; measured run used 2,048 bytes per FP16 vector |
| Cache/validator tolerance | Finite values and absolute L2 norm deviation at most `0.002` |

[Configuration](config.py) · [Encoder](model.py) · [Requirements](../requirements.txt) · [Five-input CUDA verification](../.local/embedding/cuda-verification.json) · [Model paper](https://arxiv.org/abs/2402.03216) · [Model card](https://huggingface.co/BAAI/bge-m3)

The project selected a pinned open checkpoint for local inference, a shared model-aligned tokenizer, multilingual text support, and reproducible cache identity. The BGE-M3 paper describes distillation across dense, sparse, and multi-vector retrieval modes. Only the dense output is part of this implementation. Candidates for future comparison include the English `BAAI/bge-small-en-v1.5` and `intfloat/multilingual-e5-base`, which has a different prefix convention and a 512-token limit. Hosted embedding services remove local GPU management and add an external service and data boundary. Generic pooling with Transformers gives direct control over the forward pass but would require matching FlagEmbedding's pooling, normalization, batching and ordering conventions. There is no saved head-to-head checkpoint benchmark or retrieval-quality evaluation for these alternatives. [Model paper](https://arxiv.org/abs/2402.03216) · [BGE Small model card](https://huggingface.co/BAAI/bge-small-en-v1.5) · [Multilingual E5 model card](https://huggingface.co/intfloat/multilingual-e5-base) · [Actual dense-only configuration](model.py)

### Encoder math and numerical choices

Given token input $x$ and an attention mask, the encoder's final state at the classification-token position is $h_{\mathrm{CLS}}(x)\in\mathbb{R}^{1024}$. The dense output is $z=h_{\mathrm{CLS}}/\lVert h_{\mathrm{CLS}}\rVert_2$ where $\lVert v\rVert_2=\sqrt{\sum_i v_i^2}$. Similarity can use $\cos(a,b)=a^\top b/(\lVert a\rVert_2\lVert b\rVert_2)$ or, for unit-normalized vectors, the dot product. FP16 reduces stored bytes per vector and weight memory compared with FP32. The normalization audit decodes the native dtype and computes the norm in Float64 to measure quantization error without changing the stored vector. [Dense encoder](model.py) · [Vector validation](validate.py)

`DenseEmbedder` loads the checkpoint once per worker profile, uses evaluation and inference modes, validates the exact tokenizer IDs including special tokens before inference, and checks output shape. The underlying library sorts by length and restores order within its call. It pads each mini-batch to its longest sequence, so an approximate padding fraction is $(B L_{\max}-\sum_i L_i)/(B L_{\max})$ for $B$ inputs. Attention work in a conventional dense implementation has a quadratic length component, so mixing a few long sequences with many short ones can be expensive. Outer length buckets prevent that mix across calls. They keep occurrence IDs attached because the worker emits by bucket completion order. [Model wrapper](model.py) · [Bucket worker](batch.py) · [FlagEmbedding source](https://github.com/FlagOpen/FlagEmbedding/tree/master/FlagEmbedding/inference/embedder/encoder_only)

## Measured CUDA experiments

All saved GPU measurements below are from the RTX 3050 Ti Laptop GPU (about 4 GiB) and Torch `2.9.1+cu128`. Timings across experiments include different samples, warmups, and environment conditions. Retrieval relevance requires a separate measurement. Reports under `data/` and `.local/` are local artifacts and may be absent on a fresh checkout. [Benchmarks](../.local/embedding/cuda-benchmark.json) · [GPU verification](../.local/embedding/cuda-verification.json)

| Experiment | Actual result |
|---|---|
| Five-input verification | Native FP16 shape `(5, 1024)`, exact forward sequences including a 985-token input; repeat cosine approximately 1; rejected oversized input before forward |
| Verification timings | 123.788 s model load, 9.809 s first inference, 4.056 s reordered repeat |
| Numerical comparison | Actual FP16 and FP32 output dtypes; 60 paired occurrences, mean cosine 0.99999840, minimum 0.99998867 |
| Streaming batch verification | 256 occurrences across 48 documents; all exact input token sequences verified; minimum cosine 0.99999202 between batch profiles |
| Streaming profile comparison | `(16, 4, 8, 4)` took 75.817 s and buffered up to 27 items; `(7, 3, 5, 2)` took 170.128 s and buffered up to 12 items; zero OOM or retry on both |

[Verification code](verify.py) · [Batch verification code](verify_batch.py) · [Saved batch verification](../.local/embedding/cuda-batch-verification.json)

### Batch sweep and profile selection

[`benchmark()`](benchmark.py) chose 128 reproducible samples from each length bucket, with seed `20261203`, using the saved validation inventory. Each precision ran two warm-up calls, synchronized device timing, and enforced a memory headroom guard of at least 20% of total CUDA memory. The sweep tested batch sizes `1, 4, 8, 16, 32, 64` where safe in each arm. Each size used one timed batch per bucket and four mixed batches. Timed unique counts were 436 FP16 and 60 FP32. Per-bucket P95 for a single observation does not estimate a stable tail distribution. The aggregate values below describe the recorded sample, and allocated/reserved memory are PyTorch allocator metrics. [Benchmark implementation](benchmark.py) · [Saved sweep](../.local/embedding/cuda-benchmark.json)

| Bucket | Corpus occurrences | Selected FP16 batch | FP16 chunks/s | FP16 peak reserved (MiB) | Best observed safe FP32 batch and chunks/s |
|---|---:|---:|---:|---:|---:|
| 1–128 | 40,163 | 16 | 54.33 | 1,164 | 1 / 5.00 |
| 129–256 | 6,875 | 4 | 33.52 | 1,132 | 4 / 2.08 |
| 257–512 | 1,406 | 8 | 23.14 | 1,192 | 4 / 1.50 |
| 513–1,024 | 13,805 | 4 | 8.78 | 1,204 | 4 / 0.50 |

| Precision and layout | Batch | Chunks/s | Input tokens/s | Padding | P95 batch (s) | Peak reserved (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| FP16 mixed | 4 | 9.01 | 2,896 | 58.3% | 0.451 | 1,252 |
| FP16 bucketed | 4 | 13.27 | 4,265 | 8.8% | 0.456 | 1,204 |
| FP16 mixed | 8 | 8.25 | 2,659 | 58.5% | 1.076 | 1,540 |
| FP16 bucketed | 8 | 18.08 | 5,828 | 12.3% | 1.002 | 1,352 |
| FP16 mixed | 32 | 2.10 | 675 | 58.8% | 19.704 | 2,394 |
| FP16 bucketed | 32 | 8.95 | 2,881 | 19.0% | 8.882 | 2,078 |
| FP32 bucketed | 4 | 1.16 | 372 | 8.8% | 7.949 | 2,392 |

FP16 OOMs occurred at batch 64 for the longest bucket and for mixed lengths. FP32 OOMs occurred at 8 on the longest bucket and at 16 on the 257–512 bucket; FP32 mixed batch 4 crossed the headroom threshold. Larger configurations in those arms were skipped. High cosine agreement measures vector consistency over the shared sample. It does not establish equal ranking accuracy. The inference-only estimate $\sum_b N_b/r_b$ was 2,577.6 s (about 43 min) for FP16 and 39,710.4 s (about 11 h) for FP32, using each bucket's observed rate $r_b$ and corpus count $N_b$. Step 7 below is the measured end-to-end CUDA/PostgreSQL run. [Sweep output and failure statuses](../.local/embedding/cuda-benchmark.json)

### Adaptive batching

`iter_validated_chunks()` keeps the validation index in memory and decodes one document at a time. `embed_chunks()` keeps one queue per bucket and drains partial batches at the end. The sum of the four batch caps bounds the queued occurrences. Consume results as they arrive to keep downstream memory bounded. On recoverable OOM, `_encode_batch()` shrinks the affected bucket's cap and retries the same uncommitted slice on the same device. If FlagEmbedding recovers internally, the worker keeps its successful vectors and lowers the following request size. A one-input failure surfaces with the occurrence ID. Output remains native precision. The CLI uses per-document embedding streams, so a fresh revision starts with the configured caps. Retries and memory statistics are observable. [Batch loop](batch.py) · [OOM, recovery and provenance tests](../tests/test_embedding_batch.py)

## PostgreSQL cache, revisions, and distributed coordination

```mermaid
flowchart TD
    A[Read validated plan and resolve registered revision] --> B[Claim revision and embedding profile]
    B -->|Ready with matching plan| S[Skip committed revision]
    B -->|Lease acquired| C[Batch-read content hashes]
    C -->|Cache hit| D[Keep occurrence and reused vector key]
    C -->|Cache miss| E[Encode one vector per unique input]
    E --> F[Commit vector batch with conflict handling]
    F --> D
    D --> G[Check lease token and unchanged desired head]
    G -->|Current| H[Commit occurrences and ready state together]
    G -->|Stale| I[Reject completion and preserve committed cache]
    H --> J[Validate from saved plans with a read-only snapshot]
```

The content key is SHA-256 over canonical JSON fields for the exact input hash, model name, pinned revision, and embedding configuration fingerprint. This fingerprint includes the versioned CLS/L2 policy, resolved device family, precision, dimensions and token limit. Batch caps and GPU ordinals are excluded. A separate **job profile** combines the embedding configuration with the chunking configuration fingerprint. Identical input across editions can reuse a vector while each edition has its own occurrence IDs, source locations and access scope. [Cache fingerprint and key](cache.py) · [Revision profile](incremental.py) · [Chunk identity](../chunking/README.md#reproducibility-identifiers-and-citation-provenance)

The cache stores a primary-keyed `BYTEA` row plus model metadata. Reads fetch many keys in a parameterized query. Writes use a transaction with `ON CONFLICT DO NOTHING`, then read back the canonical vector. On corrupt cached values the read treats the row as a miss; repair locks and rechecks the row before replacement. This scheme is durable and coordinates competing workers without a separate cache service. Local-only SQLite would leave separate host caches, and flat vector files would need a concurrent metadata and locking protocol. There is no saved cross-database performance comparison. PostgreSQL is an exact cache and provenance store here; nearest-neighbor indexing is future work. [Cache implementation and schema](cache.py) · [Cache DDL](001_cache.sql) · [Atomicity, dtype and concurrency tests](../tests/test_embedding_cache.py)

`embedding corpus` reads complete saved plans, verifies their stored checksums, matches registered metadata, and can stage historical present revisions. `embedding run` targets the desired revision and can build a plan from a staged unified extraction. `run --reuse-saved` may stage compatible saved extraction first. Exact-content caching makes edits incremental. A change in paragraph content, table serialization or attached context can create a miss, while the same embedding bytes can be reused for unchanged inputs in the new edition. A scoped run for a deleted family reports historical occurrence IDs for future deactivation. [CLI](__main__.py) · [Incremental worker](incremental.py) · [Revision lifecycle tests](../tests/test_embedding_incremental.py)

`revision_jobs` has one row per `(version_id, profile_sha256)`, with a 1,800 s default lease and a ready timestamp, both based on database time. Row locks and token checks protect the desired head. The worker checks for renewal after emitted results, with a target interval of one-third of the lease. `_finish()` requires ownership, inserts occurrence rows with foreign keys to stored vectors, and commits ready state in the same transaction. A hard stop leaves committed vectors reusable. Retry after the lease expires. The saved-plan path releases its claim on Ctrl+C when it retains ownership. Concurrent workers can still infer the same cold content before either commits. The database converges on the same cached row. Queue coordination, cluster-level scheduling, and throughput under contention have yet to be tested at production scale. [Job and occurrence DDL](002_revisions.sql) · [Claim, renew, finish and failure paths](incremental.py) · [Registry state](../ingestion/README.md#desired-active-and-ready-are-separate)

## Validation and full Step 7 results

`embedding.validate` starts a `REPEATABLE READ, READ ONLY` transaction and streams each job's records with server-side cursors. It compares the exact saved occurrence IDs, ordinals, content hashes and provenance, and checks for duplicates, missing or unexpected occurrences, missing cache rows, mismatched model/revision/configuration, invalid dimensions or dtype, malformed byte lengths, nonfinite numbers, and out-of-tolerance norms. It checks ready job coverage and compares actual indexing eligibility with current registry state. The report caps issue examples while retaining counts. It checks the selected saved inventory and embedding profile, and runs without model inference. [Validator](validate.py) · [Missing-vector, corruption and stale-revision tests](../tests/test_embedding_validation.py)

| Step 7 measure | Actual result |
|---|---|
| Scope and exit status | 1,075 completed, zero failed; generation and validation both exited `0` |
| Occurrences and unique vectors | 62,249 embedded and validated; 26,539 unique rows |
| Cache and deduplication | 33,460 hits, 26,539 misses, 2,250 same-batch duplicates reused; 35,710 computations avoided (57.37%) |
| Validation | Zero errors, missing vectors, corrupt vectors, or emitted warnings; norms 0.999636–1.000361 |
| Forward workload | 7,250 batch attempts and completions; zero OOM, retry, or library recovery events |
| Runtime | 13,458 s generation (3 h 44 m 18 s); 406.75 s validator wall time; 14,068.28 s including setup and validation |
| Throughput | 4.63 occurrences/s and 1.97 new vectors/s through generation; 2.68 new vectors/s per logged inference second |
| Peak CUDA memory | 1,243,458,560 bytes allocated, 1,386,217,472 reserved (1.16 and 1.29 GiB) |
| PostgreSQL storage | 332,259,328 → 561,676,288 database bytes; +229,416,960 bytes. Visible databases together ended at 569,851,904 bytes. |
| Relation sizes including indexes | Dense cache 81,723,392 bytes; occurrence table 145,006,592 bytes; revision jobs 458,752 bytes |
| Revision and indexing state | 1,075 ready jobs, 775 eligible desired revisions, zero activated revisions |

Avoided computations equal `(62,249 − 26,539) / 62,249`, or 57.37%; this run began with an empty cache. The validator's internal elapsed time was 382.844 s. The longer wall measurement includes process startup and report handling. The first two documents logged roughly 90–106 s of inference each, and NVIDIA telemetry confirmed software thermal slowdown with an observed 93°C and a 210 MHz graphics clock. The end-to-end run also spent time outside logged inference, including PostgreSQL traffic, validation and Python work. Individual costs within that remainder were not profiled, so the laptop benchmark cannot be used as a Neon or Azure throughput guarantee. [Execution report and runtime observations](../data/embedding/step7/execution-report.json) · [Validation report](../data/embedding/step7/validation-report.json) · [Recorded storage samples](../data/embedding/step7/storage-monitor.jsonl)

## Reproduce and validate

Run from the repository root in a virtual environment. Set `DATABASE_URL` locally for registry and cache operations. The first model run downloads approximately 2.3 GB for the pinned checkpoint. After it is cached, set `HF_HUB_OFFLINE=1` to disable Hugging Face network access. Inference runs locally. Use a separate output path to repeat a benchmark.

### NVIDIA on Windows or Linux

Activate your environment and install the hardware-specific PyTorch wheel first. The saved NVIDIA runs used CUDA 12.8. [PyTorch wheel index](https://pytorch.org/get-started/previous-versions/#v291)

```powershell
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -B -m embedding.verify --device cuda:0 --precision fp16
python -B -m embedding.benchmark --device cuda:0 --precision both --seconds-per-precision 360 --report .local/embedding/replay-benchmark.json
python -B -m embedding.verify_batch --device cuda:0 --precision fp16
```

`embedding.verify_batch --batch-sizes 16 4 8 4` sets the four caps explicitly. For a CPU baseline, run `embedding.benchmark` with `--device cpu --precision fp32`.

### Apple Silicon

Use a native ARM64 Python environment. This route is implemented and still needs a recorded Mac verification. Start with FP32 and clear the MPS fallback setting.

```bash
python -m pip install -r requirements.txt
unset PYTORCH_ENABLE_MPS_FALLBACK
python -B -m embedding.verify --device mps --precision fp32
```

### Corpus and cache commands

For a new full run, initialize the schema and verify that the manifest is complete for the database before using `--snapshot`. Then run the corpus CLI. The same corpus command resumes after interruption. `--device cuda` in the validator identifies the stored backend namespace and works without an attached GPU. The validator writes JSON to standard output and exits `0` for pass, `1` for validation errors, or `2` for setup/input errors.

```powershell
python -B -m embedding init
python -B -m ingestion scan --snapshot --corpus data/documents
python -B -m embedding corpus --chunks data/chunks --device cuda:0 --precision fp16
python -B -m embedding.validate --chunks data/chunks --device cuda --precision fp16 --batch-size 256
python -B -m unittest discover -s tests -p 'test_embedding*.py' -v
```

For a cache-only experiment, `python -B -m embedding.migrate` creates just the dense cache table. Use one autocommit PostgreSQL connection per worker and pass an `EmbeddingCache` to `embed_chunks()` to exercise reuse across runs. [Cache migration](migrate.py) · [Batch API](batch.py)

The database tests are opt-in. Use separate disposable databases or schemas as each test requires and set `EMBEDDING_TEST_DSN`, `EMBEDDING_REVISION_TEST_DSN`, or `EMBEDDING_VALIDATION_TEST_DSN`. Set `EMBEDDING_VALIDATION_TEST_CUDA=1` only for the actual small GPU smoke check. The Step 7 runner used the existing CLI and checked visible PostgreSQL storage every two minutes with a 700 MB stop threshold. This watchdog belongs to the recorded local run and is not an option of the embedding CLI. [Cache tests](../tests/test_embedding_cache.py) · [Revision tests](../tests/test_embedding_incremental.py) · [Validation tests](../tests/test_embedding_validation.py) · [Local Step 7 runner](../.local/step7_controller.py)

## Proposed Azure scaling and unresolved bottlenecks

**Proposal for 2–3 million chunks.** Package this pinned worker into a Linux GPU job with an immutable manifest and chunk bundle snapshot in object storage. Schedule shards by study/family or registered revision, so one worker owns each revision and caches the model across its shard. Azure Machine Learning batch deployments are one possible job surface. Shared PostgreSQL in the same region would keep cache and revision coordination close to workers. Start with conservative per-GPU residency and writer concurrency, measure saturation, and scale only after checking database connections, network, storage and per-bucket latency. Use immutable input identity and fence tokens to make retries idempotent. This deployment and scaling curve have yet to be implemented or measured. [Azure Machine Learning batch endpoints](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-use-batch-endpoints) · [Current job ownership](incremental.py)

For $U$ unique vectors of dimension $d$ at $b$ bits per value, raw storage is $Udb/8$ bytes. At 2–3 million **unique** FP16 vectors this is **4.10–6.14 GB** before row metadata, indexes and occurrence provenance. Reusing the observed local relation footprint per occurrence would give roughly **7.3–10.9 GB for the vector and occurrence relations together**, assuming the same duplication rate and metadata mix. This is an extrapolation from Step 7, not a production storage commitment. Plan capacity with separate budgets for retention, WAL, backups, and database overhead. [Measured relation sizes](../data/embedding/step7/execution-report.json)

Prioritize sustained GPU profiling under controlled cooling and telemetry for tokenizer, forward, host transfer, cache, commit and provenance serialization time. Test length-aware packing with a token budget, bulk cache exchanges, and a narrower provenance representation keyed back to auditable source artifacts. Probe many-worker cold-cache contention before adding compute coalescing. At larger scale, keeping the whole document validation index in memory and using a long database validation snapshot may require partitioned audits with immutable input identities. Define retrieval-quality and version-publication tests before enabling a nearest-neighbor index. [Current benchmark hooks](benchmark.py) · [Current database audit](validate.py) · [Publication contract](../ingestion/contracts.py)
