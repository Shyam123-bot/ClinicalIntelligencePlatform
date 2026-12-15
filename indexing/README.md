# Indexing

## Step 1 · Qdrant Cloud

Both collaborators use the same Qdrant Cloud development cluster. The Python client uses HTTPS on Windows and macOS without involving the local GPU. PostgreSQL continues to track embedding readiness and revision eligibility.

## Credentials

Set `QDRANT_URL` to the cluster HTTPS endpoint and `QDRANT_API_KEY` to a cluster **Database API key** in your own Git-ignored `.env`. Initialization and the disposable smoke test require permission to create collections. The test also needs permission to write, query, and delete its disposable collection. `indexing check` only reads. [Qdrant Cloud connection setup](https://qdrant.tech/documentation/cloud/getting-started/#create-an-api-key-and-connect)

## Collection contract

| Setting | Value |
|---|---|
| Collection | `clinical_chunks` |
| Dense vector | `dense`, 1,024 dimensions, cosine, Float16 |
| HNSW | `m=16`, `ef_construct=100` |
| Sparse vector | `bm25`, IDF modifier |
| Topology | One shard, one replica |
| Client | `qdrant-client==1.20.0` |

Initialization creates a missing collection and always validates the returned schema. An incompatible collection is reported with field-level differences and left intact. The infrastructure smoke test uses handwritten sparse indices and values. The BM25 scoring test below checks generated weights against the cloud server.

## Run from the repository root

```text
python -m pip install -r requirements.txt
python -B -m indexing init
python -B -m indexing check
python -B -m indexing audit
```

`init` and `check` require both Qdrant settings. `audit` uses `DATABASE_URL` for a separate read-only PostgreSQL query. Ready jobs include retained historical revisions. The candidate view requires the current desired revision of a present, non-deleted family with a ready job and extraction or saved-plan evidence.

### Verified results

- Qdrant Cloud `1.20.2` worked with client `1.20.0`. The first initializer created `clinical_chunks`, the second reused it, and the compatibility check passed.
- Seven tests passed, including dense and sparse searches and payload reads from two independent cloud clients. The disposable collection was removed. The exact point count in `clinical_chunks` is zero.
- The Neon audit found 1,075 ready revisions. The 775 current desired revisions cover 30,747 occurrences. The other 300 are retained historical revisions with 31,502 occurrences. No revisions are active.

Enable the cloud smoke test explicitly. It writes two synthetic points to a randomly named disposable collection, verifies dense and sparse search and payloads from two clients, then removes that collection.

```powershell
$env:INDEXING_TEST_CLOUD = '1'
python -B -m unittest discover -s tests -p test_indexing.py -v
```

On macOS, the equivalent command is `INDEXING_TEST_CLOUD=1 python -B -m unittest discover -s tests -p test_indexing.py -v`.

## Free-tier capacity

The Free cluster has one node, 0.5 vCPU, 1 GB RAM and 4 GB disk. One point per current candidate occurrence would use **63.0 MB** for dense values alone (`30,747 × 1,024 × 2` bytes). Including all 62,249 saved occurrences would use **127.5 MB**. Budget separately for HNSW, sparse vectors, payloads and write overhead. Those costs and query throughput require measurements after indexing. [Qdrant Cloud Free cluster limits](https://qdrant.tech/documentation/cloud/create-cluster/#free-clusters)

## Step 2 · BM25 sparse vectors

[The builder](sparse.py) reads `embedding.indexing_candidates` in one read-only Neon transaction. It checks the saved validation inventory, revision metadata, ordered occurrence IDs, and content SHA-256 hashes. Candidate selection uses the desired revision and one ready embedding profile. Each occurrence contributes independently to corpus statistics, even when several occurrences share identical content. Two CPU passes fit the model and stream one vector per occurrence into a local snapshot. The CLI stages the bundle and renames it into place after a successful build.

[The tokenizer](bm25.py) uses Unicode NFKC, case folding and dash normalization. It keeps identifiers such as `OPS-A-PRO-v03`, terms such as `5-FU` and `N-acetylcysteine`, and measurements such as `2.5mg/kg` searchable. Both `2.5 mg/kg` and `2.5mg/kg` produce `2.5` and `mg/kg`. Vocabulary IDs are assigned in sorted term order and persisted as a list indexed by ID. The list position provides a collision-free ID with no hashing. Queries use the same tokenizer, assign weight 1 to each distinct known term, and omit unknown terms.

For a term with frequency $f$ in a chunk of length $L$, the stored weight is

$$w(t,d) = \frac{f(k_1+1)}{f + k_1(1-b+bL/\overline{L})}, \quad k_1=1.2,\quad b=0.75$$

Qdrant multiplies matching query weights by $\log(1+(N-df+0.5)/(df+0.5))$ and returns the sparse dot product. The persisted document frequencies are available for inspection and offline verification. The indexed values contain only TF saturation and length normalization. [Qdrant IDF modifier](https://qdrant.tech/documentation/manage-data/indexing/#idf-modifier) · [BM25 scoring formula](https://qdrant.tech/course/essentials/day-3/sparse-retrieval-demo/)

### Reproduce the snapshot and tests

```powershell
python -B -X utf8 -m indexing.sparse --expect-documents 775 --expect-occurrences 30747
python -B -X utf8 -m unittest discover -s tests -p test_bm25.py -v
$env:INDEXING_TEST_CLOUD = '1'
python -B -X utf8 -m unittest discover -s tests -p test_bm25.py -v
Remove-Item Env:INDEXING_TEST_CLOUD
```

Set `DATABASE_URL` in `.env` for generation. The cloud test also uses the Qdrant credentials and deletes its disposable collection after the run. The CLI defaults to the Git-ignored `data/indexing/bm25` directory. Use `--output` with a new directory for a repeat build. Use `--profile` when the registry has multiple ready profiles. The [focused tests](../tests/test_bm25.py) use saved PDF courier, Word operations and Excel budget chunks alongside small manual fixtures.

| File | Contents |
| --- | --- |
| `corpus.json` | Snapshot SHA-256, registry candidate bindings, tokenizer and Unicode versions, vocabulary, document frequencies, average length and BM25 parameters |
| `vectors.jsonl` | Occurrence ID, content SHA-256, sorted term IDs and TF weights on each line |
| `report.json` | Coverage, sparsity, storage estimates and stage timings |

### Measured on the initial snapshot

| Metric | Result |
| --- | ---: |
| Current revisions / chunk occurrences | 775 / 30,747 |
| PDF / Word / Excel occurrences | 20,785 / 3,647 / 6,315 |
| Vocabulary / total lexical tokens | 18,605 / 1,936,483 |
| Mean chunk length | 62.98 tokens |
| Nonzero dimensions per vector, min / mean / median / P95 / max | 1 / 35.39 / 30 / 82 / 143 |
| Total nonzeros / empty vectors | 1,088,248 / 0 |
| Raw `uint32` IDs and `float32` values, excluding index and payload overhead | 8,705,984 bytes |
| Local bundle on disk, including JSON metadata | 32,340,257 bytes |
| Neon read / fitting / vector generation | 7.15 s / 22.06 s / 25.20 s |
| Total runtime / throughput | 54.40 s / 565.19 occurrences/s |

Eight BM25 tests passed. Qdrant Cloud `1.20.2` matched six manual scores across three queries with maximum absolute error `4.10 × 10⁻⁷`. The disposable collection was removed and `clinical_chunks` still held zero points. A separate readback checked every occurrence ID, weight and persisted document frequency.

### Additions, deletions and rebuilds

- Qdrant updates query-time IDF as its indexed sparse points change. The default IDF uses shard-level statistics, so the single-shard collection uses one corpus-wide set of frequencies. A study filter does not recompute those frequencies. [Qdrant search and IDF](https://qdrant.tech/documentation/search/search/)
- New and removed chunks also change the average chunk length. Use a frozen average between rebuilds for stable weights. Recompute weights for the whole retained corpus when adopting a new average.
- A fresh sorted vocabulary can shift IDs when terms are added or removed. A future incremental publisher can append new IDs and retain retired ones, or publish a rebuilt vocabulary together with every vector from that rebuild. The snapshot builder produces full, immutable bundles.
- Token matching is lexical. Case folding improves matching across capitalizations, while synonyms, typo tolerance and phrase matching remain outside this step. Markdown and source headings in the saved chunk text count toward length and term frequency. Qdrant storage and performance under full load remain unmeasured.

## Step 3 · Chunk payload and metadata indexes

[The payload builder](payload.py) pairs a saved `ChunkOccurrence` with its exact PostgreSQL `ingestion.versions` row. It checks document identity, authored version, revision fingerprint, access scope, source file metadata, the deterministic occurrence ID and the SHA-256 of the exact saved text. It rejects missing access scope and invalid citation locations. The builder takes the generation from the caller and sets `publication_eligible` to `false`.

| Payload field | Type | Index and use |
| --- | --- | --- |
| `study_id` | String | Keyword for exact study isolation |
| `access_scope` | String | Keyword for exact checks against the caller's allowed scope |
| `document_id` | String | Keyword for restricting a search to a known document |
| `document_type` | String | Keyword for narrowing to a source class such as protocol or budget |
| `chunk_type` | String | Keyword for narrowing to an artifact such as text, table or chart |
| `revision_id` | Positive integer | Equality-only integer lookup using `ingestion.versions.id` |
| `index_generation` | String | Keyword for selecting one index generation of the revision |
| `publication_eligible` | Boolean | Boolean for excluding unvalidated staged points |
| `family_id`, `document_version`, `revision_fingerprint` | String, positive integer, SHA-256 | Registry lineage, authored version and verification |
| `effective_date`, `effective_until` | ISO date string, ISO date string or null | Effective dating from the registry |
| `schema_version`, `occurrence_id`, `content_sha256` | Integer, UUID string, SHA-256 | Schema version and occurrence integrity |
| `text` | String | Exact saved chunk text, including its contextual prefix |
| `citation` | JSON object | Original source path, format and checksum, section, ordered source locations and optional artifact metadata |

Rows with no listed index are stored for citation display or validation. PostgreSQL resolves document family and historical revision lookups. Qdrant indexes only the eight filtering fields, keeping the full text, hashes and nested citation data out of its payload indexes. An incompatible index raises an error before initialization creates any missing indexes. [Qdrant payload indexes](https://qdrant.tech/documentation/manage-data/indexing/)

PDF citations retain page numbers, bounding boxes and coordinate systems. Word citations retain section headings, block numbers and authored page breaks. Excel citations retain sheet names, cells, table row and header ranges, and cell details. The builder also preserves source text spans, visual verification status and other saved per-chunk provenance under `citation`.

The flag and generation are inputs for later publication. A retrieval service must enforce the caller's authorized study and access scope and use the registry-resolved revision and published generation together. Eligibility alone grants no access. Version and generation stay separate so a rebuilt generation can be staged for an existing revision.

```powershell
python -B -X utf8 -m indexing init
python -B -X utf8 -m indexing check
$env:INDEXING_TEST_CLOUD = '1'
python -B -X utf8 -m unittest discover -s tests -p test_indexing_payload.py -v
Remove-Item Env:INDEXING_TEST_CLOUD
```

On Qdrant Cloud `1.20.2` with client `1.20.0`, the initializer created eight indexes on the empty `clinical_chunks` collection. The second run created zero, and the read-only check passed. Seven focused tests passed, including seven round-trips and 14 filtered searches in a disposable collection. Creating its indexes took 1.34 s. Median end-to-end request times were 56.5 ms for dense and 51.2 ms for sparse across seven cases per vector type. These timings include network latency on a seven-point fixture.

A read-only validation of all 30,747 current occurrences across 775 Neon revisions took 27.52 s. Compact JSON totaled 144.38 MB with the full payload, including 129.12 MB above `{ "text": ... }` alone. The mean payload was 4.70 KB. Those are serialized byte counts measured locally, with no Qdrant storage overhead included. The collection stayed empty and PostgreSQL reported zero active revisions.

## Step 4 · Staged dense and sparse point writes

[Point assembly](points.py) binds the BM25 corpus snapshot to current Neon candidates. It streams saved chunk plans and BM25 rows in their saved order and checks their occurrence IDs and content hashes. It resolves the current ready occurrence in Neon, compares its ordinal and provenance, and verifies the content-addressed cache key against the pinned BGE-M3 revision, FP16 embedding configuration and chunking profile. The existing cache reader checks dimensions, dtype, finite values and L2 norm. The payload builder binds each point to the registry revision and marks it ineligible for publication.

[The writer](upsert.py) accepts 1–512 points per request. Each Qdrant point ID is derived from the generation and occurrence UUID, so replay uses the same ID while separate generations can coexist. Writes use `wait=True`. The checkpoint binds the source fingerprint, target, collection, generation and expected count. It records only completed writes via atomic replacement. On restart the writer checks the saved prefix against Qdrant and replays uncertain writes. Transport timeouts, temporary server errors and rate limits get a bounded backoff. Step 4 writes target disposable collections only. [Qdrant point loading and idempotency](https://qdrant.tech/documentation/manage-data/points/)

### Run the benchmark

```powershell
python -B -X utf8 -m unittest discover -s tests -p test_point_indexing.py -v
python -B -X utf8 -m indexing.benchmark --report data/indexing/step4-benchmark.json
```

The report path must be new. The benchmark fixes the sample and seed, reads Neon once, and writes a temporary point fixture. Each arm inserts the same 1,024 real points into a fresh disposable collection of the same configuration. Timed throughput includes local point decoding, Qdrant requests, per-batch checkpoints and the final filtered count. Client memory is sampled process RSS. Network bytes count HTTP request and decoded response bodies, excluding headers, TLS and TCP. Cloud CPU and resident memory are sampled between arms, and shard telemetry reports vector and payload sizes. [Qdrant monitoring metrics](https://qdrant.tech/documentation/operations/monitoring/)

The benchmark downloads the complete sample once to compare point IDs, payloads, sparse 32-bit values and dense vectors. Qdrant normalizes cosine vectors on upload, so readback compares against normalized Neon vectors within FP16 tolerance. A separate 39-point test interrupts an acknowledged remote write before its local checkpoint, injects a lost response on restart, and checks that repeating the upserts converges to the same exact count. [Qdrant cosine normalization](https://qdrant.tech/documentation/faq/)

Use one writer per checkpoint. A restart re-reads the confirmed prefix to check its last point. The original BM25 bundle contains no per-vector checksum, so the reader checks occurrence and content bindings, term IDs, and weight bounds. Its file hash detects changes across a checkpointed run. Server-side optimizer and HNSW behavior at full-corpus size remain unmeasured.

### Measured results

The sample contained 688 PDF, 128 Word and 208 Excel chunks across 12 documents. Each arm wrote 1,024 points without retries. Times include local decoding, requests, checkpoint writes and final counting.

| Batch size | Points/s | Mean HTTP time | P95 HTTP time | Peak RSS increase |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 133.1 | 380.5 ms | 592.3 ms | 6.19 MB |
| 128 | 181.7 | 561.3 ms | 733.9 ms | 11.67 MB |
| 256 | 298.4 | 629.0 ms | 741.9 ms | 30.68 MB |
| 512 | 368.8 | 959.4 ms | 1,017.8 ms | 74.66 MB |

Each arm sent about 25.94 MB in HTTP request bodies. The 512-point arm used two requests, so its P95 is the slower observation. Batch size 256 is a balanced starting point for this machine, pending a larger benchmark. Full readback confirmed all 1,024 payloads and sparse vectors. The minimum dense cosine was 0.999999955, with maximum absolute difference 0.00009321 after normalization. The 39-point interruption, retry and repeat test passed.

Cloud resident memory samples rose from 72.4 MB at baseline to a maximum observed 245.4 MB. The sampled disk and memory quota flags stayed clear. Shard telemetry reported approximately 2.66 MB of vector data and 1.88 MB of payload data for the test collection. These telemetry figures do not represent total disk use. The disposable collection was removed and `clinical_chunks` remained empty. The detailed [benchmark report](../data/indexing/step4-benchmark.json) includes per-arm measurements.

## Step 5 · Incremental publication

`prepare_revision` classifies a registry family as new, modified, unchanged, or deleted. For a ready revision it verifies the saved plan and embedding profile, then reserves a generation against the current publication. `index_revision` builds dense and sparse points in batches, validates the Qdrant readback, and publishes the complete generation. It reads cached dense vectors by content hash, including unchanged chunks from edited documents. A missing or invalid dense vector stops staging. Save the returned generation ID and worker token alongside the checkpoint. After an interruption, pass them to `load_generation` and rerun `index_revision` with the same source and checkpoint.

Qdrant points start ineligible. Publication locks the PostgreSQL document row, checks the desired revision, worker token and previously active generation, then sets and verifies Qdrant eligibility. A conditional PostgreSQL update commits the active generation. The generation row binds the active revision to that pointer. If Qdrant succeeds and PostgreSQL aborts, the previous pointer remains authoritative. A retry of the validated generation repeats the eligibility update and attempts the same conditional switch. A failed or superseded generation can be marked failed and cleaned up.

Use `retrieval_scope` for sparse queries and pass both its result filter and search parameters to the returned collection. The result filter requires the published revision and generation, study, family and authorized scopes. The IDF corpus covers all published generations in that study and collection within the caller's allowed scopes. Both filters come from one PostgreSQL read. A query already in flight uses the publication it resolved when it started. [Qdrant scoped IDF](https://qdrant.tech/documentation/manage-data/multitenancy/)

Rollback restores a retained generation after checking its eligible point count and the current pointer. Deletion excludes the family as soon as the registry marks it deleted. The deletion handler retires the previous generation, and `cleanup` removes retired or failed points and verifies their removal. Keep generations for as long as rollback is needed and use one worker per checkpoint. Competing generations use distinct point IDs and conditional publication.

The first generation seeds the BM25 vocabulary and average chunk length from the existing bundle. PostgreSQL serializes term additions per collection. Existing IDs and the average length stay fixed for the collection's lifetime. For periodic maintenance, measure average chunk length on the live corpus. When a new average is warranted, build and validate a separate collection using a fresh BM25 bundle and reuse the dense cache. Treat the two collections as separate scoring corpora during migration. The Step 5 implementation keeps the Qdrant write guard restricted to disposable collections.

```powershell
$env:INDEXING_PUBLICATION_TEST = '1'
python -B -X utf8 -m unittest discover -s tests -p test_publication.py -v
Remove-Item Env:INDEXING_PUBLICATION_TEST
```

The opt-in test uses the configured Neon and Qdrant services. It creates isolated PostgreSQL schemas and a randomly named Qdrant collection, exercises the saved-plan, cache, and publication interfaces, then removes the fixtures.

## Step 6 · Read-only index audit

Run a collection audit or pass one PostgreSQL `ingestion.versions.id` with `--revision`. Reports use a new output path. The CLI exits with status 1 if the audit finds errors.

```powershell
python -B -m indexing.validate --collection clinical_chunks --report data/indexing/collection-audit.json
python -B -m indexing.validate --collection YOUR_COLLECTION --revision 123 --batch-size 128 --report data/indexing/revision-123-audit.json
```

The audit reads Neon in a repeatable-read, read-only transaction. It resolves each generation's stored source fingerprint to its ready embedding job, then fetches expected Qdrant IDs by batch. It compares the dense values with the FP16 cache, the text and citations with the registry occurrence, and each sparse weight with the collection's frozen BM25 parameters. A separate Qdrant scroll detects orphan points and duplicate occurrence aliases. A private SQLite scratch file tracks only aliases across pages. Collection metadata checks cover the original eight payload indexes and the `family_id` index used by Step 5.

The audit checks both the result and IDF filters against PostgreSQL publication state and exercises denied scopes with exact Qdrant counts. A revision audit still scans Qdrant IDs so it can find points that belong to the revision's generation but carry the wrong revision ID. A point count change during the audit produces a warning. Run certification on a quiescent collection because Neon and Qdrant do not share one snapshot. Older jobs without a saved plan checksum require the original validated chunk plans, supplied via `--chunks`.

```powershell
$env:INDEXING_VALIDATION_TEST = '1'
python -B -m unittest discover -s tests -p test_index_validation.py -v
Remove-Item Env:INDEXING_VALIDATION_TEST
```

The integration test uses existing dense and sparse vectors for three saved PDF, Word, and Excel chunks. It writes only to random disposable schemas and a disposable collection for fixture setup and fault injection. The validator itself uses read-only calls. The completed fixture audit detected missing points, dense corruption, citation corruption, sparse weight changes, duplicates and orphans, invalid eligibility, publication inconsistency, and broadened retrieval and IDF filters.

## Step 7 · HNSW benchmark

The runner samples current occurrences in proportion to their study and source format, using a fixed seed. It reserves the same number of query occurrences per study and keeps them out of every indexed sample. These queries are cached document embeddings used as proxies for user queries. Identical content in distinct occurrences can still produce tied distances. The runner records strict ID-overlap recall and a tie-aware comparison. Neither metric measures which results a person would consider relevant.

The benchmark builds one disposable collection at a time and reuses each graph for multiple search settings. Ingestion copies existing dense vectors, sparse vectors, and chunk payloads. Construction time starts when optimization is enabled and includes the wait for Qdrant to report a green collection with every dense vector indexed. Optimizer polling adds a small timing delay.

Qdrant exact cosine search establishes the reference on the indexed FP16 data. Each measured row uses the same held-out queries and five warmup searches. Latency measures one client request at a time and includes the network. Qdrant segment telemetry identifies the graph or scan path independently from recall. A separate control uses the default 10,000 KB full-scan threshold. Qdrant Cloud accepts a minimum threshold of 10 KB, which the sweep uses to make graph traversal measurable. [Qdrant filtered-search planner](https://qdrant.tech/documentation/search-design/vector-search-filtering/)

```powershell
python -B -m indexing.hnsw_benchmark --grpc --output data/indexing/step7-run
python -B -m indexing.hnsw_results data/indexing/step7-run
```

Use a new output directory and an environment with Matplotlib for the plot command. The benchmark saves its graph, search, telemetry, and exact reference results. The plot command also exports searchable CSV results and a configuration recommendation. It prefers configurations meeting 99% strict recall in both modes at both cutoffs, then 95% if none meet 99%. Among configurations within 10% of the best worst-case P95 at the chosen target, it favors the smaller graph and lower construction and search settings. [Qdrant search controls](https://qdrant.tech/documentation/search/search/)

The recorded run completed 100 measurement rows using 10,000 indexed points and 50 held-out occurrences. All seven disposable collections were removed. The best minimum strict recall came from `M=32`, `ef_construction=200` and `ef_search=256`. Its minimum strict recall was 85.0%, worst P95 was 60.2 ms, and tie-aware recall was 100% in all four cases. The run did not meet 95% strict recall in both search modes. Twenty-two proxy queries shared a content hash with an indexed occurrence. The default planner control used a scan for study-filtered searches. The raw results and plot are stored locally under `data/indexing/step7/`.
