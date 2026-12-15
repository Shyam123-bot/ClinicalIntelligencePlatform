# Structure-aware chunking

Chunking transforms complete [extraction bundles](../extraction/README.md) into deterministic, citation-ready embedding inputs. It preserves paragraphs and sentences, repeats relevant table headers, and separates visual descriptions from native evidence. The recorded full build produced **62,249 chunks from 1,075 documents**. The longest chunk was **985 tokens**, within the **1,024-token limit**. [Full build report](../data/chunks/report.json) · [Full validation report](../data/chunks/final-validation-report.json)

## Architecture

```mermaid
flowchart LR
    E[Unified ordered extraction JSON] --> P[Validate and route by content type]
    M[Manifest or registry revision identity] --> P
    T[Pinned BGE-M3 tokenizer] --> P
    P --> N[Narrative and list runs]
    P --> B[Whole table rows with headers]
    P --> V[Saved visual descriptions]
    N --> C[Attach headings, notes and captions]
    B --> C
    V --> C
    C --> I[Build occurrence ID, content hash and provenance]
    I --> A[Audit structure, token limits and coverage]
    A --> O[Verified per-document chunk plan]
    O --> D[Dense embedding and content cache]
```

| Configuration | Value | Reason |
|---|---|---|
| Embedding/tokenizer model | `BAAI/bge-m3` | Counts come from the exact downstream model family |
| Tokenizer revision | `5617a9f61b028005a4858fdac845db406aefb181` | Stable tokenization and offsets across runs |
| Target | 768 tokens | Packing objective with room for structure and source context |
| Maximum | 1,024 tokens | Hard bound for the final embedding input used by this project |
| Narrative overlap | Up to roughly 100 tokens within a run | Carry a preceding suffix across real splits when it fits |
| Chunking version | `2` | Included with the sorted configuration fields in a SHA-256 fingerprint |
| Dependencies | `tokenizers==0.21.1`, `huggingface-hub==0.36.2` | Load the fast tokenizer without loading the encoder |

[`ChunkingConfig`](config.py) requires integer sizes with `0 < target <= max` and `0 <= overlap < target`. The config accepts configurable sizes; use `--max-tokens 1024` or lower for compatibility with the embedding worker. [`ChunkTokenizer`](tokenizer.py) downloads the pinned `tokenizer.json`, caches it in process, and disables truncation and padding. There is no encoder inference or token-to-text reconstruction in the production splitter. [Dependencies](../requirements.txt) · [Embedding input limit](../embedding/config.py)

## Packing decisions

Let $\tau(S)$ be the number of tokens in the fully assembled string $S$, including special tokens. A candidate chunk with prefix $P$ and body $B$ is accepted only when $\tau(P \Vert B)\leq 1024$. For adjacent packing boundaries, the greedy rule tries to reduce $|\tau(P \Vert B)-768|$ without exceeding the maximum. A whole paragraph or complete table can exceed the target when its final size fits. Re-tokenizing the concatenated string matters because token boundaries can change where the prefix and body meet. [Tokenizer and split implementation](tokenizer.py) · [Narrative packing](text.py) · [Table packing](table.py)

### Narrative, titles, and headings

`chunk_text()` forms runs of consecutive text and list items in the same section. A change of section or any intervening structural artifact ends the run and resets overlap. A complete paragraph is the first packing unit. When too large, `paragraph_parts()` tries sentence punctuation with a limited abbreviation list, then token offsets in the original string. It preserves the characters and whitespace at boundaries. `_overlap_start()` tries source suffix offsets from the preceding chunk in the same run and shrinks overlap until the next required unit fits. Actual overlap is recorded in characters with exact source spans. [Text implementation](text.py) · [Oversized text and overlap tests](../tests/test_text_chunking.py)

`resolve_context()` attaches headings and document or worksheet titles, then resolves notes using explicit links first or unique supporting evidence. Examples include a Word note in the artifact's block, a PDF caption close to a matching artifact, or a PDF footnote marker present in the table or native visual labels. If a source span is already represented it can be recorded without repeating its text. Ambiguous, unattached, or oversized context falls back to standalone chunks. This avoids producing misleading table/footnote associations. [`resolve_context()`](context.py) · [Prefix attachment and fallback](pipeline.py)

### Tables and spreadsheets

`chunk_table()` reconstructs the logical grid from row, column, and span metadata. Overlapping cells or invalid extents fail validation. Markdown groups preserve whole source rows and repeat the active header tiers when table data continues into a new chunk. A vertical merge label carries into the rows it spans. Horizontal body merges occupy one rendered cell; header text can repeat over its columns for readability. Empty values stay empty, and a headerless source gets blank Markdown header syntax as a rendering aid. Cell text is escaped, including table delimiters. Excel serialization includes the saved result, formula, meaningful number format and comment if present. [Grid, serializer and row splitter](table.py)

Each table chunk records inclusive `table_rows`, `table_header_rows`, exact copied `table_cells`, and for Excel, separate header and body ranges under `worksheet_ranges`. PDF continuation provenance is retained when available. If a single complete row plus required headers and prefix exceeds the hard limit, the chunker reports an `OversizedTableRow` and fails the document rather than publishing a partial result. Wide-row strategies such as column partitioning remain proposals because they would require entity keys and cross-partition citation rules. [Table tests](../tests/test_table_chunking.py)

### Visuals and separately located evidence

`chunk_visual()` packages the extraction's saved descriptions for an image, chart, or diagram. An unverified response receives an explicit text label and carries `visual_verification` metadata. Separately extractable native labels and inline captions can be attached or emitted on their own if needed. Skipped regions with reasons and unsupported scanned pages are represented as explicit exclusions. Missing, truncated, or failed required vision results cause a failed plan. These chunks embed text descriptions with image coordinates. They do not contain a native image embedding or establish the accuracy of the described numbers. [Visual routing](visual.py) · [Full validation findings](../data/chunks/final-validation-report.json)

| Alternative | Trade-off and evidence |
|---|---|
| Fixed token windows | Simple and easy to batch, but can cut through a row, a merged header or a note reference. A conceptual baseline with no recorded corpus ablation. |
| Recursive text splitting | Good fallback within an oversized paragraph. Applied after legal source and section boundaries, where it can still preserve exact offsets. A generic separator chain alone cannot recover table structure. |
| Embedding-based semantic splitting | Can place boundaries at meaning shifts, for example by thresholding adjacent sentence cosine distance. Proposed only. It adds inference and a tuning threshold and still needs hard limits and artifact constraints. |
| Structure-aware packing | Implemented. Preserves citation units and document structure and avoids repeated inference for deciding boundaries. Its fidelity relies on extraction quality and source conventions. |

## Reproducibility, identifiers, and citation provenance

```mermaid
flowchart TD
    E[Read extracted JSON and revision metadata] --> H[Compute input and configuration fingerprints]
    H --> R{Complete matching plan with valid checksum?}
    R -->|Build mode and matching| U[Reuse existing chunk file]
    R -->|Build mode and stale or missing| B[Construct and validate chunk plan]
    B -->|Valid| W[Atomically replace document chunk file]
    B -->|Invalid| F[Record failure and preserve existing file]
    R -->|Validate-only mode| V[Recheck saved chunks against extraction]
    W --> S[Summarize results]
    U --> S
    V --> S
```

`DocumentMetadata.from_extraction()` cross-checks the extraction envelope against its manifest record or registry fingerprint. `build_occurrence()` returns the shared `ChunkOccurrence` contract. The ID is UUIDv5 over a canonical tuple of study, family, revision fingerprint, chunk configuration fingerprint, locations, optional table row bounds, and final zero-based ordinal. The content key is `SHA256(UTF8(prefix + body))`. A moved or reissued chunk can get a different occurrence ID while retaining its content key. An altered prefix or table rendering changes the input hash because the encoder receives different text. [Schema and IDs](schema.py) · [Shared contract](../ingestion/contracts.py) · [Downstream cache key](../embedding/cache.py)

The payload carries document and family IDs, effective dates, version and scope, ordered original element IDs, PDF pages/bounds or Word blocks/notes or worksheet cells/ranges, and separate primary and attached source spans. E.g., a budget chunk can cite the data row group **and** the repeated header rows, and a chart chunk points to the page region plus the saved visual-verification status. Consumers can reconstruct what was packed and cite the original location. [Budget chunk example](../data/chunks/OPS-A/OPS-A-BUD-v03.json) · [Visual chunk example](../data/chunks/OPS-C/OPS-C-LPR-20260331-v01.json)

The CLI hashes the canonical extraction bundle and stores a separate checksum of the whole chunk output excluding its checksum field. Build mode reuses only a complete matching plan with zero saved errors and a valid checksum. A change in extraction JSON, revision identity or configuration invalidates it. The validator recomputes metadata, hashes/IDs, actual token lengths, source order and offset coverage, and compares all required rows, cells, headers, formulas, text and visual fields against the extraction. The usable denominator excludes only explicit documented visual omissions. `--validate-only` writes no chunk artifacts and emits a JSON report to standard output. [CLI and checkpoint logic](__main__.py) · [Coverage and validation](validate.py)

## Measured results

| Measure | Full-corpus result |
|---|---|
| Build and independent validation | 1,075 built, zero reused on that run, 518.378 s; 1,075 independently validated in 102.481 s |
| Content types | 35,159 text; 24,073 table; 1,472 heading; 503 chart; 501 diagram; 519 image; 4 footnote; 18 caption chunks |
| Source formats | 37,271 PDF; 8,298 DOCX; 16,680 XLSX chunks |
| Token distribution | Minimum 6, mean 238.57, median 115, P95 782, maximum 985 |
| Token buckets | 40,163 at 1–128; 6,875 at 129–256; 1,406 at 257–512; 13,805 at 513–1,024 |
| Narrative overlap | All 35,159 narrative chunks recorded zero overlap. No overlapping chunks in this corpus; the split/overlap path is tested on constructed long runs. |
| Required and covered content | 40,729 narrative, 33,269 heading, 3,778 title, 232,793 table rows, 1,508,221 table cells, 6 footnotes, 19 captions, 1,523 visual descriptions, 12,163 native label spans. Coverage was complete against the saved extraction. |
| Errors and warnings | Zero errors and oversized table rows; 1,523 unverified descriptions, 95 visual exclusions and 7 missing-header warnings |
| Output storage | 339,530,279 document JSON bytes; 341,073,909 bytes including reports |

P95 uses the nearest-rank definition $x_{\lceil0.95N\rceil}$ after sorting. Coverage counts source spans or table coordinates, so headings, notes and captions can be covered via attached context even when standalone counts are smaller. [Full build report](../data/chunks/report.json) · [Independent validation report](../data/chunks/final-validation-report.json) · [Benchmark corpus bucket inventory](../.local/embedding/cuda-benchmark.json)

### Six-document integration review

| Document | Role | Chunks | Build seconds | Repeated-header chunks |
|---|---|---:|---:|---:|
| `OPS-A-PRO-v03` | Long clinical protocol | 219 | 0.741 | 0 |
| `OPS-C-LPR-20260331-v01` | Laboratory report with chart and diagram | 33 | 0.088 | 0 |
| `OPS-P-CUR-20261031-v01` | Courier report | 33 | 0.081 | 0 |
| `OPS-A-OSD-v03` | Word operational specification | 61 | 0.137 | 0 |
| `OPS-A-BUD-v03` | Excel budget | 119 | 2.419 | 108 |
| `OPS-A-SPR-20261122-v01` | Excel site performance | 12 | 0.163 | 5 |

All 477 occurrence IDs were unique in the six-document review, with six deterministic rebuilds. The review found two attached and four standalone footnotes in the protocol, and one standalone caption in the selected laboratory PDF. Both extraction-content and config cache-invalidation checks passed. One comparison retained 12 identical content hashes after a configuration change, as expected when final text is unchanged. These are saved integration observations, not timings recomputed for this README. [Review details and sample payloads](../.local/chunking-final-review/review-details.json) · [Review validation](../.local/chunking-final-review/validation-report.json)

## Reproduce and validate

Run from the repository root. The build can be resumed with the same command and settings. Use `--id` more than once for a smaller sample and a disjoint output directory for experiments. The final validation report is also the inventory used by the embedding reader.

```powershell
python -m pip install -r requirements.txt
python -B -m chunking --output data/chunks
$report = python -B -m chunking --output data/chunks --validate-only
if ($LASTEXITCODE -eq 0) { $report | Set-Content data/chunks/final-validation-report.json -Encoding utf8 }
python -B -m unittest discover -s tests -p '*chunking.py' -v
```

[Foundation tests](../tests/test_chunking.py) · [Pipeline and resume tests](../tests/test_pipeline_chunking.py) · [Narrative tests](../tests/test_text_chunking.py) · [Table tests](../tests/test_table_chunking.py)

## Trade-offs and future work

- The splitter uses deterministic heuristics and model-aligned tokenizer counts. Narrative punctuation rules are limited for unusually formatted clinical text. Real overlap was zero in the corpus because source-bounded runs fit or restarted at artifact and section boundaries. Evaluate longer external documents before tuning overlap or introducing a semantic split threshold.
- Table Markdown and copied cell metadata increase input and storage size. They make headers, merged labels, formulas and provenance inspectable. A compact table representation or selective column chunking should be tested against exact cell coverage and eventual retrieval relevance.
- The processing loop retains one document's extracted elements, chunks and validation structures, plus corpus-level report summaries. Very large individual worksheets or many millions of occurrences may benefit from streaming or compact manifests after measuring memory and serialization costs.
- Coverage verifies that saved extraction evidence survives chunking. It cannot recover missing headers or improve incorrect Gemini transcriptions. Retrieval relevance, authorization, indexing and end-to-end question evaluation are later stages. [Extraction quality](../extraction/README.md#limitations-and-next-experiments) · [Embedding consumer](../embedding/README.md)
