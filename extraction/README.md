# Document extraction

This module converts the synthetic corpus into ordered, citation-ready JSON. The completed corpus contains **1,075 extracted documents**. PDF paragraphs and tables come from native PDF parsing and layout recognition. Gemini supplies separate, explicitly unverified observations for selected visuals. Word and Excel are read from their structured file formats. **OCR and scanned-page processing were excluded from the completed corpus run.** [Final extraction report](../data/extracted/report.json) · [Source corpus audit](../data/eval_ground_truth/document_validation.json)

## Architecture and configuration

```mermaid
flowchart LR
    M[Source manifest and files] --> C[Verify path and SHA-256]
    C --> P[PDF native layout and TableFormer]
    C --> W[Word OOXML blocks and notes]
    C --> X[Excel worksheets and formulas]
    P --> R[PyMuPDF region discovery and targeted table repair]
    R --> G[Gemini for selected visual crops]
    P --> U[Unified ordered elements]
    R --> U
    G --> U
    W --> U
    X --> U
    U --> J[Atomic document JSON checkpoint]
    J --> V[Read-only structural and citation validation]
    J --> K[Structure-aware chunker]
```

| Setting | Current implementation |
|---|---|
| Entry point | `python -B -m extraction` and [`main()`](__main__.py) |
| Corpus and output | `data/documents/manifest.json` → `data/extracted/<study>/<document>.json` |
| PDF | Docling `2.66.0`, docling-core `2.58.0`, native text, `do_ocr=False`, `do_table_structure=True`, TableFormer `ACCURATE` |
| PDF fallback and rendering | PyMuPDF `1.26.6`; cropped PNGs at 144 dpi |
| CPU thread setting | `--threads 4`; Docling accelerator selection is delegated to its runtime |
| Word and Excel | python-docx `1.2.0`, openpyxl `3.1.5` |
| Vision | OpenAI-compatible HTTP API; configured Gemini default `gemini-3.5-flash-lite` |
| Credentials and endpoint | `GEMINI_API_KEY`; optional `EXTRACTION_VLM_MODEL`, `EXTRACTION_VLM_URL` and `EXTRACTION_VLM_API_KEY` for a configured endpoint |
| Native-only switch | `--native-only` disables VLM requests even if credentials are configured |
| Vision retry and limits | Up to three attempts for selected HTTP failures; connect/read timeout 10/90 s; ordinary visual response cap 1,400 tokens |

[Pinned dependencies](../requirements.txt) · [PDF configuration](pdf.py) · [Vision configuration](vision.py)

## PDF, Word, and Excel processing

### Native PDF layout and table structure

`Pdf.native()` lazily builds one `DocumentConverter` in the worker and reuses it. Native PDF text supplies strings and positioned text cells. Layout inference supplies regions and classes such as heading, picture, and table. TableFormer uses visual encoder/decoder reasoning to recognize a table's row/cell structure and cell extents. With native PDF text, recognized cell positions can be matched to text already present in the file. This separates **where a cell is and which rows or columns it spans** from **what text it contains**. Our normalization retains one-based cell positions, row/column spans and header flags, then carries page coordinates and source order forward. The project pins accurate mode; there is no measured fast-versus-accurate ablation for this corpus. [Implementation](pdf.py) · [Docling technical report](https://arxiv.org/abs/2408.09869) · [TableFormer paper](https://openaccess.thecvf.com/content/CVPR2022/html/Nassar_TableFormer_Table_Structure_Understanding_With_Transformers_CVPR_2022_paper.html)

`Pdf.extract()` overlays visual regions in page reading order, carries headings into the section field, and normalizes a numbered marker to a footnote when appropriate. For the documented continuation exhibit, the first three table rows are explicitly marked as headers and later tables link to `continued_from`. `recover_table()` uses shading, native text, and a clipped PyMuPDF text-grid finder to repair the specific case where Docling labeled a filled table as a picture. It emits simple spans for that fallback. Using it selectively retains the richer Docling structure for actual merged grids. [PDF recognition, region routing and repair](pdf.py) · [Multi-page table fixture](../data/extracted/OPS-A/OPS-A-PRO-v03.json)

### Office artifacts

`word()` walks paragraphs and tables in OOXML source order. It assigns styles to titles, headings, captions and footnotes, resolves note references, and infers row spans from repeated cell XML. The first table row and explicitly marked Word header rows supply header flags. A source location has a one-based block and an authored page based on explicit page breaks. This supports stable citations across Office renderers while leaving exact rendered pagination outside the extractor. Drawings are reported as issues. [Word reader](office.py) · [Office test fixtures](../tests/test_extraction.py)

`spreadsheet()` opens workbooks twice. The regular reader exposes formulas and formatting; the `data_only=True` reader exposes the stored formula result. `worksheet()` prefers declared tables and auto-filter ranges, expands the region to a recognized merged group header above the table, and uses a fixture-aware fallback when no range is defined. Cells preserve coordinates, values, formulas, number format, merge spans, comments and header flags. Cells outside tabular regions remain ordered text or title elements. Cached values may be missing or stale because the reader never recalculates Excel formulas. [Excel reader](office.py) · [Budget extraction example](../data/extracted/OPS-A/OPS-A-BUD-v03.json)

### Gemini visual enrichment and scan boundary

Charts and diagrams can be vector drawings even when their parent page has selectable text. `visual_regions()` uses embedded image boxes, known title phrases, and designated manifest exhibit pages to route images, charts, and workflows. `Pdf.view()` retains selectable labels as `visual.native_text` where available and sends a PNG of the selected region for visual interpretation. The prompt asks for labels, chart units and values, or workflow edges depending on artifact type. The image and prompt condition an autoregressive text response. The provider's output is stored with its model and status, and there is no independent visual scorer in this module. [Region extraction](pdf.py) · [Vision client](vision.py)

The accepted run used a figures-only wrapper that skipped ambiguous image regions and excluded whole scanned pages from Gemini. All **9,257 PDF pages** in the final source audit had selectable text. Why the distinction matters: a raster label inside an otherwise native document can contain relevant text, whereas a scanned page replaces the primary native document text with pixels. A generic `scanned_page` branch and prompt remain in the code for older probes. The ordinary CLI has no dedicated `--figures-only` switch, so use the known native corpus or the archived figures-only wrapper for the same policy. [Figures-only wrapper](../.local/extraction/resume_figures_only.py) · [Native-PDF conversion audit](../data/eval_ground_truth/document_validation.json) · [Raster-label example](../data/extracted/OPS-B/OPS-B-LAB-v03.json)

| Visual status | Meaning |
|---|---|
| `unverified` | Nonempty model response retained as provisional evidence |
| `skipped` | Region excluded with a reason, while its source location remains recorded |
| `pending` | Description unavailable or outside the active request policy |
| `truncated` / `failed` | An output-length or request error that requires review or retry |

## Output contract and resumability

[`extract()`](__main__.py) verifies the path is within the corpus and checks source SHA-256 whenever it reads a source file. It writes schema-versioned JSON with identifiers, effective date, access scope, source hash, issues and elapsed time. Elements carry a one-based `order`, `content_type`, `section`, neighboring context links for artifacts, and one or more source locations. Coordinates are PDF page number and top-left points, Word block and authored page, or Excel sheet and A1 cell/range. For a PDF box the top-left transform uses $y_{\mathrm{top}}=H-y_{\mathrm{PDF,upper}}$ and $y_{\mathrm{bottom}}=H-y_{\mathrm{PDF,lower}}$ for a bottom-left-origin source page of height $H$. This makes locations consistent with the page renderer. [Unified JSON and atomic writes](__main__.py) · [PDF coordinates](pdf.py)

### Reading the code and saved examples

Start at [`main()` and `extract()`](__main__.py) for CLI selection, cache checks and format routing. Follow [`Pdf.extract()` and `Pdf.native()`](pdf.py) for PDF structure, [`word()` and `worksheet()`](office.py) for Office files, [`Vision.describe()` and `Vision.infer()`](vision.py) for model calls, and [`check_document()`](validate.py) for the independent audit.

| Saved output | What to inspect |
|---|---|
| [Protocol](../data/extracted/OPS-A/OPS-A-PRO-v03.json) · [Laboratory manual](../data/extracted/OPS-A/OPS-A-LAB-v01.json) | Protocol page 62, element 402, is a footnote with a top-left PDF box. |
| [Courier report](../data/extracted/OPS-A/OPS-A-CUR-20251231-v01.json) · [Laboratory report](../data/extracted/OPS-A/OPS-A-LPR-20260331-v01.json) · [Compliance report](../data/extracted/OPS-A/OPS-A-QAR-20261122-v01.json) | The laboratory report's element 40 is an unverified Gemini chart description with a page and crop box. |
| [Operational specification](../data/extracted/OPS-A/OPS-A-OSD-v01.json) · [Incident register](../data/extracted/OPS-A/OPS-A-INC-20251231-v01.json) | Operational specification block 6 anchors a 4-by-4 table on authored page 1. |
| [Budget](../data/extracted/OPS-A/OPS-A-BUD-v01.json) · [Kit configuration](../data/extracted/OPS-A/OPS-A-KIT-v01.json) · [Site report](../data/extracted/OPS-A/OPS-A-SPR-20251231-v01.json) | Budget `Estimate!C4` preserves the formula `='Rate card'!B4` and the saved value `27`. |
| [Skipped image example](../data/extracted/OPS-D/OPS-D-CUR-20251231-v01.json) | Element 40 retains its page 6 box and `skipped` status with the reason `Unverified image region.` |

```mermaid
flowchart TD
    A[Read selected manifest records] --> B{Reusable document JSON?}
    B -->|Complete and source SHA matches| C[Reuse checkpoint]
    B -->|Usable partial PDF and vision available| D[Enrich existing visual locations]
    B -->|Missing or incompatible| E[Read source and build ordered bundle]
    D --> F[Atomic file replacement]
    E --> F
    C --> G[Update run report]
    F --> G
    G --> H[Independent validation of saved files]
```

The writer uses a temporary file in the output directory and a replace operation, so an interrupted write does not masquerade as a complete checkpoint. The CLI updates an aggregate report after the first document, every ten documents, and on normal completion. On resume, complete outputs matching schema version and the manifest's source digest are reused. A compatible partial PDF can enrich saved visual regions without running full Docling again. This gives document-level recovery. A process-local cache keys returned descriptions by artifact kind and exact PNG digest. The HTTP client retries selected rate-limit and server responses, respects bounded retry hints, and blocks further requests after certain authentication, endpoint, or exhausted rate-limit failures. Already complete JSON can be reused across vision model changes, so forcing a vision refresh requires an explicit separate run or overwrite. The validator independently hashes the originals, including on a warm cache. [CLI checkpoint handling](__main__.py) · [HTTP retries and cache](vision.py) · [Resume check](../data/extracted/resume-check-report.json)

## Measured alternatives and bottlenecks

The saved three-PDF CUDA profile initialized the converter once. Both layout and TableFormer ran on `cuda:0` on an RTX 3050 Ti Laptop GPU with Torch `2.9.1+cu128`. The default Python environment in that comparison had the CPU-only wheel and CUDA unavailable. Timers in a staged converter can overlap. Native wall includes normalization and source checks. Serialization is measured separately, and no Gemini requests were sent in this profile. [Profiler](../.local/extraction/profile_three_pdfs.py) · [Profile results](../data/extracted/profile-three-pdfs.json)

| Document | Pages | Native wall (s) | Cold init (s) | Parse (s) | Layout (s) | Table (s) | Normalize/check (s) | Serialize (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `OPS-A-LPR-20261122-v01` | 7 | 13.575 | 3.441 | 0.329 | 2.859 | 8.187 | 0.213 | 0.023 |
| `OPS-C-CUR-20261122-v01` | 7 | 10.188 | 0 | 0.453 | 2.498 | 9.469 | 0.137 | 0.012 |
| `OPS-A-PRO-v03` | 63 | 213.056 | 0 | 7.673 | 61.655 | 210.171 | 1.511 | 2.261 |

**PyMuPDF-only comparison.** Native text took 0.013, 0.011 and 0.232 s in the same document order. Whole-PDF line-based table discovery took 0.951, 1.164 and 13.133 s and missed all three first-page tables. With a known box and a text strategy, the simple tables matched 35/35 and 36/36 cells. The first protocol table matched 15/20, and both complex appendix probes matched 34/41 and produced 12 rows for a 10-row reference. This explains the selective PyMuPDF repair and why TableFormer remains the default for complex layouts. [Three-PDF profile and cell comparisons](../data/extracted/profile-three-pdfs.json)

**Vision comparisons.** Separate historical Gemini requests took 2.084–3.197 s across five image/chart/workflow probes and 2.534 s for one historical scan probe. Across that combined sample, 19/19 marker checks and 51/53 numeric checks matched. Two chart values were transcribed as 14.37 instead of 14.57 and 14.97 instead of 15.07. A localhost trial processed two PDFs in 871.977 s with three timeouts and three truncations. A separate 1,783.510 s chart trial recorded two truncated responses. An older scan trial recorded an incompatible `dtype` argument. Those experiments motivated the remote, crop-level path and retention of `unverified` status. A sample comparison cannot establish corpus-wide visual accuracy. [Gemini sample](../data/extracted/gemini-sample-report.json) · [Local visual trials](../data/extracted/vision-document-report.json) · [Chart truncation trial](../data/extracted/chart-sample-report.json) · [Historical scan trial](../data/extracted/scan-sample-report.json)

## Full-corpus measurements and validation

| Measure | Recorded result |
|---|---|
| Completed documents and source checksums | 1,075 verified, zero final bundle issues |
| PDF / Word / Excel coverage | 500 PDFs and 9,257 pages; 250 Word files and 2,012 authored pages; 325 workbooks and 1,766 worksheets |
| Extracted structural elements | 40,729 text, 33,269 headings, 3,778 titles, 10,775 tables, 6 footnotes, 19 captions |
| Visual regions | 503 chart, 501 diagram, 614 image elements; 1,523 unverified descriptions and 95 skipped regions |
| Office sample and corpus runs | 3 files in 4.314 s and 575 files in 1,975.853 s |
| [Native-only CUDA smoke run](../.local/extraction/cuda-native/report.json) | One PDF in 70.338 s, with six visual regions pending |
| Resumed corpus run | 16,538.135 s (4 h 35 min 38 s), with 697 reused; subsequent single-document retry took 2.379 s |
| Cache check | 3 reused in 0.044 s, with saved output hashes and modification times preserved |
| Independent extraction audit | Exit `0`; 87 citations resolved, 500 document-level visual verification warnings, 7 missing-header warnings |
| Saved output storage | 226,164,348 document JSON bytes; 226,368,269 bytes including reports in `data/extracted/` |

The resumed timing includes prior checkpoints. Structural warnings remain in scope even when a bundle is complete. The earlier independent audit took 14.2 s. The final citation inventory uses `Approved services!A4:B8` for the supplementary `OPS-C-BUD-v03` example because the extra column was blank. [Extraction report](../data/extracted/report.json) · [Office report](../data/extracted/office-report.json) · [Retry report](../data/extracted/retry-report.json) · [Citation inventory](../data/eval_ground_truth/document_locations.json)

[`check_document()`](validate.py) compares manifest fields and source digests, checks page/worksheet presence and content shape, validates table grid and source coordinates, and checks visual status and skip reasons. Golden citations resolve by page and section or by a worksheet range contained in a saved region. The validator prints findings with severity and document ID. It exits `0` for a clean audit, `1` for validation errors, and `2` for setup or input-loading errors. The extraction CLI itself exits `2` when a selected bundle remains partial or failed. Adjudicating a clinical claim or transcription requires comparison with the original evidence. [Validator](validate.py) · [Extraction CLI](__main__.py)

## Reproduce and validate

Run from the project root. Use a separate output directory for examples so a test run preserves the accepted artifacts. The native PDF sample can end in `partial` when visuals remain pending. Configure Gemini credentials locally only for a deliberate vision run.

```powershell
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -B -m extraction --native-only --id OPS-A-PRO-v03 --output .local/extraction/native-example
python -B -m extraction --native-only --format docx --format xlsx --output .local/extraction/office-example
python -B -m extraction --id OPS-B-LAB-v03 --output .local/extraction/vision-example
python -B -m extraction.validate --manifest data/documents/manifest.json --extracted data/extracted --citations data/eval_ground_truth/document_locations.json
python -B -m unittest discover -s tests -p test_extraction.py -v
```

For a GPU repeat, install the CUDA-capable Torch build for your driver and confirm CUDA in the same interpreter before profiling. Docling's layout/table model weights must already be cached for offline execution. The recorded local profiler and figures-only wrapper used `.local/extraction/cuda` and `.local/extraction/cuda-vision`. Prior SmolVLM and Qwen3-VL/llama.cpp experiments ran outside the standard extraction path. The local helpers and reports may be absent on a fresh checkout. [Profiler](../.local/extraction/profile_three_pdfs.py) · [Figures-only wrapper](../.local/extraction/resume_figures_only.py)

## Limitations and next experiments

- Reading order and merged/header reconstruction can fail on unfamiliar layouts. Corpus-specific anchors improve these fixtures at the cost of portability. Benchmark a labeled set of rotated, nested, borderless and genuinely multi-page tables before replacing the current routing.
- Embedded Word drawings and Excel charts are outside the format readers. A dedicated visual path would need format-specific anchors and a separate quality check. Formula display values can change with a recalculation outside the pipeline.
- VLM output has transcription errors and provider quotas can leave partial work. A visual benchmark should report numeric agreement by artifact type and keep uncertain values distinct from native text. A persistent visual cache would need model and prompt identities.
- Table recognition was the dominant cost on the long protocol. A proposed speedup is selective fast/native routing with holdout table-cell and header-fragment checks. Moving parsing to a faster device alone does not prove equal extraction quality.
- The [chunker](../chunking/README.md) relies on stable source order and coordinates. The [registry](../ingestion/README.md) owns revision and presence state. Reconciling policy, source, and extractor-version identities more strictly would improve cache invalidation and auditability.
