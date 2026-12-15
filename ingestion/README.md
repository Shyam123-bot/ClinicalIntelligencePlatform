# Corpus ingestion and revision registry

Ingestion records **which source revision exists and which revision should be processed**. It connects a synthetic clinical operations database and a local document corpus to extraction, chunking, and embedding. The completed Step 7 run registered 1,075 source revisions in 775 document families. Embedding jobs became ready for all 1,075 revisions, and the active-version count stayed at zero. [Step 7 execution report](../data/embedding/step7/execution-report.json)

## Architecture

```mermaid
flowchart LR
    Ops[(Neon clinical, logistics, operations)] --> Snapshot[Frozen operational evidence]
    Snapshot --> Build[Synthetic document generation]
    Build --> Local[Local PDF, DOCX and XLSX files]
    Build --> Manifest[Authoritative manifest]
    Local --> Scan[Hash files and reconcile inventory]
    Manifest --> Scan
    Scan --> Registry[(PostgreSQL revision registry)]
    Registry --> Extraction[Optional registered extraction]
    Local --> Results[Saved extraction JSON and chunk plans]
    Results --> Embedding[Embedding worker]
    Registry --> Embedding
    Embedding --> Ready[(Ready jobs and indexing candidates)]
    Ready -. Future publication .-> Active[Published generation]
```

The operational tables store events and measurements. The registry stores document identity and processing state. The document corpus carries qualitative context, controlled instructions, and intentionally inconsistent records. Keeping these concerns separate lets an evaluator ask whether a document supports a finding while independently checking the operational numbers in SQL. [Operational audit](../data/eval_ground_truth/scale_audit.json) · [Golden cases](../data/eval_ground_truth/golden_tests.json) · [Reference SQL](../data/eval_ground_truth/annual_reference.sql)

## Operational database and corpus construction

The fixture grew from a bounded demonstration and a frozen annual OPS-A/OPS-B evaluation cohort to 24 calendar months of activity across 25 studies. The scale loader used set-based SQL in batches of 16 site registrations inside a transaction, serialized writers, rehearsed storage growth, and checked the storage budget before commit. The schema keeps one study/site registration per composite site key. A synthetic participant identifier on specimen records groups repeated visits without a separate patient table. [Archived fixture setup](../.local/fixture-build/SETUP.md) · [Foundation migrations](../.local/fixture-build/db/migrations/) · [Historical scale loader](../.local/fixture-build/db/load_scale.py)

| Operational table | Rows | Role |
|---|---:|---|
| `clinical.studies` | 25 | Study identity |
| `clinical.sites` | 200 | Study/site registrations and local time zones |
| `clinical.specimens` | 200,000 | Synthetic participant, visit, collection and specimen linkage |
| `clinical.lab_results` | 200,000 | Test and processing timestamps, results and completion state |
| `logistics.shipments` | 50,000 | Scheduled and actual shipment milestones |
| `logistics.shipment_specimens` | 200,000 | Shipment-to-specimen associations |
| `logistics.shipment_events` | 488,279 | Tracking observations, including intentionally incomplete or conflicting events |
| `operations.incidents` | 910 | Operational incidents |
| `operations.daily_site_kpis` | 50,000 | Daily aggregates with sample counts |
| `operations.detected_anomalies` | 6,581 | Materialized threshold-based flags |
| **Total** | **1,195,995** | **20,000 participants** |

The independent audit covered December 2, 2024 through November 20, 2026. It found zero broken links, invalid timestamps, or unvalidated foreign keys, and accounted for 1,829 unfinished records. It matched all 50,000 KPI rows, all 6,581 anomalies, and all 20 frozen golden cases. Event gaps remain deliberate. The audit counted 367 missing pickups, 1,474 duplicate deliveries, 507 conflicting deliveries, and 535 missing temperature observations. The historical load finished at 332,161,024 database bytes, with 323,551,232 bytes across the audited tables and their indexes, including 185,999,360 index bytes. These are the historical load measurements. Step 7 reports a later database snapshot. [Scale audit](../data/eval_ground_truth/scale_audit.json) · [Scale load report](../data/eval_ground_truth/scale_load.json)

The daily detector applies a deterministic baseline. For earlier-day means $m_i$ weighted by valid specimen counts $n_i$, the preceding calendar month's mean is $b=\sum_i n_i m_i/\sum_i n_i$. A day is flagged when its mean is at least $1.25b$, the baseline is positive, the day has at least three eligible observations, and the baseline has at least 30. Day boundaries use site-local collection dates. Total turnaround uses completed, chronologically valid records. Stage metrics require a valid pickup and carry their own denominator. This makes the flag explainable and reproducible. It is a triage signal subject to seasonality, cohort composition and missing observations. [KPI and anomaly refresh SQL](../.local/fixture-build/db/refresh_metrics.sql)

### Document inventory

The archived generator used ReportLab, python-docx, and openpyxl with deterministic IDs and version metadata. It combined a frozen Neon extract for KPI, incident, and shipment observations with synthetic procedures, kits, and pricing. One file lives under `data/documents/<study>/<category>/` per document revision. Each study has 43 files. The corpus validation records intentional discrepancies and a missing-section fixture, and records 1,075 files totaling 43,534,050 bytes. It does not establish a byte-identical rebuild of the final corpus. The current manifest and original bytes are the replay inputs for the runtime. [Archived build entry point](../.local/fixture-build/corpus/build.py) · [Corpus validation](../data/eval_ground_truth/document_validation.json) · [Manifest](../data/documents/manifest.json)

| Document category | Format | Files | Per study |
|---|---|---:|---:|
| Protocol | PDF | 75 | 3 |
| Laboratory manual | PDF | 75 | 3 |
| Courier report | PDF | 150 | 6 |
| Laboratory report | PDF | 100 | 4 |
| Compliance report | PDF | 100 | 4 |
| Operational study document | DOCX | 100 | 4 |
| Incident report | DOCX | 150 | 6 |
| Budget | XLSX | 75 | 3 |
| Kit configuration | XLSX | 100 | 4 |
| Site performance report | XLSX | 150 | 6 |
| **Total** | **500 PDF / 250 DOCX / 325 XLSX** | **1,075** | **43** |

The version-2 manifest carries `document_id`, `study_id`, `family_id`, `version`, effective dates, type, title, path, format, byte count, SHA-256, report periods, references, access scope, and optional visual-routing data. Effective end dates are exclusive in the corpus convention. `snapshot_sha256` identifies the source snapshot used for fixture construction. Evaluator-only files are separate from the source manifest. [Manifest](../data/documents/manifest.json) · [Document evidence](../data/eval_ground_truth/document_evidence.json) · [Citation locations](../data/eval_ground_truth/document_locations.json)

## Registry, change detection, and worker flow

| Setting or record | Implementation |
|---|---|
| Connection | `DATABASE_URL` from the environment or `.env`; psycopg and PostgreSQL |
| Initialization | Idempotent migration under a transaction advisory lock |
| Family key | `(study_id, family_id)` in `ingestion.documents` |
| Revision key | `(study_id, family_id, fingerprint)` in `ingestion.versions` |
| Source inputs | `--corpus data/documents` and `--cache data/extracted` |
| Scan scope | One `--snapshot` or one or more `--family STUDY/FAMILY` values |
| Extraction lease | 1,800 seconds by default, using PostgreSQL time and a random UUID fence |
| States | `pending`, `extracting`, `extracted`, `partial`, `failed`; presence is a separate flag |

[`read_snapshot()`](registry.py) validates identifiers, paths, formats, effective dates, unique document IDs, and unique family revision numbers within the input snapshot. It reads actual bytes and replaces the input record's hash with the observed SHA-256. The revision fingerprint is a second hash over a canonical sorted compact JSON record containing the selected metadata and that file digest. The hash detects same-size edits and revisions corrected under an unchanged version label. Canonical metadata means a changed title, path, or visual setting can create a new revision even when the file bytes match. `document_id` identifies a declared edition in the manifest; the fingerprint distinguishes observed corrections to it. [Registry implementation](registry.py) · [Registry migration](001_registry.sql)

```mermaid
flowchart TD
    A[Read manifest and checksum source files] --> B[Reconcile in one advisory-locked transaction]
    B --> C{Family and observed versions}
    C -->|New or restored| D[Insert or restore desired revision]
    C -->|Modified| E[Update presence and desired pointer]
    C -->|Unchanged| F[Keep existing registry state]
    C -->|Absent in full snapshot| G[Tombstone and clear both pointers]
    D --> H{Optional processing requested}
    E --> H
    F --> H
    H -->|Yes| I[Claim available revision with token and expiry]
    I --> J[Reuse matching Office JSON or extract temporary copy]
    J --> K{Token still owns unexpired lease}
    K -->|Yes| L[Store bundle and clear lease]
    K -->|No| M[Discard stale result]
```

- **New or restored.** Record all declared revisions and choose the latest by effective date, then revision number. Future effective dates are not filtered out during this selection.
- **Modified.** Insert unseen fingerprints and update observed presence. A changed desired revision or a changed set of present revisions marks the family modified. Removing just one edition keeps its history and can change the desired pointer. The active pointer is preserved during an ordinary update.
- **Unchanged.** A repeated inventory produces the same desired pointer and set of revisions. Already extracted jobs cannot be claimed again. `reconcile()` can still hand observed IDs to optional processing, which checks eligibility.
- **Deleted.** A missing family in a complete `--snapshot` becomes a tombstone. Its revisions become non-present and its pointers clear. A file listed in the manifest that cannot be read aborts the scan transaction. Scoped scans preserve unrelated families.

The database uses a corpus-wide advisory lock for inventory transactions, database constraints for family ownership, and short claim/finish transactions around work done outside the database lock. A worker can reclaim an expired extraction lease. The original worker cannot finish with its old token. `finish()` checks token and expiry. It does not recheck presence at completion, so a result can remain on an old history row if the inventory changed mid-flight. `cached_bundle()` accepts complete Word/Excel output that matches the registry record and source hash. Legacy PDF output does not include all routing settings for this path. Registered extraction uses the native PDF reader on a temporary copy with external vision disabled. A resulting `partial` row requires operator intervention or an updated revision because the current claim query only retries `failed`, `pending`, and expired `extracting` states. [Claim and finish](registry.py) · [Registered extraction](processing.py)

### Desired, active, and ready are separate

`desired_version_id` selects the current processing target. `active_version_id` is reserved for a published generation. Same-family foreign keys prevent cross-family pointers. The trigger rejects a new active assignment to a superseded revision, while allowing an already active predecessor to remain during staging. `embedding.indexing_candidates` exposes only present, ready desired versions that have extraction or verified saved-plan evidence. The view supplies eligible work. The publication ledger, rollback mechanics, retrieval-time filtering, and index updates remain proposed. [Registry migration](001_registry.sql) · [Boundary contracts](contracts.py) · [Embedding revision SQL](../embedding/002_revisions.sql)

The proposed publisher validates a staged generation, then atomically checks the expected active pointer and current desired revision before writing publication history and switching the pointer. Retrieval would scope candidates to the authorized published version and generation. An as-of lookup would use both the document's effective dates and the publication timeline. [Publication contract](contracts.py)

Step 7 used `embedding corpus` to stage from existing validated chunk plans, including historical present revisions. `registered_plan_version()` verifies the saved metadata against the registry. The embedding worker checks that the desired head stayed stable throughout its lease. This path avoids rewriting the extraction bundles to PostgreSQL and leaves the registry's extraction state independent of embedding readiness. [Embedding integration](../embedding/incremental.py)

## Reproduce and validate

Run from the repository root. Set `DATABASE_URL` locally. Use a disposable database for integration tests. A full snapshot asserts authority to tombstone absent families. The `--process` option can perform new extraction, so omit it when only registering existing sources.

```powershell
python -m pip install -r requirements.txt
python -B -m ingestion init
python -B -m ingestion scan --family OPS-A/OPS-A-OSD
python -B -m ingestion scan --snapshot --corpus data/documents
python -B -m unittest discover -s tests -p test_ingestion.py -v
```

For a scoped update, run `python -B -m ingestion scan --family OPS-A/OPS-A-OSD --process` to stage extraction. To reuse compatible saved extraction for an embedding job, initialize the embedding tables once, scan the family, then run `python -B -m embedding run --family OPS-A/OPS-A-OSD --reuse-saved`. This path checks the saved chunk plan checksum, source revision, and extraction input hash before reusing the saved bundle. [Ingestion CLI](__main__.py) · [Scoped embedding CLI](../embedding/__main__.py)

Set `INGESTION_TEST_DSN` to an empty disposable PostgreSQL database to exercise the lifecycle test. It covers new, unchanged and modified records, reuse/resume, history, and scoped versus snapshot deletion. CLI exit codes are `0` for success, `1` for incomplete optional processing, and `2` for input or database errors. Use the saved extraction and embedding validators to check downstream artifacts. [Lifecycle test](../tests/test_ingestion.py) · [Extraction validation](../extraction/README.md#reproduce-and-validate) · [Embedding validation](../embedding/README.md#reproduce-and-validate)

If the local fixture archive is present, replay its original document generator into a scratch directory. The current corpus includes later visual and native-PDF adjustments, so preserve the accepted manifest and measure any replay against the applicable snapshot. [Archived build command and inputs](../.local/fixture-build/SETUP.md) · [Final visual and native-PDF audit](../data/eval_ground_truth/document_validation.json)

```powershell
Push-Location .local/fixture-build
python -m pip install -r requirements-corpus.txt
python -B -m corpus.build --snapshot data/document_sources/neon_evidence.json --output replay-documents
Pop-Location
```

| Recorded run or check | Result |
|---|---|
| Step 7 registry and embedding migrations | 6.589 s, exit `0` |
| Authoritative manifest reconciliation | 194.955 s, exit `0`; 775 new families, 1,075 present revisions |
| Post-embedding readiness audit | 1,075 ready revision jobs, 775 indexing candidates, zero active revisions |
| Historical corpus verification | 1,075 files across 25 studies, 20 golden evidence cases, 72 case citation locations |

[Step 7 execution report](../data/embedding/step7/execution-report.json) · [Synthetic corpus audit](../data/eval_ground_truth/document_validation.json)

## Trade-offs and follow-up work

- **Manifest snapshots versus watching files.** A checked inventory gives explicit authority for deletions and reproducible replay. Watching the directory could detect changes sooner, but directory events alone cannot distinguish intentional removal from a temporarily unavailable mount. The scan hashes every selected file and performs row-level reconciliation inside a serialized transaction. Bulk registration and storage-backed immutable source snapshots are possible optimizations.
- **Content hash versus file timestamps.** SHA-256 catches same-size edits and works across operating systems. It requires reading source bytes and only establishes exact identity. A one-byte metadata change can invalidate downstream work even when a human sees identical content.
- **Leases versus a separate queue.** PostgreSQL is the durable coordinator and already contains revision state. Short lease transactions fence stale writes. Extraction leases currently lack renewal, and the scan does not claim immutable filesystem snapshots. A source file changed between scanning and processing can fail the source checksum check.
- **Effective dates and access scope.** The registry retains metadata for later temporal queries and permissions. Choosing a desired revision is simpler than resolving authorized as-of publication. Enforcing the latter requires the future publisher and retrieval service.
- **Fixture realism.** The 20 cases validate deterministic SQL and document evidence for known scenarios. They do not measure detector generalization, embedding relevance, or end-to-end RCA accuracy. The archived build scripts under `.local/` are local artifacts and may be absent on a fresh checkout. [Project data paths](../README.md#15-working-with-the-existing-data)
