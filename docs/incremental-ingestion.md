# Incremental document ingestion

The PostgreSQL registry tracks a stable document by `(study_id, family_id)`. Each observed version stores its source `document_id`, path, actual SHA-256, revision, effective date and extraction-relevant metadata. A fingerprint of that record distinguishes corrections made under the same revision number and makes repeated inventory events idempotent.

The source manifest is the inventory. The registry reads file bytes to detect changes even if the manifest still lists an older SHA-256. It stages all declared revisions for selected families and makes the latest by effective date, then revision, the desired version. Historical version rows and their saved extraction bundles are retained. A full authoritative snapshot tombstones absent families and clears their active pointers. Scoped scans leave other families alone. An unreadable file still listed in the manifest aborts the transaction. Remove the entry from the authoritative manifest to record a deletion.

Scans stage registry records. With `--process`, pending and failed versions get a time-limited claim. A later worker can take over after the claim expires, and a stale token cannot overwrite the newer result. Completed versions are skipped. Matching complete Word and Excel JSON can be reused from the existing cache. PDF cache records lack the source routing configuration needed for safe reuse, so an explicitly processed PDF uses the existing native extraction route. It can remain `partial` if it needs visual descriptions. Processing uses a temporary source copy and writes staged JSON to PostgreSQL. The existing extraction cache stays read-only.

## Local PowerShell

Run from the repository root with a local or development PostgreSQL connection already set in `DATABASE_URL` or `.env`.

```powershell
python -m pip install -r requirements-ingestion.txt
python -B -m ingestion init
python -B -m ingestion scan --family OPS-A/OPS-A-OSD
python -B -m ingestion scan --family OPS-A/OPS-A-OSD --process
```

Use `--corpus` and `--cache` to point to different directories. Use `--snapshot` in place of `--family` only when the manifest is authoritative for the entire registry. A scan returns `0` on success, `1` if explicitly processed work remains incomplete, and `2` for input or database errors.

Run the integration test with `INGESTION_TEST_DSN` set to a disposable PostgreSQL database that has no `ingestion` schema. The test creates the schema and leaves its rows in that disposable database.

```powershell
python -B -m unittest discover -s tests -p test_ingestion.py -v
```

## Chunk indexing and publication boundary

The current registry keeps active and desired version pointers separate. Extraction completion never switches the active pointer. The interfaces in `ingestion/contracts.py` describe the future implementation.

1. The chunker emits an occurrence per source location. Derive its ID from the family, version fingerprint, source anchor and ordinal. Identical content keeps distinct occurrences and provenance.
2. The indexer keys embedding reuse on the content hash, embedding model, model version and preprocessing fingerprint. It stages every new occurrence with current provenance, even when reusing a vector, and leaves removed occurrences out of the new generation.
3. Publication must validate the staged generation before a single PostgreSQL transaction compares the desired and active pointers, records publication history, and switches the active version and generation. Retry the same generation idempotently. Rollback should compare the current active pointer and restore a previously validated generation.
4. Retrieval must filter vector candidates by PostgreSQL's authorized published version and generation. Historical lookups also require the revision, the effective dates, and the publication timeline when an as-of timestamp is requested. A deletion leaves the family without a current generation while preserving historical records.

Qdrant writes and reads, publication transactions, and the historical publication ledger are future work.

## Incremental embedding jobs

Run from the repository root with the existing `DATABASE_URL` configured. Initialize the job tables and select a registry family explicitly. Run an ingestion scan first to record the latest source hashes.

```powershell
python -B -m embedding init
python -B -m ingestion scan --family OPS-A/OPS-A-CUR-20260331
python -B -m embedding run --family OPS-A/OPS-A-CUR-20260331 --reuse-saved
```

Use `--reuse-saved` to stage a matching saved extraction for a pending or failed revision. The saved chunk output must be complete and its signature, revision fingerprint and input hash must match. For other new source revisions, prepare their extraction with the ingestion CLI before running the job. The embedding worker processes only the desired revision and sends cache misses to the model. A completed revision with the same model, backend, precision and chunking profile is skipped.

Each cache write commits at the batch level. If a worker exits unexpectedly, rerun the same command after its lease expires. Database updates recheck the lease token and desired revision. All occurrence references are committed together, with foreign keys requiring corresponding cache entries. The `embedding.indexing_candidates` view lists ready jobs for current desired revisions. Future indexing must select its expected profile and recheck the desired revision when committing publication.

The report matches unchanged content by hash and groups remaining edits by section and artifact type. The obsolete count compares occurrence IDs, which change across revisions even when their content is reused. Deleted families report historical occurrence IDs as deactivation candidates. The embedding worker does not alter the registry's active pointer.
