"""Build or validate resumable document chunk files from saved extraction JSON."""

import argparse
from collections import Counter, defaultdict
from math import ceil
import json
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile
from time import perf_counter

from .config import ChunkingConfig
from .pipeline import chunk_document, input_fingerprint
from .schema import DocumentMetadata
from .tokenizer import ChunkTokenizer
from .validate import validate_chunks


def _read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(data, file, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            file.write("\n")
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _signature(bundle: dict) -> str:
    return input_fingerprint({key: value for key, value in bundle.items() if key != "output_sha256"})


def _document(record, tokenizer, extracted_path, output_path, *, validate_only, overwrite):
    extracted = _read(extracted_path)
    document = DocumentMetadata.from_extraction(extracted, record)
    cached = None
    if not overwrite or validate_only:
        try:
            cached = _read(output_path)
        except (OSError, ValueError):
            if validate_only:
                raise
    matches = (
        isinstance(cached, dict) and cached.get("schema_version") == 1 and cached.get("status") == "complete"
        and cached.get("input_sha256") == input_fingerprint(extracted)
        and cached.get("chunking_config_fingerprint") == tokenizer.config.fingerprint
        and (cached.get("document") or {}).get("revision_fingerprint") == document.revision_fingerprint
    )
    if validate_only:
        validation = validate_chunks(cached, extracted, document, tokenizer)
        if not matches or cached.get("output_sha256") != _signature(cached):
            validation["errors"].append({"code": "stale_output", "message": "Output identity or file digest differs"})
        return ("failed" if validation["errors"] else "validated"), {**cached, "validation": validation}
    if (matches and cached.get("output_sha256") == _signature(cached)
            and cached.get("validation", {}).get("errors") == []):
        return "reused", cached
    bundle = chunk_document(extracted, record, tokenizer)
    if bundle["status"] != "complete":
        return "failed", bundle
    bundle["output_sha256"] = _signature(bundle)
    _save(output_path, bundle)
    return "processed", bundle


def _stats(values: list[int]) -> dict:
    if not values:
        return {"samples": 0}
    ordered = sorted(values)
    return {"samples": len(values), "min": ordered[0], "mean": round(mean(values), 2), "median": median(values),
            "p95": ordered[ceil(len(values) * 0.95) - 1], "max": ordered[-1]}


def _relative_file(record) -> Path:
    parts = [record["study_id"], record["document_id"]]
    if any(not part or part in {".", ".."} or any(c in part for c in "/\\:") for part in parts):
        raise ValueError("Invalid study or document ID for an output filename")
    return Path(parts[0], f"{parts[1]}.json")


def _run(args, records, tokenizer):
    started = perf_counter()
    statuses, types, formats, errors, warnings = Counter(), Counter(), Counter(), Counter(), Counter()
    coverage = defaultdict(Counter)
    tokens, overlaps, oversized, documents = [], [], [], {}
    for record in records:
        document_id = record["document_id"]
        now = perf_counter()
        try:
            relative = _relative_file(record)
            output_path = args.output / relative
            if not output_path.resolve().is_relative_to(args.output.resolve()):
                raise ValueError("Output path escapes the chunk directory")
            status, bundle = _document(record, tokenizer, args.extracted / relative, output_path,
                                       validate_only=args.validate_only, overwrite=args.overwrite)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            status = "failed"
            bundle = {"chunks": [], "validation": {"errors": [{"code": "document_error", "message": str(error)}],
                                                    "warnings": [], "coverage": {}}}
        validation = bundle["validation"]
        statuses[status] += 1
        errors.update(error["code"] for error in validation["errors"])
        warnings.update(warning["code"] for warning in validation["warnings"])
        for label, values in validation["coverage"].items():
            coverage[label].update(values)
        oversized.extend({"document_id": document_id, **error} for error in validation["errors"]
                         if error["code"] == "oversized_table_row")
        chunks = bundle["chunks"] if status != "failed" else []
        for chunk in chunks:
            p = chunk["provenance"]
            types[p["content_type"]] += 1
            formats[record["format"]] += 1
            tokens.append(p["token_count"])
            if p.get("overlap_chars"):
                start = len(p["embedding_prefix"])
                overlaps.append(tokenizer.count(chunk["text"][start:start + p["overlap_chars"]]))
        documents[document_id] = {"status": status, "chunks": len(chunks), "validation": validation,
                                  "exclusions": bundle.get("exclusions", []),
                                  "elapsed_seconds": round(perf_counter() - now, 3)}
    return {"selected": len(records), "documents_by_status": {key: statuses[key] for key in
            ("processed", "reused", "validated", "failed")}, "total_chunks": len(tokens),
            "chunks_by_content_type": dict(types), "chunks_by_format": dict(formats),
            "token_counts": _stats(tokens), "overlap_tokens_for_overlapping_chunks": _stats(overlaps),
            "narrative_chunks_without_overlap": types["text"] - len(overlaps), "coverage": dict(coverage),
            "errors": dict(errors), "warnings": dict(warnings), "unverified_visuals": warnings["unverified_visual"],
            "skipped_visuals": sum(item["status"] == "skipped" for d in documents.values() for item in d["exclusions"]),
            "oversized_table_rows": oversized, "documents": documents, "elapsed_seconds": round(perf_counter() - started, 3)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/documents/manifest.json"))
    parser.add_argument("--extracted", type=Path, default=Path("data/extracted"))
    parser.add_argument("--output", type=Path, default=Path("data/chunks"))
    parser.add_argument("--id", action="append", help="Restrict to this document ID. Repeat to select multiple.")
    parser.add_argument("--format", action="append", choices=["pdf", "docx", "xlsx"])
    parser.add_argument("--target-tokens", type=int, default=ChunkingConfig.target_tokens)
    parser.add_argument("--max-tokens", type=int, default=ChunkingConfig.max_tokens)
    parser.add_argument("--overlap-tokens", type=int, default=ChunkingConfig.overlap_tokens)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true", help="Validate existing chunks and print a report without writes")
    mode.add_argument("--overwrite", action="store_true", help="Regenerate matching chunk files")
    args = parser.parse_args()
    output = args.output.resolve()
    if any(output.is_relative_to(source.resolve()) or source.resolve().is_relative_to(output)
           for source in (args.extracted, args.manifest.parent)):
        parser.error("Chunk output directory must be disjoint from extraction and manifest directories")
    try:
        config = ChunkingConfig(target_tokens=args.target_tokens, max_tokens=args.max_tokens, overlap_tokens=args.overlap_tokens)
        records = [record for record in _read(args.manifest)["documents"]
                   if (not args.id or record["document_id"] in args.id) and (not args.format or record["format"] in args.format)]
        ids = {record["document_id"] for record in records}
        if not records or set(args.id or []) - ids or len(ids) != len(records):
            raise ValueError("Selection is empty, contains duplicate manifest IDs, or includes unmatched document IDs")
        report = _run(args, records, ChunkTokenizer(config))
        if not args.validate_only:
            _save(output / "report.json", report)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Chunking failed: {error}\n")
    summary = report if args.validate_only else {key: value for key, value in report.items() if key != "documents"}
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    return int(bool(report["documents_by_status"]["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
