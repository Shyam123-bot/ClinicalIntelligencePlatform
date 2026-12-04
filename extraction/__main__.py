"""Run extraction from the corpus manifest and write one JSON file per document."""

import argparse
from collections import Counter
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
from time import perf_counter
from urllib.parse import urlsplit

from dotenv import load_dotenv

from .office import spreadsheet, word
from .pdf import Pdf
from .vision import GEMINI_MODEL, GEMINI_URL, Vision


LOG = logging.getLogger("extraction")


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(obj, file, ensure_ascii=False, allow_nan=False, default=str, separators=(",", ":"))
            file.write("\n")
            file.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def checked_source(root, record):
    path = root / record["path"]
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Source path is outside the corpus")
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("Source SHA-256 differs from the manifest")
    return path


def extract(root, record, pdf):
    issues, items = [], []
    start = perf_counter()
    try:
        path = checked_source(root, record)
        readers = {"pdf": lambda: pdf.extract(path, record, issues),
                   "docx": lambda: word(path, issues), "xlsx": lambda: spreadsheet(path)}
        items.extend(readers[record["format"]]())
        if not items:
            issues.append({"stage": "read", "message": "No elements were extracted."})
    except Exception as error:
        LOG.exception("Could not extract %s", record["document_id"])
        issues.append({"stage": "read", "message": str(error)})
    for index, element in enumerate(items, 1):
        element["order"] = index
        element.setdefault("section", None)
        if element["content_type"] in {"table", "footnote", "image", "diagram", "chart", "scanned_page"}:
            element["context"] = {"previous": index-1 if index>1 else None,
                                  "next": index+1 if index<len(items) else None}
    pending = sum(item.get("visual", {}).get("status") == "pending" for item in items)
    status = "failed" if not items else "partial" if issues or pending else "complete"
    return {"schema_version": 1, "document_id": record["document_id"], "study_id": record["study_id"],
            "document_type": record["kind"], "version": record["version"], "effective_date": record["effective_date"],
            "title": record.get("title"), "access_scope": record.get("access_scope"),
            "source": {"path": record["path"], "format": record["format"], "sha256": record["sha256"]},
            "status": status, "elapsed_seconds": round(perf_counter()-start, 3),
            "pending_visuals": pending, "issues": issues, "elements": items}


def main():
    load_dotenv(".env")
    gemini_key = os.getenv("GEMINI_API_KEY")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/documents"))
    parser.add_argument("--output", type=Path, default=Path("data/extracted"))
    parser.add_argument("--id", action="append", help="Select a document ID. Repeat for multiple IDs.")
    parser.add_argument("--format", action="append", choices=("pdf", "docx", "xlsx"))
    parser.add_argument("--vlm-model", default=os.getenv("EXTRACTION_VLM_MODEL"))
    parser.add_argument("--vlm-url", default=os.getenv("EXTRACTION_VLM_URL"))
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--report-name", default="report.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not args.native_only and not args.vlm_url and gemini_key:
        args.vlm_url = GEMINI_URL
    gemini = bool(args.vlm_url and urlsplit(args.vlm_url).hostname == urlsplit(GEMINI_URL).hostname)
    if gemini and not args.vlm_model:
        args.vlm_model = GEMINI_MODEL
    if args.native_only:
        args.vlm_model = args.vlm_url = None
    if args.threads < 1 or bool(args.vlm_url) != bool(args.vlm_model):
        parser.error("Threads must be positive. Set both the VLM model and endpoint, or use --native-only.")
    if gemini and not args.native_only and (not gemini_key or urlsplit(args.vlm_url).scheme != "https"):
        parser.error("Gemini needs an HTTPS endpoint and GEMINI_API_KEY in .env.")
    if args.output.resolve().is_relative_to(args.corpus.resolve()):
        parser.error("Output must be outside the source corpus.")
    if Path(args.report_name).name != args.report_name or not args.report_name.endswith(".json"):
        parser.error("The report name must be a JSON filename.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("docling").setLevel(logging.WARNING)
    manifest = json.loads((args.corpus / "manifest.json").read_bytes())
    records = [r for r in manifest["documents"] if (not args.id or r["document_id"] in args.id)
               and (not args.format or r["format"] in args.format)]
    missing = set(args.id or []) - {r["document_id"] for r in records}
    if missing or not records:
        parser.error(f"Selection matched no document for: {', '.join(sorted(missing)) or 'selected format'}")
    token = gemini_key if gemini else os.getenv("EXTRACTION_VLM_API_KEY")
    pdf = Pdf(Vision(args.vlm_model, args.vlm_url, token), args.threads)
    config = {"model": args.vlm_model,
              "endpoint_hash": hashlib.sha256(args.vlm_url.encode()).hexdigest() if args.vlm_url else None}
    counts, types, visuals = Counter(), Counter(), Counter()
    results = {}
    started = perf_counter()
    for record in records:
        doc_id = record["document_id"]
        output = args.output / record["study_id"] / f"{doc_id}.json"
        try:
            bundle = {} if args.overwrite or not output.exists() else json.loads(output.read_bytes())
            if not isinstance(bundle, dict):
                raise ValueError("Expected a document JSON object")
        except (OSError, ValueError):
            LOG.warning("Rebuilding invalid output for %s", doc_id)
            bundle = {}
        expected_config = config if record["format"] == "pdf" else None
        matches = bundle.get("schema_version") == 1 and bundle.get("source", {}).get("sha256") == record["sha256"]
        reusable = matches and bundle.get("elements") and not any(
            issue.get("stage") in ("docling", "read") for issue in bundle["issues"])
        if reusable and bundle["status"] == "complete":
            counts["reused"] += 1
        elif reusable and record["format"] == "pdf" and args.vlm_model and not pdf.vision.blocked:
            LOG.info("Enriching previously extracted visual locations for %s", doc_id)
            started_pdf = perf_counter()
            try:
                path = checked_source(args.corpus, record)
            except (OSError, ValueError):
                bundle = extract(args.corpus, record, pdf)
                bundle["vision"] = expected_config
            else:
                try:
                    pdf.enrich(path, bundle, expected_config, record)
                except Exception as error:
                    LOG.exception("Could not enrich %s", doc_id)
                    bundle["status"] = "partial"
                    bundle["issues"].append({"stage": "vlm", "message": str(error)})
                bundle["elapsed_seconds"] = round(bundle["elapsed_seconds"]+perf_counter()-started_pdf, 3)
            save(output, bundle)
        elif not reusable:
            LOG.info("Extracting %s", doc_id)
            bundle = extract(args.corpus, record, pdf)
            bundle["vision"] = expected_config
            save(output, bundle)
        counts[bundle["status"]] += 1
        types.update(item["content_type"] for item in bundle["elements"])
        visuals.update(item["visual"]["status"] for item in bundle["elements"] if "visual" in item)
        results[doc_id] = {k: bundle[k] for k in ("status", "issues", "elapsed_seconds", "pending_visuals")}
        LOG.log(logging.INFO if bundle["status"] == "complete" else logging.WARNING,
                "%s %s, %d elements, %.2fs, %d issues, %d visual regions pending",
                doc_id, bundle["status"], len(bundle["elements"]), bundle["elapsed_seconds"],
                len(bundle["issues"]), bundle["pending_visuals"])
        if len(results) == 1 or len(results) % 10 == 0:
            save(args.output / args.report_name, {"selected": len(records), "processed": len(results),
                 "counts": counts, "element_types": types, "visual_status": visuals,
                 "wall_seconds": round(perf_counter()-started, 3), "documents": results})
    save(args.output / args.report_name, {"selected": len(records), "counts": counts, "element_types": types,
         "processed": len(results), "visual_status": visuals, "vision_blocked": pdf.vision.blocked,
         "wall_seconds": round(perf_counter()-started, 3), "documents": results})
    return 2 if counts["partial"] or counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
