"""Read saved, validated chunk plans without an embedding worker."""

from collections.abc import Iterator
import json
from pathlib import Path

from .pipeline import input_fingerprint


def output_fingerprint(bundle: dict) -> str:
    return input_fingerprint({key: value for key, value in bundle.items() if key != "output_sha256"})


def _document_plan(path: Path, validated: dict) -> dict:
    bundle = json.loads(path.read_bytes())
    chunks = bundle["chunks"]
    document = bundle["document"]
    if (bundle["status"] != "complete" or bundle["validation"]["errors"]
            or document["document_id"] != path.stem or document["study_id"] != path.parent.name
            or len(chunks) != validated["chunks"] or bundle["output_sha256"] != output_fingerprint(bundle)):
        raise ValueError(f"Chunk file differs from its validated output: {path}")
    return bundle


def iter_validated_plans(root: Path, document_ids: set[str] | None = None) -> Iterator[dict]:
    """Retain the validation index and decode one selected document file at a time."""
    report = json.loads((root / "final-validation-report.json").read_bytes())
    pending = report["documents"]
    if (report["errors"] or not pending or len(pending) != report["selected"]
            or any(entry["status"] != "validated" or entry["validation"]["errors"] for entry in pending.values())):
        raise ValueError("A successful validation report is required")
    if document_ids is not None:
        if missing := document_ids - pending.keys():
            raise ValueError(f"Document absent from validation report: {min(missing)}")
        pending = {key: pending[key] for key in document_ids}
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            if document_ids is not None and path.stem not in document_ids:
                continue
            entry = pending.pop(path.stem, None)
            if entry is None:
                raise ValueError(f"Unexpected or duplicate document output: {path}")
            yield _document_plan(path, entry)
    if pending:
        raise ValueError(f"Missing {len(pending)} validated documents, including {next(iter(pending))}")
