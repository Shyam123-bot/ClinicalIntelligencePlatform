"""Stage unified extraction JSON without changing the existing output cache."""

import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from extraction.__main__ import extract
from extraction.pdf import Pdf
from extraction.vision import Vision

from .registry import claim, finish


def cached_bundle(cache, record):
    # Legacy PDF bundles do not identify the manifest's scan and visual routing settings.
    if record["format"] == "pdf":
        return None
    path = cache / record["study_id"] / f"{record['document_id']}.json"
    try:
        bundle = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    expected = {field: record[field] for field in ("document_id", "study_id", "version", "effective_date")}
    expected.update(schema_version=1, document_type=record["kind"], title=record.get("title"),
                    access_scope=record.get("access_scope"), status="complete", issues=[], pending_visuals=0,
                    source={field: record[field] for field in ("path", "format", "sha256")})
    if (isinstance(bundle, dict) and all(bundle.get(field) == value for field, value in expected.items())
            and isinstance(bundle.get("elements"), list) and bundle["elements"]):
        return bundle


def process(conn, root, cache, version_ids):
    pdf = Pdf(Vision(), threads=4)  # Preserve native PDF extraction and disable external vision.
    for version_id in version_ids:
        job = claim(conn, version_id)
        if job is None:
            row = conn.execute("SELECT status FROM ingestion.versions WHERE id = %s AND present",
                               (version_id,)).fetchone()
            if row and row[0] != "extracted":
                yield version_id, row[0]
            continue
        token, record = job
        bundle = cached_bundle(cache, record)
        if bundle is None:
            try:
                with TemporaryDirectory() as directory:
                    staging = Path(directory)
                    source = (root / record["path"]).resolve()
                    if not source.is_relative_to(root.resolve()):
                        raise ValueError("Source path escapes the corpus")
                    target = staging / record["path"]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    copyfile(source, target)
                    bundle = extract(staging, record, pdf)
            except (OSError, ValueError) as error:
                bundle = {"status": "failed", "issues": [{"stage": "snapshot", "message": str(error)}]}
        saved = finish(conn, version_id, token, bundle)
        yield version_id, bundle["status"] if saved else "lease_lost"
