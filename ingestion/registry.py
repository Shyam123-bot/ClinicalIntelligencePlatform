"""Reconcile authoritative manifest snapshots and claim individual extraction jobs."""

from datetime import date
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from uuid import uuid4

from psycopg.types.json import Jsonb


LOCK = 281864320  # Transaction advisory lock for this corpus registry.
SOURCE_FIELDS = ("document_id", "study_id", "family_id", "path", "kind", "format", "version",
                 "effective_date", "effective_until", "title", "access_scope", "scan", "visual_exhibit")


def migrate(conn):
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK,))
        conn.execute(Path(__file__).with_name("001_registry.sql").read_text(encoding="utf-8"))


def read_snapshot(root, families=None):
    records = json.loads((root / "manifest.json").read_bytes())["documents"]
    grouped, identifiers, revisions = {}, set(), set()
    for entry in records:
        key = entry["study_id"], entry["family_id"]
        if families is not None and key not in families:
            continue
        document = entry["document_id"]
        revision = entry["version"]
        path = PurePosixPath(entry["path"])
        fmt = entry["format"]
        if (any(not part or part in {".", ".."} or any(c in part for c in "/\\:") for part in (*key, document))
                or type(revision) is not int or revision < 1 or fmt not in {"pdf", "docx", "xlsx"}
                or path.suffix.lower() != f".{fmt}" or "\\" in entry["path"] or ".." in path.parts
                or path.is_absolute() or ":" in entry["path"]):
            raise ValueError(f"Invalid source record for {document!r}")
        if document in identifiers or (*key, revision) in revisions:
            raise ValueError(f"Duplicate document ID or family revision for {document}")
        identifiers.add(document)
        revisions.add((*key, revision))
        date.fromisoformat(entry["effective_date"])
        if entry.get("effective_until"):
            date.fromisoformat(entry["effective_until"])
        source = (root / path).resolve()
        if not source.is_relative_to(root):
            raise ValueError(f"Source path escapes the corpus for {document}")
        record = {field: entry[field] for field in SOURCE_FIELDS if field in entry}
        record["path"] = path.as_posix()
        record["sha256"] = sha256(source.read_bytes()).hexdigest()
        grouped.setdefault(key, []).append(record)
    if families is not None and (missing := families - grouped.keys()):
        raise ValueError(f"Selected families absent from manifest: {sorted(missing)}")
    return grouped


def reconcile(conn, root, families=None):
    """Stage every observed revision, choosing one desired head per family."""
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK,))
        grouped = read_snapshot(root.resolve(), families)
        heads = {(study, family): (desired, deleted) for study, family, desired, deleted in
                 conn.execute("SELECT study_id, family_id, desired_version_id, deleted_at FROM ingestion.documents")}
        changes, jobs = [], []
        for key, records in sorted(grouped.items()):
            previous, deleted = heads.get(key, (None, None))
            if key not in heads:
                conn.execute("INSERT INTO ingestion.documents (study_id, family_id) VALUES (%s, %s)", key)
            known = {fingerprint: (version_id, present) for fingerprint, version_id, present in conn.execute("""
                SELECT fingerprint, id, present FROM ingestion.versions WHERE study_id = %s AND family_id = %s
                """, key)}
            previous_ids = {version_id for version_id, present in known.values() if present}
            observed = set()
            for record in sorted(records, key=lambda item: (item["effective_date"], item["version"])):
                fingerprint = sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                if fingerprint in known:
                    desired = known[fingerprint][0]
                else:
                    desired, = conn.execute("""
                        INSERT INTO ingestion.versions
                            (study_id, family_id, document_id, source_path, sha256, revision, effective_date,
                             fingerprint, source_record)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id
                        """, (*key, record["document_id"], record["path"], record["sha256"], record["version"],
                              record["effective_date"], fingerprint, Jsonb(record))).fetchone()
                observed.add(desired)
                jobs.append(desired)
            if changed_ids := previous_ids ^ observed:
                conn.execute("UPDATE ingestion.versions SET present = id = ANY(%s) WHERE id = ANY(%s)",
                             (sorted(observed), sorted(changed_ids)))
            if key not in heads or deleted is not None:
                change = "new"
            elif desired != previous or observed != previous_ids:
                change = "modified"
            else:
                change = "unchanged"
            if change != "unchanged":
                conn.execute("""
                    UPDATE ingestion.documents SET desired_version_id = %s, deleted_at = NULL
                    WHERE study_id = %s AND family_id = %s
                    """, (desired, *key))
            changes.append((*key, change, desired))
        if families is None:
            for key, (_, deleted) in sorted(heads.items()):
                if key not in grouped and deleted is None:
                    conn.execute("""
                        UPDATE ingestion.versions SET present = false
                        WHERE study_id = %s AND family_id = %s AND present
                        """, key)
                    conn.execute("""
                        UPDATE ingestion.documents SET desired_version_id = NULL, active_version_id = NULL,
                            deleted_at = clock_timestamp() WHERE study_id = %s AND family_id = %s
                        """, key)
                    changes.append((*key, "deleted", None))
    return changes, jobs


def claim(conn, version_id, lease_seconds=1800):
    if lease_seconds <= 0:
        raise ValueError("Lease duration must be positive")
    token = uuid4()
    with conn.transaction():
        result = conn.execute("""
            UPDATE ingestion.versions v SET status = 'extracting', lease_token = %s,
                lease_until = clock_timestamp() + make_interval(secs => %s), bundle = NULL
            FROM ingestion.documents d
            WHERE v.id = %s AND v.present AND (v.study_id, v.family_id) = (d.study_id, d.family_id)
                AND d.deleted_at IS NULL
                AND (v.status IN ('pending', 'failed') OR (v.status = 'extracting' AND v.lease_until <= clock_timestamp()))
            RETURNING v.source_record
            """, (token, lease_seconds, version_id)).fetchone()
    return (token, result[0]) if result else None


def finish(conn, version_id, token, bundle):
    status = {"complete": "extracted", "partial": "partial", "failed": "failed"}[bundle["status"]]
    with conn.transaction():
        result = conn.execute("""
            UPDATE ingestion.versions SET status = %s,
                bundle = %s::jsonb, lease_token = NULL, lease_until = NULL
            WHERE id = %s AND lease_token = %s AND lease_until > clock_timestamp()
            """, (status, json.dumps(bundle, ensure_ascii=False, allow_nan=False, default=str), version_id, token))
    return result.rowcount == 1
