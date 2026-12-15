"""Initialize or run scoped incremental embedding jobs using DATABASE_URL."""

import argparse
from functools import cached_property
import json
import os
from pathlib import Path

from dotenv import load_dotenv
import psycopg

from chunking.__main__ import _signature
from chunking.config import ChunkingConfig
from chunking.pipeline import input_fingerprint
from chunking.schema import DocumentMetadata
from chunking.tokenizer import ChunkTokenizer
from ingestion import registry

from .batch import iter_validated_plans
from .config import EmbeddingConfig
from .incremental import migrate_jobs, process_family, process_saved_plan
from .migrate import migrate
from .model import DenseEmbedder, resolve_device


class Worker:
    def __init__(self, config):
        self.config = config
        self.device = resolve_device(config.device)

    @cached_property
    def model(self):
        return DenseEmbedder(self.config)

    def encode(self, texts, *, batch_size):
        return self.model.encode(texts, batch_size=batch_size)


def reuse_saved_extraction(conn, study, family, extracted_root: Path, chunks_root: Path) -> None:
    row = conn.execute("""
        SELECT v.id, v.fingerprint, v.source_record FROM ingestion.versions v
        JOIN ingestion.documents d ON d.desired_version_id=v.id
        WHERE d.study_id=%s AND d.family_id=%s AND d.deleted_at IS NULL AND v.present
          AND v.status IN ('pending', 'failed')
        """, (study, family)).fetchone()
    if row is None:
        return
    version_id, fingerprint, record = row
    relative = Path(study, record["document_id"] + ".json")
    try:
        plan = json.loads((chunks_root / relative).read_bytes())
        bundle = json.loads((extracted_root / relative).read_bytes())
    except FileNotFoundError:
        return
    if (plan["document"]["revision_fingerprint"] != fingerprint or plan.get("status") != "complete"
            or plan["validation"]["errors"] or plan.get("output_sha256") != _signature(plan)
            or plan.get("input_sha256") != input_fingerprint(bundle) or bundle.get("status") != "complete"
            or bundle.get("issues") or bundle.get("pending_visuals")):
        return
    DocumentMetadata.from_extraction(bundle, record, revision_fingerprint=fingerprint)
    with conn.transaction():
        current = conn.execute("""
            SELECT 1 FROM ingestion.documents
            WHERE study_id=%s AND family_id=%s AND desired_version_id=%s AND deleted_at IS NULL FOR UPDATE
            """, (study, family, version_id)).fetchone()
        if current and (claim := registry.claim(conn, version_id)):
            registry.finish(conn, version_id, claim[0], bundle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Apply registry, cache, and revision migrations")
    run = commands.add_parser("run", help="Process explicitly selected families")
    run.add_argument("--family", action="append", required=True, metavar="STUDY/FAMILY")
    run.add_argument("--device", default="cuda")
    run.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    run.add_argument("--reuse-saved", action="store_true", help="Stage matching previously validated extraction")
    run.add_argument("--extracted", type=Path, default=Path("data/extracted"))
    run.add_argument("--chunks", type=Path, default=Path("data/chunks"))
    corpus = commands.add_parser("corpus", help="Embed previously validated chunk files, including historical versions")
    corpus.add_argument("--chunks", type=Path, default=Path("data/chunks"))
    corpus.add_argument("--document", action="append", help="Limit to selected document IDs")
    corpus.add_argument("--device", default="cuda")
    corpus.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    args = parser.parse_args()
    load_dotenv()
    if not (dsn := os.getenv("DATABASE_URL")):
        parser.error("Set DATABASE_URL to the target PostgreSQL connection string")
    with psycopg.connect(dsn, autocommit=True) as connection:
        if args.command == "init":
            registry.migrate(connection)
            migrate(connection)
            migrate_jobs(connection)
            print("Embedding revision staging is ready")
            return 0
        embedder = Worker(EmbeddingConfig(device=args.device, precision=args.precision))
        if args.command == "corpus":
            failed = False
            for plan in iter_validated_plans(args.chunks, set(args.document) if args.document else None):
                result = process_saved_plan(connection, plan, embedder)
                failed |= result["status"] not in {"ready", "unchanged"}
                print(json.dumps({"document_id": plan["document"]["document_id"], **result}), flush=True)
            return int(failed)
        families = list(dict.fromkeys(tuple(value.split("/")) for value in args.family))
        if any(len(parts) != 2 or not all(parts) for parts in families):
            parser.error("Each --family must be STUDY/FAMILY")
        tokenizer = ChunkTokenizer(ChunkingConfig())
        results = {}
        for study, family in families:
            if args.reuse_saved:
                reuse_saved_extraction(connection, study, family, args.extracted, args.chunks)
            results[f"{study}/{family}"] = process_family(connection, study, family, tokenizer, embedder)
        print(json.dumps(results, indent=2))
        return int(any(result["status"] not in {"ready", "unchanged", "deleted"} for result in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
