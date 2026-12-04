"""Initialize the PostgreSQL registry or reconcile a manifest snapshot."""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
import psycopg

from .registry import migrate, reconcile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Apply the registry schema migration")
    scan = commands.add_parser("scan", help="Reconcile a source inventory")
    scope = scan.add_mutually_exclusive_group(required=True)
    scope.add_argument("--snapshot", action="store_true", help="Treat the entire manifest as authoritative for deletion")
    scope.add_argument("--family", action="append", metavar="STUDY/FAMILY", help="Select a family without detecting deletions")
    scan.add_argument("--corpus", type=Path, default=Path("data/documents"))
    scan.add_argument("--cache", type=Path, default=Path("data/extracted"))
    scan.add_argument("--process", action="store_true", help="Stage extraction for pending jobs without external vision")
    args = parser.parse_args()
    load_dotenv()
    if not (dsn := os.getenv("DATABASE_URL")):
        parser.error("Set DATABASE_URL to the target PostgreSQL connection string")
    families = None
    if args.command == "scan" and args.family:
        families = {tuple(value.split("/")) for value in args.family}
        if any(len(parts) != 2 or not all(parts) for parts in families):
            parser.error("Each --family value must be STUDY/FAMILY")
    try:
        with psycopg.connect(dsn, autocommit=True) as conn:
            if args.command == "init":
                migrate(conn)
                print("Document registry ready")
                return 0
            changes, jobs = reconcile(conn, args.corpus, families)
            for study, family, change, version_id in changes:
                print(f"{change:<9} {study}/{family}  desired={version_id}")
            incomplete = False
            if args.process:
                from .processing import process

                for version_id, status in process(conn, args.corpus, args.cache, jobs):
                    print(f"{status:<10} registry version {version_id}")
                    incomplete |= status != "complete"
            return int(incomplete)
    except (OSError, KeyError, TypeError, ValueError, psycopg.Error) as error:
        parser.exit(2, f"Ingestion failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
