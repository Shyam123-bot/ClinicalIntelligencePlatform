"""Initialize or check the Qdrant Cloud collection and audit candidate revisions."""

import argparse
import json

from dotenv import load_dotenv
import psycopg
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from .audit import audit_candidates
from .collection import check_health, ensure_collection, validate_collection
from .config import QdrantSettings
from .payload_indexes import ensure_payload_indexes, validate_payload_indexes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("init", "check", "audit"))
    args = parser.parse_args()
    try:
        if args.command == "audit":
            load_dotenv()
            output = audit_candidates()
        else:
            settings = QdrantSettings.from_dotenv()
            client = settings.client()
            try:
                output = check_health(client)
                operation = ensure_collection if args.command == "init" else validate_collection
                output["collection"] = operation(client)
                if args.command == "init":
                    output["payload_indexes"] = ensure_payload_indexes(client)
                else:
                    output["payload_indexes"] = {"fields": validate_payload_indexes(client)}
            finally:
                client.close()
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Indexing {args.command}: {error}\n")
    except (psycopg.Error, ResponseHandlingException, UnexpectedResponse) as error:
        # Database URLs and API keys are intentionally absent from CLI error output.
        parser.exit(1, f"Indexing {args.command}: {type(error).__name__} ({getattr(error, 'status_code', None) or getattr(error, 'sqlstate', None) or 'connection or service error'})\n")
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
