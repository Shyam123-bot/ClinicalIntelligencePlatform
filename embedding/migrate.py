"""Apply the dense cache migration to the database in DATABASE_URL."""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
import psycopg
from psycopg import sql


def migrate(connection: psycopg.Connection, *, schema: str = "embedding") -> None:
    statement = Path(__file__).with_name("001_cache.sql").read_text(encoding="utf-8")
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                           (f"clinical-intelligence:{schema}:dense_embeddings",))
        connection.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
        connection.execute(sql.SQL(statement).format(table=sql.Identifier(schema, "dense_embeddings")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    load_dotenv()
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        parser.error("Set DATABASE_URL to the existing PostgreSQL connection string")
    with psycopg.connect(dsn, autocommit=True) as connection:
        migrate(connection)
    print("PostgreSQL embedding cache is ready")


if __name__ == "__main__":
    main()
