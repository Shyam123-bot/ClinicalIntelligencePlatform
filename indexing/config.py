"""Read shared Qdrant Cloud connection settings from the local .env."""

from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values
from qdrant_client import QdrantClient


ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


@dataclass(frozen=True)
class QdrantSettings:
    url: str
    api_key: str = field(repr=False)

    @classmethod
    def from_dotenv(cls) -> "QdrantSettings":
        values = dotenv_values(ENV_FILE, interpolate=False)
        required = ("QDRANT_URL", "QDRANT_API_KEY")
        url, api_key = ((values.get(name) or "").strip() for name in required)
        missing = [name for name, value in zip(required, (url, api_key)) if not value]
        if missing:
            raise ValueError(f"Set {', '.join(missing)} in your local .env")
        invalid = "QDRANT_URL must be the HTTPS cluster endpoint without inline credentials, query, or fragment"
        try:
            parsed = urlsplit(url)
            port = parsed.port
        except ValueError:
            raise ValueError(invalid) from None
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
                or parsed.query or parsed.fragment or port == 0):
            raise ValueError(invalid)
        return cls(url.rstrip("/"), api_key)

    def client(self, *, timeout: int = 15) -> QdrantClient:
        return QdrantClient(url=self.url, api_key=self.api_key, timeout=timeout)
