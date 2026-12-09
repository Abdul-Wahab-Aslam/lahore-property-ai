"""PostgreSQL connection helper (pure-Python pg8000 driver).

pg8000 is used instead of psycopg because it needs no native DLL
(psycopg's binary build is blocked by Windows Application Control on the dev machine).

Config, in order of precedence:
  1. DATABASE_URL   e.g. postgresql://user:pass@postgres:5432/property_rag  (set in docker-compose)
  2. POSTGRES_HOST / POSTGRES_PORT / POSTGRES_USER / POSTGRES_PASSWORD / POSTGRES_DB  (from .env)

Cloud databases (Neon, Supabase, ...) need TLS: add ?sslmode=require to DATABASE_URL.
The certificate is then verified against the system CA store (stricter than libpq's "require").
"""

import os
import ssl
from urllib.parse import parse_qs, unquote, urlparse

import pg8000.dbapi
from dotenv import load_dotenv

load_dotenv()

CONNECT_TIMEOUT_S = int(os.getenv("DB_CONNECT_TIMEOUT", "10"))


def connect() -> pg8000.dbapi.Connection:
    url = os.getenv("DATABASE_URL")
    if url:
        u = urlparse(url)
        sslmode = parse_qs(u.query).get("sslmode", ["disable"])[0]
        ssl_context = ssl.create_default_context() if sslmode in ("require", "verify-ca", "verify-full") else None
        return pg8000.dbapi.connect(
            host=u.hostname,
            port=u.port or 5432,
            user=unquote(u.username or ""),
            password=unquote(u.password or ""),
            database=u.path.lstrip("/"),
            timeout=CONNECT_TIMEOUT_S,
            ssl_context=ssl_context,
        )
    return pg8000.dbapi.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        user=os.getenv("POSTGRES_USER", "llmops"),
        password=os.getenv("POSTGRES_PASSWORD", ""),
        database=os.getenv("POSTGRES_DB", "property_rag"),
        timeout=CONNECT_TIMEOUT_S,
    )


def to_pgvector(vec: list[float]) -> str:
    """Format a Python list as a pgvector literal: '[0.1,0.2,...]' (cast with ::vector in SQL)."""
    return "[" + ",".join(f"{x:.7g}" for x in vec) + "]"
