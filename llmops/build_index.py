"""Build the RAG index: docs/*.txt -> paragraph chunks -> nomic-embed-text (768-d) -> pgvector.

Usage (from project root):
    python -m llmops.build_index
"""

from pathlib import Path

from llmops.db import connect, to_pgvector
from llmops.providers import EMBED_DIM, EMBED_ID, EMBED_MODEL, embed

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id          SERIAL PRIMARY KEY,
    source      TEXT        NOT NULL,
    chunk_index INT         NOT NULL,
    content     TEXT        NOT NULL,
    embedding   vector({EMBED_DIM}) NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (source, chunk_index)
);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE TABLE IF NOT EXISTS index_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def chunk_paragraphs(text: str) -> list[str]:
    """Split on blank lines; collapse internal whitespace."""
    return [" ".join(p.split()) for p in text.split("\n\n") if p.strip()]


def load_chunks() -> list[tuple[str, int, str]]:
    rows = []
    for path in sorted(DOCS_DIR.glob("*.txt")):
        for i, para in enumerate(chunk_paragraphs(path.read_text(encoding="utf-8"))):
            rows.append((path.name, i, para))
    return rows


def rebuild_index() -> dict:
    """Re-embed every doc and replace the contents of `chunks`. Returns a summary (used by POST /reindex)."""
    rows = load_chunks()
    if not rows:
        raise RuntimeError(f"No .txt files found in {DOCS_DIR}")
    vectors = embed([content for _, _, content in rows], kind="document")

    conn = connect()
    try:
        cur = conn.cursor()
        for stmt in filter(str.strip, SCHEMA.split(";")):
            cur.execute(stmt)
        cur.execute("TRUNCATE chunks RESTART IDENTITY")  # full rebuild = idempotent
        cur.executemany(
            "INSERT INTO chunks (source, chunk_index, content, embedding) VALUES (%s, %s, %s, %s::vector)",
            [(s, i, c, to_pgvector(v)) for (s, i, c), v in zip(rows, vectors)],
        )
        # Remember which embedding model built the index: queries must use the same one
        cur.execute(
            "INSERT INTO index_meta (key, value) VALUES ('embed_id', %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
            (EMBED_ID,),
        )
        conn.commit()
        cur.execute("SELECT source, count(*) FROM chunks GROUP BY source ORDER BY source")
        per_file = {source: n for source, n in cur.fetchall()}
        cur.execute("SELECT max(vector_dims(embedding)) FROM chunks")
        dims = cur.fetchone()[0]
    finally:
        conn.close()
    return {"chunks": sum(per_file.values()), "files": per_file, "dims": dims, "embed_model": EMBED_MODEL, "embed_id": EMBED_ID}


def main() -> None:
    print(f"Embedding docs from {DOCS_DIR} with {EMBED_ID} ...")
    result = rebuild_index()
    for source, n in result["files"].items():
        print(f"  {source:<20} {n} chunks")
    print(f"Indexed {result['chunks']} chunks, {result['dims']}-dim vectors, into table 'chunks'.")


if __name__ == "__main__":
    main()
