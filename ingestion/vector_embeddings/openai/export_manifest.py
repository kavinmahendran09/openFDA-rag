"""
Export Qdrant payload manifest for all label_chunks (join metadata from drug_labels).

Output: data/processed/openai_embedding_manifest.jsonl
Does not call OpenAI — run embed_sync.py after this (or use existing input JSONL).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg
from dotenv import load_dotenv

from openai_common import EMBEDDING_MANIFEST_FILE, ROOT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("export-manifest")

TEXT_PREVIEW_LEN = 300
READ_PAGE_SIZE = 2000
NULL_UUID = "00000000-0000-0000-0000-000000000000"

FETCH_CHUNKS_SQL = """
SELECT
    c.id,
    c.label_id,
    c.section_name,
    c.chunk_index,
    c.chunk_count,
    c.content,
    c.char_start,
    c.char_end,
    dl.set_id,
    dl.generic_name_norm,
    dl.generic_name,
    dl.brand_name,
    dl.manufacturer_name,
    dl.effective_time,
    dl.has_boxed_warning
FROM label_chunks c
INNER JOIN drug_labels dl ON dl.id = c.label_id
WHERE c.id > %(last_id)s::uuid
ORDER BY c.id
LIMIT %(page_size)s
"""


def get_connection() -> psycopg.Connection:
    load_dotenv(ROOT / ".env")
    if url := os.getenv("DATABASE_URL"):
        return psycopg.connect(url)
    return psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname=os.getenv("POSTGRES_DB", "openfda_rag"),
        user=os.getenv("POSTGRES_USER", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD", ""),
    )


def manifest_line(row: dict[str, Any], custom_id: str) -> dict[str, Any]:
    content = row["content"] or ""
    effective = row["effective_time"]
    return {
        "custom_id": custom_id,
        "chunk_id": str(row["id"]),
        "label_id": row["label_id"],
        "set_id": row["set_id"],
        "generic_name_norm": row["generic_name_norm"],
        "generic_name": row["generic_name"],
        "brand_name": row["brand_name"],
        "manufacturer_name": row["manufacturer_name"],
        "section_name": row["section_name"],
        "chunk_index": row["chunk_index"],
        "chunk_count": row["chunk_count"],
        "char_start": row["char_start"],
        "char_end": row["char_end"],
        "effective_time": effective.isoformat() if effective else None,
        "has_boxed_warning": row["has_boxed_warning"],
        "text_preview": content[:TEXT_PREVIEW_LEN],
    }


def export(manifest_path: os.PathLike[str], limit: int | None) -> None:
    start = datetime.now()
    manifest_path = os.fspath(manifest_path)
    os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)

    lines_written = 0
    last_id = NULL_UUID

    log.info("=" * 60)
    log.info("  Export embedding manifest (Qdrant payloads)")
    log.info("=" * 60)
    log.info(f"  Output             : {manifest_path}")
    log.info("=" * 60)

    with get_connection() as conn, open(manifest_path, "w", encoding="utf-8") as manifest_f:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM label_chunks")
            total = cur.fetchone()[0]
        log.info(f"  Chunks total       : {total:,}")

        while True:
            if limit is not None and lines_written >= limit:
                break
            page_size = READ_PAGE_SIZE
            if limit is not None:
                page_size = min(page_size, limit - lines_written)

            with conn.cursor() as cur:
                cur.execute(
                    FETCH_CHUNKS_SQL,
                    {"last_id": last_id, "page_size": page_size},
                )
                rows = cur.fetchall()
                colnames = [d.name for d in cur.description]

            if not rows:
                break

            for row in rows:
                if limit is not None and lines_written >= limit:
                    break
                rec = dict(zip(colnames, row))
                custom_id = str(rec["id"])
                manifest_f.write(
                    json.dumps(manifest_line(rec, custom_id), ensure_ascii=False) + "\n"
                )
                lines_written += 1
                last_id = custom_id
                if lines_written % 50_000 == 0:
                    log.info(f"  Wrote {lines_written:,} lines ...")

    elapsed = (datetime.now() - start).total_seconds()
    log.info("")
    log.info("=" * 60)
    log.info(f"  Manifest lines     : {lines_written:,}")
    log.info(f"  Elapsed            : {elapsed:.0f}s")
    log.info("  Next: python ingestion/vector_embeddings/openai/embed_sync.py")
    log.info("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Qdrant manifest for label_chunks")
    parser.add_argument("--manifest", default=str(EMBEDDING_MANIFEST_FILE))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    export(args.manifest, args.limit)


if __name__ == "__main__":
    main()
