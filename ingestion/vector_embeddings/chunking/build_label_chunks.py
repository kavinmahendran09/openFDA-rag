"""
Build label_chunks from label_sections for embedding_sections whitelist.

Chunking (profiled on label_sections char_count distribution):
  MAX_CHUNK_CHARS = 6000   (~1,500 tokens)
  OVERLAP_CHARS   = 400    (~100 tokens)
  MIN_CHUNK_CHARS = 200    (merge tiny tail into previous chunk)

If len(content) <= MAX_CHUNK_CHARS → one chunk (full section).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime
from typing import Any

from dotenv import load_dotenv
import psycopg

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("build-label-chunks")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Locked constants — see db/qdrant_schema.json chunking_defaults
MAX_CHUNK_CHARS = 6000
OVERLAP_CHARS = 400
MIN_CHUNK_CHARS = 200

FETCH_SECTIONS_PAGE_SQL = """
SELECT ls.label_id, ls.section_name, ls.content
FROM label_sections ls
INNER JOIN embedding_sections es ON es.section_name = ls.section_name
WHERE NOT EXISTS (
    SELECT 1
    FROM label_chunks c
    WHERE c.label_id = ls.label_id
      AND c.section_name = ls.section_name
)
AND (ls.label_id, ls.section_name) > (%(last_label_id)s, %(last_section_name)s)
ORDER BY ls.label_id, ls.section_name
LIMIT %(page_size)s
"""

# Page size for DB reads (separate from insert batch_size)
READ_PAGE_SIZE = 500

INSERT_CHUNK_SQL = """
INSERT INTO label_chunks (
    label_id, section_name, chunk_index, chunk_count,
    content, char_start, char_end, embedding_status
) VALUES (
    %(label_id)s, %(section_name)s, %(chunk_index)s, %(chunk_count)s,
    %(content)s, %(char_start)s, %(char_end)s, 'pending'
)
"""


def get_connection() -> psycopg.Connection:
    load_dotenv(os.path.join(ROOT, ".env"))
    if url := os.getenv("DATABASE_URL"):
        return psycopg.connect(url)
    return psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname=os.getenv("POSTGRES_DB", "openfda_rag"),
        user=os.getenv("POSTGRES_USER", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD", ""),
    )


def chunk_text(text: str) -> list[tuple[str, int, int]]:
    """Return list of (content, char_start, char_end) slices."""
    text = text.strip()
    if not text:
        return []

    n = len(text)
    if n <= MAX_CHUNK_CHARS:
        return [(text, 0, n)]

    chunks: list[tuple[str, int, int]] = []
    start = 0
    step = MAX_CHUNK_CHARS - OVERLAP_CHARS

    while start < n:
        end = min(start + MAX_CHUNK_CHARS, n)
        chunks.append((text[start:end], start, end))
        if end >= n:
            break
        start += step

    if len(chunks) >= 2 and len(chunks[-1][0]) < MIN_CHUNK_CHARS:
        prev_start = chunks[-2][1]
        last_end = chunks[-1][2]
        merged = text[prev_start:last_end]
        chunks = chunks[:-2] + [(merged, prev_start, last_end)]

    return chunks


def insert_chunk_batch(conn: psycopg.Connection, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with conn.cursor() as cur:
        cur.executemany(INSERT_CHUNK_SQL, rows)
    conn.commit()


def rebuild_chunks_table(conn: psycopg.Connection) -> None:
    log.warning("Rebuilding label_chunks: truncating table and resetting is_embedded flags ...")
    with conn.cursor() as cur:
        cur.execute("TRUNCATE label_chunks")
        cur.execute(
            """
            UPDATE label_sections ls
            SET is_embedded = false
            WHERE section_name IN (SELECT section_name FROM embedding_sections)
            """
        )
    conn.commit()


def build(batch_size: int, rebuild: bool, limit: int | None) -> None:
    start = datetime.now()

    with get_connection() as conn:
        if rebuild:
            rebuild_chunks_table(conn)

        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM embedding_sections")
            n_sections = cur.fetchone()[0]
            cur.execute(
                """
                SELECT COUNT(*)
                FROM label_sections ls
                INNER JOIN embedding_sections es ON es.section_name = ls.section_name
                """
            )
            total_candidate = cur.fetchone()[0]

        log.info("=" * 60)
        log.info("  Build label_chunks")
        log.info("=" * 60)
        log.info(f"  Embedding sections : {n_sections}")
        log.info(f"  Section rows       : {total_candidate:,}")
        log.info(f"  MAX_CHUNK_CHARS    : {MAX_CHUNK_CHARS:,}")
        log.info(f"  OVERLAP_CHARS      : {OVERLAP_CHARS:,}")
        log.info(f"  MIN_CHUNK_CHARS    : {MIN_CHUNK_CHARS:,}")
        log.info(f"  Batch size         : {batch_size}")
        log.info("=" * 60)

        pending_batch: list[dict[str, Any]] = []
        sections_processed = 0
        chunks_created = 0
        skipped_empty = 0
        last_label_id = ""
        last_section_name = ""

        def process_section(label_id: str, section_name: str, content: str) -> None:
            nonlocal sections_processed, chunks_created, skipped_empty, pending_batch

            sections_processed += 1
            slices = chunk_text(content or "")
            if not slices:
                skipped_empty += 1
                return

            chunk_count = len(slices)
            for chunk_index, (chunk_content, char_start, char_end) in enumerate(slices):
                pending_batch.append(
                    {
                        "label_id": label_id,
                        "section_name": section_name,
                        "chunk_index": chunk_index,
                        "chunk_count": chunk_count,
                        "content": chunk_content,
                        "char_start": char_start,
                        "char_end": char_end,
                    }
                )

            if len(pending_batch) >= batch_size:
                insert_chunk_batch(conn, pending_batch)
                chunks_created += len(pending_batch)
                pending_batch.clear()

            if sections_processed % 1000 == 0:
                elapsed = (datetime.now() - start).seconds
                log.info(
                    f"  Progress: {sections_processed:,} sections  |  "
                    f"{chunks_created:,} chunks committed  |  {elapsed}s"
                )

        # Named server cursors break after conn.commit() mid-loop; use keyset pages instead.
        if limit is not None:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT ls.label_id, ls.section_name, ls.content
                    FROM label_sections ls
                    INNER JOIN embedding_sections es ON es.section_name = ls.section_name
                    WHERE NOT EXISTS (
                        SELECT 1 FROM label_chunks c
                        WHERE c.label_id = ls.label_id
                          AND c.section_name = ls.section_name
                    )
                    ORDER BY ls.label_id, ls.section_name
                    LIMIT %s
                    """,
                    (int(limit),),
                )
                for label_id, section_name, content in cur.fetchall():
                    process_section(label_id, section_name, content)
        else:
            while True:
                with conn.cursor() as cur:
                    cur.execute(
                        FETCH_SECTIONS_PAGE_SQL,
                        {
                            "last_label_id": last_label_id,
                            "last_section_name": last_section_name,
                            "page_size": READ_PAGE_SIZE,
                        },
                    )
                    page = cur.fetchall()

                if not page:
                    break

                for label_id, section_name, content in page:
                    process_section(label_id, section_name, content)

                last_label_id, last_section_name = page[-1][0], page[-1][1]

        if pending_batch:
            insert_chunk_batch(conn, pending_batch)
            chunks_created += len(pending_batch)

        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM label_chunks")
            total_chunks = cur.fetchone()[0]
            cur.execute(
                """
                SELECT
                    ROUND(AVG(chunk_count)::numeric, 2) AS avg_chunks_per_section,
                    MAX(chunk_count) AS max_chunks_per_section
                FROM (
                    SELECT label_id, section_name, MAX(chunk_count) AS chunk_count
                    FROM label_chunks
                    GROUP BY label_id, section_name
                ) t
                """
            )
            avg_c, max_c = cur.fetchone()

        elapsed = (datetime.now() - start).seconds
        log.info("")
        log.info("=" * 60)
        log.info("  Build complete")
        log.info("=" * 60)
        log.info(f"  Sections processed : {sections_processed:,}")
        log.info(f"  Chunks inserted    : {chunks_created:,}")
        log.info(f"  Empty sections     : {skipped_empty:,}")
        log.info(f"  label_chunks total : {total_chunks:,}")
        log.info(f"  Avg chunks/section : {avg_c}")
        log.info(f"  Max chunks/section : {max_c}")
        log.info(f"  Elapsed            : {elapsed}s")
        log.info("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chunk label_sections into label_chunks for embedding pipeline"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2000,
        help="Chunk rows per DB insert (default: 2000)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Truncate label_chunks and reset is_embedded before building",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only N sections (for testing)",
    )
    args = parser.parse_args()
    build(batch_size=args.batch_size, rebuild=args.rebuild, limit=args.limit)


if __name__ == "__main__":
    main()
