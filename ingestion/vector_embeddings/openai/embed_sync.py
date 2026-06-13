"""
On-demand OpenAI embeddings for label chunks (no Batch API).

Sources:
  - jsonl: data/processed/openai_embedding_batch_input.jsonl (legacy batch-line or slim format)
  - postgres: label_chunks where embedding_status != 'embedded'

Output:
  data/processed/openai_embedding_vectors.jsonl
  {"custom_id": "<uuid>", "model": "...", "dimensions": 1536, "embedding": [float, ...]}

Resumable via data/processed/openai_embed_checkpoint.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Iterator
from uuid import UUID

import psycopg
from dotenv import load_dotenv

from openai_common import (
    DEFAULT_DIMENSIONS,
    DEFAULT_MODEL,
    EMBED_CHECKPOINT_FILE,
    EMBEDDING_INPUT_FILE,
    EMBEDDING_VECTORS_FILE,
    ROOT,
    estimate_tokens,
    get_openai_client,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("openai-embed-sync")

NULL_UUID = "00000000-0000-0000-0000-000000000000"
READ_PAGE_SIZE = 500

FETCH_CHUNKS_SQL = """
SELECT c.id, c.content
FROM label_chunks c
WHERE c.embedding_status != 'embedded'
  AND c.id > %(last_id)s::uuid
ORDER BY c.id
LIMIT %(page_size)s
"""

MARK_EMBEDDED_SQL = """
UPDATE label_chunks
SET embedding_status = 'embedded', updated_at = NOW()
WHERE id = ANY(%(ids)s::uuid[])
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


def parse_input_line(obj: dict[str, Any]) -> tuple[str, str] | None:
    """Support slim export or legacy OpenAI batch JSONL lines."""
    custom_id = obj.get("custom_id")
    if not custom_id:
        return None
    if "input" in obj and isinstance(obj["input"], str):
        return str(custom_id), obj["input"]
    body = obj.get("body")
    if isinstance(body, dict) and isinstance(body.get("input"), str):
        return str(custom_id), body["input"]
    return None


def load_checkpoint() -> dict[str, Any]:
    if not EMBED_CHECKPOINT_FILE.is_file():
        return {"lines_done": 0, "last_custom_id": None, "vectors_written": 0}
    with open(EMBED_CHECKPOINT_FILE, encoding="utf-8") as f:
        return json.load(f)


def save_checkpoint(cp: dict[str, Any]) -> None:
    EMBED_CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    cp["updated_at"] = datetime.now(timezone.utc).isoformat()
    with open(EMBED_CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(cp, f, indent=2)


def iter_jsonl_items(path: os.PathLike[str], skip_lines: int) -> Iterator[tuple[str, str]]:
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < skip_lines:
                continue
            line = line.strip()
            if not line:
                continue
            parsed = parse_input_line(json.loads(line))
            if parsed:
                yield parsed


def iter_postgres_items(limit: int | None) -> Iterator[tuple[str, str]]:
    last_id = NULL_UUID
    count = 0
    with get_connection() as conn:
        while True:
            page_size = READ_PAGE_SIZE
            if limit is not None:
                page_size = min(page_size, limit - count)
                if page_size <= 0:
                    break
            with conn.cursor() as cur:
                cur.execute(
                    FETCH_CHUNKS_SQL,
                    {"last_id": last_id, "page_size": page_size},
                )
                rows = cur.fetchall()
            if not rows:
                break
            for chunk_id, content in rows:
                text = (content or "").strip()
                if not text:
                    last_id = str(chunk_id)
                    continue
                yield str(chunk_id), text
                count += 1
                last_id = str(chunk_id)
                if limit is not None and count >= limit:
                    return


def embed_batch_with_retry(
    client,
    *,
    model: str,
    dimensions: int,
    texts: list[str],
    max_retries: int = 8,
) -> list[list[float]]:
    delay = 2.0
    for attempt in range(max_retries):
        try:
            resp = client.embeddings.create(
                model=model,
                input=texts,
                dimensions=dimensions,
                encoding_format="float",
            )
            return [item.embedding for item in resp.data]
        except Exception as e:
            err = str(e).lower()
            if attempt == max_retries - 1:
                raise
            if "rate" in err or "429" in err or "500" in err or "503" in err:
                log.warning(f"  Rate limit / server error, retry in {delay:.0f}s ...")
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            raise
    raise RuntimeError("unreachable")


def mark_embedded(conn: psycopg.Connection, ids: list[UUID]) -> None:
    if not ids:
        return
    with conn.cursor() as cur:
        cur.execute(MARK_EMBEDDED_SQL, {"ids": ids})
    conn.commit()


def run(
    *,
    source: str,
    input_path: os.PathLike[str],
    output_path: os.PathLike[str],
    model: str,
    dimensions: int,
    api_batch_size: int,
    mark_db: bool,
    limit: int | None,
    reset_checkpoint: bool,
) -> None:
    start = datetime.now()
    output_path = os.fspath(output_path)

    cp = {"lines_done": 0, "last_custom_id": None, "vectors_written": 0}
    if reset_checkpoint and os.path.isfile(output_path):
        os.remove(output_path)
    elif not reset_checkpoint:
        cp = load_checkpoint()

    skip_lines = int(cp.get("lines_done", 0)) if source == "jsonl" else 0
    vectors_written = int(cp.get("vectors_written", 0))
    if reset_checkpoint:
        skip_lines = 0
        vectors_written = 0
        if EMBED_CHECKPOINT_FILE.is_file():
            EMBED_CHECKPOINT_FILE.unlink()

    log.info("=" * 60)
    log.info("  OpenAI on-demand embeddings")
    log.info("=" * 60)
    log.info(f"  Source             : {source}")
    log.info(f"  Model              : {model}")
    log.info(f"  Dimensions         : {dimensions}")
    log.info(f"  API batch size     : {api_batch_size}")
    log.info(f"  Output             : {output_path}")
    log.info(f"  Resume             : {vectors_written:,} vectors already done")
    if limit:
        log.info(f"  Limit              : {limit:,}")
    log.info("=" * 60)

    client = get_openai_client()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    file_mode = "a" if vectors_written > 0 and not reset_checkpoint else "w"

    pending_ids: list[str] = []
    pending_texts: list[str] = []
    est_tokens = 0
    lines_seen = skip_lines

    if source == "jsonl":
        item_iter: Iterator[tuple[str, str]] = iter_jsonl_items(input_path, skip_lines)
    else:
        item_iter = iter_postgres_items(limit)

    conn = get_connection() if mark_db else None
    try:
        with open(output_path, file_mode, encoding="utf-8") as out_f:
            for custom_id, text in item_iter:
                if limit is not None and vectors_written + len(pending_ids) >= limit:
                    break

                pending_ids.append(custom_id)
                pending_texts.append(text)
                est_tokens += estimate_tokens(text)
                if source == "jsonl":
                    lines_seen += 1

                if len(pending_ids) < api_batch_size:
                    continue

                embeddings = embed_batch_with_retry(
                    client,
                    model=model,
                    dimensions=dimensions,
                    texts=pending_texts,
                )
                for cid, vec in zip(pending_ids, embeddings):
                    out_f.write(
                        json.dumps(
                            {
                                "custom_id": cid,
                                "model": model,
                                "dimensions": dimensions,
                                "embedding": vec,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                vectors_written += len(pending_ids)
                if mark_db and conn:
                    mark_embedded(conn, [UUID(x) for x in pending_ids])

                cp["vectors_written"] = vectors_written
                cp["last_custom_id"] = pending_ids[-1]
                if source == "jsonl":
                    cp["lines_done"] = lines_seen
                save_checkpoint(cp)

                if vectors_written % 5000 < api_batch_size:
                    log.info(f"  Embedded {vectors_written:,} chunks ...")

                pending_ids.clear()
                pending_texts.clear()

            if pending_ids:
                embeddings = embed_batch_with_retry(
                    client,
                    model=model,
                    dimensions=dimensions,
                    texts=pending_texts,
                )
                for cid, vec in zip(pending_ids, embeddings):
                    out_f.write(
                        json.dumps(
                            {
                                "custom_id": cid,
                                "model": model,
                                "dimensions": dimensions,
                                "embedding": vec,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                vectors_written += len(pending_ids)
                if mark_db and conn:
                    mark_embedded(conn, [UUID(x) for x in pending_ids])
                cp["vectors_written"] = vectors_written
                cp["last_custom_id"] = pending_ids[-1]
                if source == "jsonl":
                    cp["lines_done"] = lines_seen
                save_checkpoint(cp)
    finally:
        if conn:
            conn.close()

    elapsed = (datetime.now() - start).total_seconds()
    log.info("")
    log.info("=" * 60)
    log.info("  Embedding complete")
    log.info("=" * 60)
    log.info(f"  Vectors written    : {vectors_written:,}")
    log.info(f"  Est. tokens        : {est_tokens:,}")
    log.info(f"  Elapsed            : {elapsed:.0f}s")
    log.info(f"  Checkpoint         : {EMBED_CHECKPOINT_FILE}")
    log.info("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed label chunks via OpenAI API (on-demand)")
    parser.add_argument(
        "--source",
        choices=("jsonl", "postgres"),
        default="jsonl",
        help="Read texts from JSONL export or Postgres (default: jsonl)",
    )
    parser.add_argument("--input", default=str(EMBEDDING_INPUT_FILE))
    parser.add_argument("--output", default=str(EMBEDDING_VECTORS_FILE))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dimensions", type=int, default=DEFAULT_DIMENSIONS)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.getenv("OPENAI_EMBED_API_BATCH_SIZE", "64")),
        help="Texts per embeddings.create call (default: 64)",
    )
    parser.add_argument(
        "--no-mark-db",
        action="store_true",
        help="Do not set embedding_status=embedded in Postgres",
    )
    parser.add_argument("--limit", type=int, default=None, help="Max chunks (testing)")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear checkpoint and overwrite output file",
    )
    args = parser.parse_args()

    if args.source == "jsonl" and not os.path.isfile(args.input):
        log.error(f"Input not found: {args.input}")
        log.error("Use --source postgres or run export_manifest.py after build_label_chunks.")
        sys.exit(1)

    run(
        source=args.source,
        input_path=args.input,
        output_path=args.output,
        model=args.model,
        dimensions=args.dimensions,
        api_batch_size=args.batch_size,
        mark_db=not args.no_mark_db,
        limit=args.limit,
        reset_checkpoint=args.reset,
    )


if __name__ == "__main__":
    main()
