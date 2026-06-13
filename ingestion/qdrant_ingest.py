"""
Create Qdrant collection drug_label_chunks and upsert vectors + manifest payloads.

Reads:
  - data/processed/openai_embedding_vectors.jsonl  (custom_id, embedding)
  - data/processed/openai_embedding_batch_manifest.jsonl  (metadata payload)

Point id = label_chunks.id (UUID) = custom_id. See db/qdrant_schema.json.

Usage:
  pip install qdrant-client
  python ingestion/qdrant_ingest.py              # create collection + upsert all
  python ingestion/qdrant_ingest.py --recreate   # drop and rebuild collection
  python ingestion/qdrant_ingest.py --limit 100  # smoke test
  python ingestion/qdrant_ingest.py --verify-only
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("qdrant-ingest")

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_FILE = ROOT / "db" / "qdrant_schema.json"

DEFAULT_VECTORS = ROOT / "data/processed/openai_embedding_vectors.jsonl"
DEFAULT_MANIFEST = ROOT / "data/processed/openai_embedding_batch_manifest.jsonl"

# Payload fields stored in Qdrant (matches db/qdrant_schema.json payload_schema)
PAYLOAD_FIELDS = (
    "label_id",
    "set_id",
    "generic_name_norm",
    "generic_name",
    "brand_name",
    "manufacturer_name",
    "section_name",
    "chunk_index",
    "chunk_count",
    "effective_time",
    "has_boxed_warning",
    "char_start",
    "char_end",
    "text_preview",
)

PAYLOAD_INDEX_TYPES: dict[str, PayloadSchemaType] = {
    "keyword": PayloadSchemaType.KEYWORD,
    "bool": PayloadSchemaType.BOOL,
    "datetime": PayloadSchemaType.DATETIME,
    "integer": PayloadSchemaType.INTEGER,
}


def load_schema() -> dict[str, Any]:
    with open(SCHEMA_FILE, encoding="utf-8") as f:
        return json.load(f)


def resolve_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def get_client() -> QdrantClient:
    load_dotenv(ROOT / ".env")
    url = os.getenv("QDRANT_URL", "http://localhost:6333")
    api_key = os.getenv("QDRANT_API_KEY") or None
    if api_key:
        return QdrantClient(url=url, api_key=api_key)
    return QdrantClient(url=url)


def build_payload(manifest_row: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key in PAYLOAD_FIELDS:
        val = manifest_row.get(key)
        if val is not None:
            payload[key] = val
    return payload


def load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    log.info(f"  Loading manifest into memory: {path}")
    by_id: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cid = row.get("custom_id") or row.get("chunk_id")
            if cid:
                by_id[str(cid)] = row
            if i % 50_000 == 0:
                log.info(f"    {i:,} manifest lines ...")
    log.info(f"  Manifest entries   : {len(by_id):,}")
    return by_id


def ensure_collection(
    client: QdrantClient,
    schema: dict[str, Any],
    *,
    recreate: bool,
) -> str:
    coll = schema["collection"]
    name = os.getenv("QDRANT_COLLECTION", coll["name"])
    vec = coll["vectors"]
    size = int(vec["size"])
    distance = Distance.COSINE if vec.get("distance", "Cosine").lower() == "cosine" else Distance.DOT

    exists = client.collection_exists(name)
    if exists and recreate:
        log.warning(f"  Deleting existing collection: {name}")
        client.delete_collection(name)
        exists = False

    if not exists:
        log.info(f"  Creating collection: {name}  (size={size}, distance=Cosine)")
        hnsw = coll.get("hnsw_config", {})
        optimizers = coll.get("optimizers", {})
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=size, distance=distance),
            hnsw_config={
                "m": hnsw.get("m", 16),
                "ef_construct": hnsw.get("ef_construct", 100),
            },
            optimizers_config={
                "default_segment_number": optimizers.get("default_segment_number", 2),
                "indexing_threshold": optimizers.get("indexing_threshold", 20000),
            },
        )
    else:
        log.info(f"  Collection exists  : {name} (use --recreate to rebuild)")

    return name


def ensure_payload_indexes(client: QdrantClient, collection_name: str, schema: dict[str, Any]) -> None:
    for idx in schema.get("payload_indexes", []):
        field = idx["field"]
        ptype = idx.get("type", "keyword")
        schema_type = PAYLOAD_INDEX_TYPES.get(ptype, PayloadSchemaType.KEYWORD)
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field,
                field_schema=schema_type,
            )
            log.info(f"  Payload index      : {field} ({ptype})")
        except Exception as e:
            err = str(e).lower()
            if "already exists" in err or "already exist" in err:
                log.info(f"  Payload index      : {field} (exists)")
            else:
                log.warning(f"  Payload index {field} failed: {e}")


def upsert_vectors(
    client: QdrantClient,
    collection_name: str,
    vectors_path: Path,
    manifest: dict[str, dict[str, Any]],
    *,
    batch_size: int,
    expected_dim: int,
    limit: int | None,
) -> tuple[int, int, int]:
    upserted = 0
    skipped_no_manifest = 0
    skipped_bad_vector = 0
    batch: list[PointStruct] = []

    def flush() -> None:
        nonlocal batch, upserted
        if not batch:
            return
        client.upsert(collection_name=collection_name, points=batch, wait=True)
        upserted += len(batch)
        batch = []

    log.info(f"  Streaming vectors  : {vectors_path}")
    with open(vectors_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if limit is not None and upserted + len(batch) >= limit:
                break
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)
            custom_id = str(row.get("custom_id", ""))
            embedding = row.get("embedding")
            if not custom_id or not embedding:
                skipped_bad_vector += 1
                continue
            if len(embedding) != expected_dim:
                skipped_bad_vector += 1
                continue

            meta = manifest.get(custom_id)
            if not meta:
                skipped_no_manifest += 1
                continue

            batch.append(
                PointStruct(
                    id=custom_id,
                    vector=embedding,
                    payload=build_payload(meta),
                )
            )

            if len(batch) >= batch_size:
                flush()
                if upserted % 10_000 < batch_size:
                    log.info(f"  Upserted {upserted:,} points ...")

        flush()

    return upserted, skipped_no_manifest, skipped_bad_vector


def verify_collection(client: QdrantClient, collection_name: str, expected: int | None) -> None:
    info = client.get_collection(collection_name)
    count = info.points_count
    log.info(f"  Collection         : {collection_name}")
    log.info(f"  Points count       : {count:,}")
    log.info(f"  Vector size        : {info.config.params.vectors.size}")
    log.info(f"  Distance           : {info.config.params.vectors.distance}")
    if expected is not None and count != expected:
        log.warning(f"  Expected {expected:,} points — mismatch")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest embeddings into Qdrant")
    parser.add_argument("--vectors", default=str(DEFAULT_VECTORS))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the collection before ingest",
    )
    parser.add_argument(
        "--skip-indexes",
        action="store_true",
        help="Skip payload index creation (faster re-run if indexes exist)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Upsert only N points (test)")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Print collection stats and exit",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.getenv("QDRANT_UPSERT_BATCH_SIZE", "256")),
    )
    args = parser.parse_args()

    schema = load_schema()
    expected_count = schema.get("ingest_sources", {}).get("expected_point_count")
    vector_size = int(schema["collection"]["vectors"]["size"])
    collection_name = os.getenv("QDRANT_COLLECTION", schema["collection"]["name"])

    log.info("=" * 60)
    log.info("  Qdrant ingest — drug label chunks")
    log.info("=" * 60)
    log.info(f"  Qdrant URL         : {os.getenv('QDRANT_URL', 'http://localhost:6333')}")
    log.info(f"  Schema             : {SCHEMA_FILE}")
    log.info("=" * 60)

    client = get_client()

    if args.verify_only:
        if not client.collection_exists(collection_name):
            log.error(f"Collection {collection_name!r} does not exist. Run ingest first.")
            sys.exit(1)
        verify_collection(client, collection_name, expected_count)
        return

    vectors_path = resolve_path(args.vectors)
    manifest_path = resolve_path(args.manifest)
    if not vectors_path.is_file():
        log.error(f"Vectors file not found: {vectors_path}")
        sys.exit(1)
    if not manifest_path.is_file():
        log.error(f"Manifest file not found: {manifest_path}")
        sys.exit(1)

    start = datetime.now()
    collection_name = ensure_collection(client, schema, recreate=args.recreate)

    if not args.skip_indexes:
        ensure_payload_indexes(client, collection_name, schema)

    manifest = load_manifest(manifest_path)
    upserted, skip_manifest, skip_vector = upsert_vectors(
        client,
        collection_name,
        vectors_path,
        manifest,
        batch_size=args.batch_size,
        expected_dim=vector_size,
        limit=args.limit,
    )

    verify_collection(client, collection_name, expected_count if args.limit is None else None)
    elapsed = (datetime.now() - start).total_seconds()

    log.info("")
    log.info("=" * 60)
    log.info("  Ingest complete")
    log.info("=" * 60)
    log.info(f"  Points upserted    : {upserted:,}")
    log.info(f"  Skipped (no manifest): {skip_manifest:,}")
    log.info(f"  Skipped (bad vector) : {skip_vector:,}")
    log.info(f"  Elapsed            : {elapsed:.0f}s")
    log.info(f"  Dashboard          : http://localhost:6333/dashboard")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
