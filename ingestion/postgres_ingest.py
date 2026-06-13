"""
Stream prescription_labels.jsonl into PostgreSQL:
  drug_labels, label_sections, then rebuild drug_products.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from datetime import date, datetime
from typing import Any

from bs4 import BeautifulSoup
from dotenv import load_dotenv
import psycopg

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("postgres-ingest")

# ─── Paths ───────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_JSONL = os.path.join(ROOT, "data/raw/prescription_labels.jsonl")
# Approximate row count for progress % (full 2010–2026 Rx corpus download)
EXPECTED_RECORDS = 36_450

# Top-level keys that are not SPL narrative sections
LABEL_META_KEYS = frozenset({"id", "set_id", "effective_time", "version", "openfda"})

# Skip header-only placeholders (e.g. a section that is just "WARNINGS")
MIN_SECTION_WORDS = 20

OPENFDA_ARRAY_FIELDS = (
    "brand_name",
    "generic_name",
    "substance_name",
    "manufacturer_name",
    "application_number",
    "route",
    "pharm_class_epc",
    "pharm_class_moa",
    "pharm_class_cs",
    "rxcui",
    "unii",
)

# ─── Parsing helpers ─────────────────────────────────────────────────────────
def normalize_name(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", value.strip().lower())


def parse_effective_time(raw: str | None) -> date | None:
    if not raw or len(raw) < 8:
        return None
    try:
        return date(int(raw[0:4]), int(raw[4:6]), int(raw[6:8]))
    except (TypeError, ValueError):
        return None


def parse_version(raw: Any) -> int | None:
    if raw is None:
        return None
    try:
        return int(str(raw).strip())
    except ValueError:
        return None


def _first_scalar(value: Any) -> str | None:
    if isinstance(value, list):
        return str(value[0]).strip() if value else None
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def as_text_array(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, list):
        out = [str(v).strip() for v in value if v is not None and str(v).strip()]
        return out or None
    s = str(value).strip()
    return [s] if s else None


def join_section_raw(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(str(v) for v in value if v)
    return str(value) if value else ""


def clean_html(text: str) -> str:
    if not text:
        return ""
    if "<" not in text:
        return re.sub(r"\s+", " ", text).strip()
    cleaned = BeautifulSoup(text, "html.parser").get_text(separator=" ")
    return re.sub(r"\s+", " ", cleaned).strip()


def extract_sections(record: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Return (section_name, content, content_raw) for each non-empty section."""
    sections: list[tuple[str, str, str]] = []
    for key, value in record.items():
        if key in LABEL_META_KEYS:
            continue
        raw = join_section_raw(value)
        if not raw.strip():
            continue
        content = clean_html(raw)
        if len(content.split()) < MIN_SECTION_WORDS:
            continue
        sections.append((key, content, raw))
    return sections


def build_label_row(record: dict[str, Any]) -> dict[str, Any]:
    label_id = record.get("id")
    set_id = record.get("set_id")
    if not label_id or not set_id:
        raise ValueError("Record missing required id or set_id")

    openfda = record.get("openfda") or {}
    generic_arr = as_text_array(openfda.get("generic_name")) or []
    generic_name_norm = normalize_name(generic_arr[0] if generic_arr else "")
    if not generic_name_norm:
        raise ValueError(f"Record {label_id} has no generic_name")

    sections = extract_sections(record)
    section_names = [s[0] for s in sections]
    boxed = record.get("boxed_warning")
    has_boxed = bool(boxed and join_section_raw(boxed).strip())

    return {
        "id": label_id,
        "set_id": set_id,
        "effective_time": parse_effective_time(record.get("effective_time")),
        "version": parse_version(record.get("version")),
        "brand_name": as_text_array(openfda.get("brand_name")),
        "generic_name": generic_arr,
        "generic_name_norm": generic_name_norm,
        "substance_name": as_text_array(openfda.get("substance_name")),
        "manufacturer_name": as_text_array(openfda.get("manufacturer_name")),
        "application_number": as_text_array(openfda.get("application_number")),
        "product_type": _first_scalar(openfda.get("product_type")),
        "route": as_text_array(openfda.get("route")),
        "pharm_class_epc": as_text_array(openfda.get("pharm_class_epc")),
        "pharm_class_moa": as_text_array(openfda.get("pharm_class_moa")),
        "pharm_class_cs": as_text_array(openfda.get("pharm_class_cs")),
        "rxcui": as_text_array(openfda.get("rxcui")),
        "unii": as_text_array(openfda.get("unii")),
        "has_boxed_warning": has_boxed,
        "sections_available": section_names,
        "api_url": f'https://api.fda.gov/drug/label.json?search=id:"{label_id}"',
        "dailymed_url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={set_id}",
        "sections": sections,
    }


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


def load_existing_ids(conn: psycopg.Connection) -> set[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM drug_labels")
        return {row[0] for row in cur.fetchall()}


def insert_batch(conn: psycopg.Connection, rows: list[dict[str, Any]]) -> tuple[int, int]:
    """Insert a batch of labels + sections. Returns (labels_count, sections_count)."""
    if not rows:
        return 0, 0

    label_sql = """
        INSERT INTO drug_labels (
            id, set_id, effective_time, version,
            brand_name, generic_name, generic_name_norm,
            substance_name, manufacturer_name, application_number,
            product_type, route,
            pharm_class_epc, pharm_class_moa, pharm_class_cs,
            rxcui, unii,
            has_boxed_warning, sections_available,
            chunk_count, ingestion_status,
            api_url, dailymed_url
        ) VALUES (
            %(id)s, %(set_id)s, %(effective_time)s, %(version)s,
            %(brand_name)s, %(generic_name)s, %(generic_name_norm)s,
            %(substance_name)s, %(manufacturer_name)s, %(application_number)s,
            %(product_type)s, %(route)s,
            %(pharm_class_epc)s, %(pharm_class_moa)s, %(pharm_class_cs)s,
            %(rxcui)s, %(unii)s,
            %(has_boxed_warning)s, %(sections_available)s,
            0, 'sections_inserted',
            %(api_url)s, %(dailymed_url)s
        )
        ON CONFLICT (id) DO NOTHING
    """

    section_sql = """
        INSERT INTO label_sections (
            label_id, section_name, content, content_raw, char_count
        ) VALUES (
            %(label_id)s, %(section_name)s, %(content)s, %(content_raw)s, %(char_count)s
        )
        ON CONFLICT (label_id, section_name) DO UPDATE SET
            content = EXCLUDED.content,
            content_raw = EXCLUDED.content_raw,
            char_count = EXCLUDED.char_count
    """

    label_params = []
    section_params = []
    for row in rows:
        label_params.append(
            {
                "id": row["id"],
                "set_id": row["set_id"],
                "effective_time": row["effective_time"],
                "version": row["version"],
                "brand_name": row["brand_name"],
                "generic_name": row["generic_name"],
                "generic_name_norm": row["generic_name_norm"],
                "substance_name": row["substance_name"],
                "manufacturer_name": row["manufacturer_name"],
                "application_number": row["application_number"],
                "product_type": row["product_type"],
                "route": row["route"],
                "pharm_class_epc": row["pharm_class_epc"],
                "pharm_class_moa": row["pharm_class_moa"],
                "pharm_class_cs": row["pharm_class_cs"],
                "rxcui": row["rxcui"],
                "unii": row["unii"],
                "has_boxed_warning": row["has_boxed_warning"],
                "sections_available": row["sections_available"],
                "api_url": row["api_url"],
                "dailymed_url": row["dailymed_url"],
            }
        )
        for section_name, content, content_raw in row["sections"]:
            section_params.append(
                {
                    "label_id": row["id"],
                    "section_name": section_name,
                    "content": content,
                    "content_raw": content_raw,
                    "char_count": len(content),
                }
            )

    with conn.cursor() as cur:
        cur.executemany(label_sql, label_params)
        if section_params:
            cur.executemany(section_sql, section_params)
    conn.commit()
    return len(rows), len(section_params)


def rebuild_drug_products(conn: psycopg.Connection) -> None:
    log.info("Rebuilding drug_products from drug_labels ...")
    with conn.cursor() as cur:
        cur.execute("TRUNCATE drug_products")
        cur.execute(
            """
            INSERT INTO drug_products (
                generic_name_norm,
                display_name,
                manufacturer_count,
                manufacturers,
                label_count,
                brand_names,
                substance_names,
                has_any_boxed_warning,
                latest_effective_time
            )
            SELECT
                l.generic_name_norm,
                MAX(l.generic_name[1]) AS display_name,
                COUNT(DISTINCT m.mfr) FILTER (WHERE m.mfr IS NOT NULL AND m.mfr <> '') AS manufacturer_count,
                COALESCE(
                    ARRAY_AGG(DISTINCT m.mfr ORDER BY m.mfr)
                        FILTER (WHERE m.mfr IS NOT NULL AND m.mfr <> ''),
                    '{}'::TEXT[]
                ) AS manufacturers,
                COUNT(*) AS label_count,
                COALESCE(
                    ARRAY_AGG(DISTINCT b.brand ORDER BY b.brand)
                        FILTER (WHERE b.brand IS NOT NULL AND b.brand <> ''),
                    '{}'::TEXT[]
                ) AS brand_names,
                COALESCE(
                    ARRAY_AGG(DISTINCT s.sub ORDER BY s.sub)
                        FILTER (WHERE s.sub IS NOT NULL AND s.sub <> ''),
                    '{}'::TEXT[]
                ) AS substance_names,
                BOOL_OR(l.has_boxed_warning) AS has_any_boxed_warning,
                MAX(l.effective_time) AS latest_effective_time
            FROM drug_labels l
            LEFT JOIN LATERAL unnest(l.manufacturer_name) AS m(mfr) ON TRUE
            LEFT JOIN LATERAL unnest(l.brand_name) AS b(brand) ON TRUE
            LEFT JOIN LATERAL unnest(l.substance_name) AS s(sub) ON TRUE
            GROUP BY l.generic_name_norm
            """
        )
        cur.execute("SELECT COUNT(*) FROM drug_products")
        count = cur.fetchone()[0]
    conn.commit()
    log.info(f"  drug_products rows: {count:,}")


def ingest(
    jsonl_path: str,
    batch_size: int,
    resume: bool,
    rebuild_only: bool,
) -> None:
    start = datetime.now()

    with get_connection() as conn:
        if rebuild_only:
            rebuild_drug_products(conn)
            return

        existing: set[str] = set()
        if resume:
            existing = load_existing_ids(conn)
            if existing:
                log.info(f"Resume: {len(existing):,} labels already in DB — will skip")

        if not os.path.isfile(jsonl_path):
            log.error(f"JSONL not found: {jsonl_path}")
            sys.exit(1)

        log.info("=" * 60)
        log.info("  PostgreSQL ingest — openFDA labels")
        log.info("=" * 60)
        log.info(f"  Source     : {jsonl_path}")
        log.info(f"  Batch size : {batch_size}")
        log.info(f"  Resume     : {resume}")
        log.info("=" * 60)

        batch: list[dict[str, Any]] = []
        line_num = 0
        inserted = 0
        skipped = 0
        failed = 0
        sections_written = 0
        batch_num = 0

        log.info(f"  Progress target   : ~{EXPECTED_RECORDS:,} records (approx.)")
        log.info("")

        def log_status(record_no: int, tag: str, detail: str = "") -> None:
            elapsed = (datetime.now() - start).seconds
            pct = min(record_no / EXPECTED_RECORDS * 100, 100.0)
            extra = f"  {detail}" if detail else ""
            log.info(
                f"[Record {record_no:>6}]  {tag}{extra}  |  "
                f"inserted: {inserted:,}  skipped: {skipped:,}  failed: {failed:,}  "
                f"(~{pct:.1f}%)  {elapsed}s"
            )

        def flush_batch() -> None:
            nonlocal inserted, failed, sections_written, batch_num
            if not batch:
                return
            batch_num += 1
            try:
                n_labels, n_sections = insert_batch(conn, batch)
                inserted += n_labels
                sections_written += n_sections
                for row in batch:
                    existing.add(row["id"])
                log.info(
                    f"[Batch {batch_num:>4}]  ✓  committed {n_labels} labels, "
                    f"{n_sections:,} sections  |  running total: {inserted:,} labels"
                )
            except Exception as e:
                conn.rollback()
                failed += len(batch)
                log.error(f"[Batch {batch_num:>4}]  ✗  failed ({len(batch)} labels): {e}")
            batch.clear()

        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line_num += 1
                line = line.strip()
                if not line:
                    continue

                try:
                    record = json.loads(line)
                    label_id = record.get("id")
                    if resume and label_id in existing:
                        skipped += 1
                        if skipped == 1 or skipped % 500 == 0:
                            log_status(line_num, "—  skip (already in DB)")
                        continue

                    row = build_label_row(record)
                    batch.append(row)
                    n_sec = len(row["sections"])
                    log_status(
                        line_num,
                        "✓  queued",
                        f"{row['generic_name_norm'][:36]}  ({n_sec} sections)",
                    )

                except (json.JSONDecodeError, ValueError) as e:
                    failed += 1
                    log_status(line_num, "✗  failed", str(e)[:80])
                    continue

                if len(batch) >= batch_size:
                    flush_batch()

        if batch:
            flush_batch()

        rebuild_drug_products(conn)

        elapsed = (datetime.now() - start).seconds
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM drug_labels")
            labels = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM label_sections")
            sections = cur.fetchone()[0]

        log.info("")
        log.info("=" * 60)
        log.info("  Ingest complete")
        log.info("=" * 60)
        log.info(f"  Lines read        : {line_num:,}")
        log.info(f"  Inserted (batch)  : {inserted:,}")
        log.info(f"  Sections written  : {sections_written:,}")
        log.info(f"  Skipped (resume)  : {skipped:,}")
        log.info(f"  Failed            : {failed:,}")
        log.info(f"  drug_labels total : {labels:,}")
        log.info(f"  label_sections    : {sections:,}")
        log.info(f"  Elapsed           : {elapsed}s")
        log.info("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest JSONL into PostgreSQL")
    parser.add_argument(
        "--input",
        default=DEFAULT_JSONL,
        help="Path to prescription_labels.jsonl",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Labels per DB transaction (default: 100)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-process all lines (still uses ON CONFLICT for labels)",
    )
    parser.add_argument(
        "--rebuild-products-only",
        action="store_true",
        help="Only rebuild drug_products from existing drug_labels",
    )
    args = parser.parse_args()

    ingest(
        jsonl_path=args.input,
        batch_size=args.batch_size,
        resume=not args.no_resume,
        rebuild_only=args.rebuild_products_only,
    )


if __name__ == "__main__":
    main()
