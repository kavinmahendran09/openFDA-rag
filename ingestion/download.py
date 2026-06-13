import requests
import json
import time
import os
import sys
import logging
from datetime import datetime
# ─── Logging Setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("openFDA-downloader")

# ─── Config ───────────────────────────────────────────────────────────────────
BASE_URL    = "https://api.fda.gov/drug/label.json"
SEARCH      = 'effective_time:[20100101+TO+20261231]+AND+openfda.product_type.exact:"HUMAN+PRESCRIPTION+DRUG"'
# Stable sort is required for search_after pagination (skip is capped at 25,000).
SORT        = "effective_time:asc"
LIMIT       = 1000
SLEEP_SEC   = 0.5
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "../data/raw/prescription_labels.jsonl")

# openFDA allows skip+limit up to ~26k rows; beyond that use Link/search_after.
MAX_SKIP    = 25000


def parse_next_link(response):
    """Return the next-page URL from the Link header, or None on the last page."""
    link_header = response.headers.get("Link") or response.headers.get("link")
    if not link_header:
        return None
    for part in link_header.split(","):
        part = part.strip()
        if 'rel="next"' in part.lower():
            url_part = part.split(";")[0].strip()
            if url_part.startswith("<") and url_part.endswith(">"):
                return url_part[1:-1]
    return None


def initial_url():
    return f"{BASE_URL}?search={SEARCH}&limit={LIMIT}&sort={SORT}"


# ─── Main ─────────────────────────────────────────────────────────────────────
def download_all_records():
    log.info("=" * 60)
    log.info("  openFDA Prescription Drug Label Downloader")
    log.info("=" * 60)
    log.info(f"Target endpoint : {BASE_URL}")
    log.info(f"Filter          : HUMAN PRESCRIPTION DRUG | 2010-2026")
    log.info(f"Batch size      : {LIMIT} records per request")
    log.info(f"Pagination      : search_after (no skip>{MAX_SKIP:,} limit)")
    log.info(f"Output file     : {OUTPUT_FILE}")
    log.info(f"Format          : JSONL (one record per line, streamed)")
    log.info("=" * 60)

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    url         = initial_url()
    total       = None
    request_num = 0
    total_saved = 0
    start_time  = datetime.now()

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        while True:
            request_num += 1
            range_end = total_saved + LIMIT if total is None else min(total_saved + LIMIT, total)

            try:
                log.info(
                    f"[Request {request_num:>3}]  Fetching records "
                    f"{total_saved + 1}–{range_end} ..."
                )
                response = requests.get(url, timeout=120)
                response.raise_for_status()
            except requests.exceptions.Timeout:
                log.warning(f"[Request {request_num:>3}]  Timed out. Retrying in 5s ...")
                time.sleep(5)
                request_num -= 1
                continue
            except requests.exceptions.HTTPError as e:
                status = e.response.status_code if e.response is not None else None
                if status == 400:
                    log.error(
                        f"[Request {request_num:>3}]  Bad request (will not retry): {e}\n"
                        "  If you see a skip limit error, ensure pagination uses search_after "
                        "(this script follows the Link header; do not add skip manually)."
                    )
                    sys.exit(1)
                if status and status >= 500:
                    log.warning(f"[Request {request_num:>3}]  Server error: {e}. Retrying in 5s ...")
                    time.sleep(5)
                    request_num -= 1
                    continue
                log.error(f"[Request {request_num:>3}]  HTTP error: {e}")
                sys.exit(1)
            except requests.exceptions.RequestException as e:
                log.error(f"[Request {request_num:>3}]  Request failed: {e}")
                sys.exit(1)

            data = response.json()

            if total is None:
                total = data["meta"]["results"]["total"]
                est_batches = -(-total // LIMIT)
                log.info("")
                log.info(f"  Total records found : {total:,}")
                log.info(f"  Est. batches        : ~{est_batches}")
                log.info("")

            records = data.get("results", [])
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

            total_saved += len(records)
            pct     = (total_saved / total) * 100 if total else 0
            elapsed = (datetime.now() - start_time).seconds

            log.info(
                f"[Request {request_num:>3}]  ✓  Got {len(records):>4} records  |  "
                f"Total saved: {total_saved:>6,}/{total:,}  ({pct:.1f}%)  |  "
                f"Elapsed: {elapsed}s"
            )

            if total_saved >= total or not records:
                break

            next_url = parse_next_link(response)
            if not next_url:
                if total_saved < total:
                    log.warning(
                        f"No Link rel=next header but only {total_saved:,}/{total:,} saved. "
                        "Stopping early."
                    )
                break

            url = next_url
            time.sleep(SLEEP_SEC)

    file_size_mb  = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    elapsed_total = (datetime.now() - start_time).seconds

    log.info("")
    log.info("=" * 60)
    log.info("  Download Complete")
    log.info("=" * 60)
    log.info(f"  Records saved   : {total_saved:,}")
    log.info(f"  File size       : {file_size_mb:.1f} MB")
    log.info(f"  Format          : JSONL — one record per line")
    log.info(f"  Saved to        : {OUTPUT_FILE}")
    log.info(f"  Total time      : {elapsed_total}s")
    log.info("=" * 60)


if __name__ == "__main__":
    download_all_records()
