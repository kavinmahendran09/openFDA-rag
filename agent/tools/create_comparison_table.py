"""Tool 6: SQL fetch + parallel LLM workers per manufacturer."""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Callable

from environment import load_env
from services.citations import citations_for_label_ids, fetch_labels_metadata
from services.drug_catalog import resolve_generic_arg
from services.db import fetch_all
from services.llm import LLMResult, complete
from services.xlsx_export import write_xlsx
from agent.prompts import WORKER_SUMMARY_SYSTEM
from agent.tools.get_section_text import ALLOWED_SECTIONS

FETCH_SQL = """
WITH candidates AS (
  SELECT
    dl.id AS label_id,
    COALESCE(dl.manufacturer_name[1], 'unknown') AS manufacturer_name,
    dl.generic_name_norm,
    dl.dailymed_url,
    dl.api_url,
    dl.effective_time,
    ls.content,
    ls.char_count
  FROM drug_labels dl
  INNER JOIN label_sections ls
    ON ls.label_id = dl.id AND ls.section_name = %(section_name)s
  WHERE dl.generic_name_norm = %(generic_name_norm)s
    AND length(trim(ls.content)) > 0
),
latest_per_manufacturer AS (
  SELECT DISTINCT ON (regexp_replace(lower(manufacturer_name), '[^a-z0-9]', '', 'g'))
    label_id,
    manufacturer_name,
    generic_name_norm,
    dailymed_url,
    api_url,
    effective_time,
    content,
    char_count
  FROM candidates
  ORDER BY regexp_replace(lower(manufacturer_name), '[^a-z0-9]', '', 'g'),
           effective_time DESC NULLS LAST, label_id
)
SELECT
  label_id,
  manufacturer_name,
  generic_name_norm,
  dailymed_url,
  api_url,
  effective_time,
  content,
  char_count
FROM latest_per_manufacturer
ORDER BY effective_time DESC NULLS LAST
LIMIT %(max_manufacturers)s
"""


def _summarize_sync(
    manufacturer_name: str,
    section_name: str,
    label_id: str,
    content: str,
) -> dict[str, Any]:
    load_env()
    max_chars = int(os.getenv("MAX_SECTION_CHARS_FOR_WORKER", "14000"))
    truncated = len(content) > max_chars
    text = content[:max_chars]
    started = time.perf_counter()
    user = (
        f"Section: {section_name}\n"
        f"Manufacturer: {manufacturer_name}\n"
        f"Label ID: {label_id}\n\n"
        f"Label text:\n{text}"
    )
    result: LLMResult = complete(WORKER_SUMMARY_SYSTEM, user, json_mode=False)
    duration_ms = int((time.perf_counter() - started) * 1000)
    return {
        "label_id": label_id,
        "manufacturer_name": manufacturer_name,
        "summary": result.text.strip(),
        "source_char_count": len(content),
        "source_truncated": truncated,
        "worker_duration_ms": duration_ms,
        "worker_model": result.model,
    }


async def _summarize_one(row: dict[str, Any], section_name: str) -> dict[str, Any]:
    return await asyncio.to_thread(
        _summarize_sync,
        row["manufacturer_name"],
        section_name,
        row["label_id"],
        row["content"] or "",
    )


def create_comparison_table(
    *,
    generic_name_norm: str,
    section_name: str,
    max_manufacturers: int | None = None,
    on_worker_done: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if section_name not in ALLOWED_SECTIONS:
        return {
            "ok": False,
            "error": f"Invalid section_name: {section_name}",
            "allowed": sorted(ALLOWED_SECTIONS),
        }

    canonical, drug_error = resolve_generic_arg(generic_name_norm)
    if drug_error:
        return {
            "ok": False,
            "error": drug_error,
            "generic_name_norm": generic_name_norm,
            "section_name": section_name,
            "rows": [],
            "citations": [],
        }
    generic_name_norm = canonical

    load_env()
    cap = max_manufacturers or int(os.getenv("MAX_COMPARISON_MANUFACTURERS", "5"))
    rows = fetch_all(
        FETCH_SQL,
        {
            "generic_name_norm": generic_name_norm,
            "section_name": section_name,
            "max_manufacturers": cap,
        },
    )
    if not rows:
        return {
            "ok": False,
            "error": "no_sections_found",
            "generic_name_norm": generic_name_norm,
            "section_name": section_name,
            "rows": [],
            "citations": [],
        }

    label_ids = [r["label_id"] for r in rows]
    metadata = fetch_labels_metadata(label_ids)

    async def run_all() -> list[dict[str, Any]]:
        tasks = [_summarize_one(r, section_name) for r in rows]
        return list(await asyncio.gather(*tasks))

    summaries = asyncio.run(run_all())
    if on_worker_done:
        for s in summaries:
            on_worker_done(s)

    table_rows: list[dict[str, Any]] = []
    for rank, (src, s) in enumerate(zip(rows, summaries), start=1):
        meta = metadata.get(s["label_id"], {})
        eff = src.get("effective_time") or meta.get("effective_time")
        if eff is not None:
            eff = str(eff)
        table_rows.append(
            {
                "rank": rank,
                "manufacturer_name": s["manufacturer_name"],
                "label_id": s["label_id"],
                "generic_name_norm": src.get("generic_name_norm")
                or meta.get("generic_name_norm"),
                "section_name": section_name,
                "dailymed_url": src.get("dailymed_url") or meta.get("dailymed_url"),
                "api_url": src.get("api_url") or meta.get("api_url"),
                "effective_time": eff,
                "summary": s["summary"],
            }
        )

    columns = [
        "rank",
        "manufacturer_name",
        "label_id",
        "section_name",
        "dailymed_url",
        "summary",
    ]

    export_meta = write_xlsx(
        table_rows,
        columns=columns,
        filename_prefix=f"comparison_{generic_name_norm}_{section_name}",
    )

    citation_list = citations_for_label_ids(
        label_ids,
        section_name=section_name,
        manufacturer_by_label={r["label_id"]: r["manufacturer_name"] for r in rows},
    )

    return {
        "ok": True,
        "generic_name_norm": generic_name_norm,
        "section_name": section_name,
        "manufacturer_count": len(table_rows),
        "columns": columns,
        "rows": table_rows,
        "citations": citation_list,
        "worker_summaries": summaries,
        "sql_label_ids": label_ids,
        "export_url": f"/downloads/{export_meta['filename']}",
        "export_meta": export_meta,
    }
