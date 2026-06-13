"""Build citation objects with DailyMed / openFDA links from drug_labels."""

from __future__ import annotations

from typing import Any

from services.db import fetch_all


def fetch_labels_metadata(label_ids: list[str]) -> dict[str, dict[str, Any]]:
    if not label_ids:
        return {}
    rows = fetch_all(
        """
        SELECT
            id,
            generic_name_norm,
            dailymed_url,
            api_url,
            COALESCE(manufacturer_name[1], '') AS manufacturer_name,
            effective_time
        FROM drug_labels
        WHERE id = ANY(%(ids)s::text[])
        """,
        {"ids": label_ids},
    )
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("effective_time"):
            row["effective_time"] = str(row["effective_time"])
        out[row["id"]] = row
    return out


def build_citation(
    label_id: str,
    *,
    section_name: str | None = None,
    manufacturer_name: str | None = None,
    chunk_id: str | None = None,
    metadata: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    meta = (metadata or {}).get(label_id) or {}
    return {
        "label_id": label_id,
        "manufacturer_name": manufacturer_name or meta.get("manufacturer_name"),
        "generic_name_norm": meta.get("generic_name_norm"),
        "section_name": section_name,
        "dailymed_url": meta.get("dailymed_url"),
        "api_url": meta.get("api_url"),
        "effective_time": meta.get("effective_time"),
        "chunk_id": chunk_id,
    }


def citations_for_label_ids(
    label_ids: list[str],
    *,
    section_name: str | None = None,
    manufacturer_by_label: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    unique = list(dict.fromkeys(label_ids))
    metadata = fetch_labels_metadata(unique)
    return [
        build_citation(
            lid,
            section_name=section_name,
            manufacturer_name=(manufacturer_by_label or {}).get(lid),
            metadata=metadata,
        )
        for lid in unique
        if lid
    ]


def merge_citations(
    base: list[dict[str, Any]], extra: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    seen = {(c.get("label_id"), c.get("section_name")) for c in base}
    for c in extra:
        key = (c.get("label_id"), c.get("section_name"))
        if key in seen:
            continue
        base.append(c)
        seen.add(key)
    return base
