"""Tool 3: SQL filter search with auto-xlsx when result count is large."""

from __future__ import annotations

from typing import Any

import os

from environment import load_env
from services.db import fetch_all, fetch_one
from services.drug_catalog import resolve_generic_arg
from services.xlsx_export import write_xlsx


def _has_filter(
    *,
    manufacturer: str | None,
    generic_name_norm: str | None,
    pharm_class: str | None,
    route: str | None,
    has_boxed_warning: bool | None,
) -> bool:
    return any(
        v not in (None, "", [])
        for v in (
            manufacturer,
            generic_name_norm,
            pharm_class,
            route,
            has_boxed_warning,
        )
    )


def _build_where(
    *,
    manufacturer: str | None,
    generic_name_norm: str | None,
    pharm_class: str | None,
    route: str | None,
    has_boxed_warning: bool | None,
) -> tuple[str, dict[str, Any]]:
    clauses = ["1=1"]
    params: dict[str, Any] = {}
    if generic_name_norm:
        clauses.append("generic_name_norm = %(generic_name_norm)s")
        params["generic_name_norm"] = generic_name_norm
    if manufacturer:
        clauses.append("manufacturer_name @> ARRAY[%(manufacturer)s]::text[]")
        params["manufacturer"] = manufacturer
    if pharm_class:
        clauses.append(
            "(%(pharm_class)s = ANY(pharm_class_epc) OR %(pharm_class)s = ANY(pharm_class_moa))"
        )
        params["pharm_class"] = pharm_class
    if route:
        clauses.append("%(route)s = ANY(route)")
        params["route"] = route
    if has_boxed_warning is not None:
        clauses.append("has_boxed_warning = %(has_boxed_warning)s")
        params["has_boxed_warning"] = has_boxed_warning
    return " AND ".join(clauses), params


def search_drugs(
    *,
    manufacturer: str | None = None,
    generic_name_norm: str | None = None,
    pharm_class: str | None = None,
    route: str | None = None,
    has_boxed_warning: bool | None = None,
) -> dict[str, Any]:
    load_env()
    export_threshold = int(os.getenv("SEARCH_EXPORT_THRESHOLD", "50"))
    preview_limit = int(os.getenv("SEARCH_PREVIEW_LIMIT", "10"))

    if generic_name_norm:
        canonical, drug_error = resolve_generic_arg(generic_name_norm)
        if drug_error:
            return {
                "error": drug_error,
                "total_count": 0,
                "truncated": False,
                "preview_rows": [],
                "export_url": None,
            }
        generic_name_norm = canonical

    where, params = _build_where(
        manufacturer=manufacturer,
        generic_name_norm=generic_name_norm,
        pharm_class=pharm_class,
        route=route,
        has_boxed_warning=has_boxed_warning,
    )

    if not _has_filter(
        manufacturer=manufacturer,
        generic_name_norm=generic_name_norm,
        pharm_class=pharm_class,
        route=route,
        has_boxed_warning=has_boxed_warning,
    ):
        return {
            "error": "search_drugs requires at least one filter (manufacturer, generic_name_norm, pharm_class, route, or has_boxed_warning)",
            "total_count": 0,
            "truncated": False,
            "preview_rows": [],
            "export_url": None,
        }

    count_row = fetch_one(
        f"SELECT COUNT(*)::int AS total FROM drug_labels WHERE {where}",
        params,
    )
    total = count_row["total"] if count_row else 0

    select_sql = f"""
        SELECT
            id AS label_id,
            generic_name_norm,
            COALESCE(brand_name[1], '') AS brand_name,
            COALESCE(manufacturer_name[1], '') AS manufacturer_name,
            COALESCE(route[1], '') AS route,
            has_boxed_warning,
            effective_time
        FROM drug_labels
        WHERE {where}
        ORDER BY generic_name_norm, effective_time DESC NULLS LAST
    """

    preview_rows = fetch_all(
        select_sql + " LIMIT %(limit)s",
        {**params, "limit": preview_limit},
    )
    for r in preview_rows:
        if r.get("effective_time"):
            r["effective_time"] = str(r["effective_time"])

    export_url = None
    export_meta = None
    truncated = total > preview_limit

    if total > export_threshold:
        all_rows = fetch_all(select_sql, params)
        for r in all_rows:
            if r.get("effective_time"):
                r["effective_time"] = str(r["effective_time"])
        meta = write_xlsx(
            all_rows,
            columns=[
                "label_id",
                "generic_name_norm",
                "brand_name",
                "manufacturer_name",
                "route",
                "has_boxed_warning",
                "effective_time",
            ],
            filename_prefix="search_drugs",
        )
        export_url = f"/downloads/{meta['filename']}"
        export_meta = meta

    return {
        "total_count": total,
        "truncated": truncated,
        "preview_limit": preview_limit,
        "preview_rows": preview_rows,
        "export_url": export_url,
        "export_meta": export_meta,
    }
