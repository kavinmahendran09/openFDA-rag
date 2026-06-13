"""Tool 1: manufacturer count and metadata for a generic drug."""

from __future__ import annotations

from typing import Any

from services.db import fetch_one
from services.drug_catalog import resolve_generic_arg


def preflight_check(*, generic_name_norm: str) -> dict[str, Any]:
    canonical, drug_error = resolve_generic_arg(generic_name_norm)
    if drug_error:
        return {
            "found": False,
            "generic_name_norm": generic_name_norm,
            "manufacturer_count": 0,
            "manufacturers": [],
            "preflight_mode": "not_found",
            "error": drug_error,
        }
    generic_name_norm = canonical

    row = fetch_one(
        """
        SELECT
            generic_name_norm,
            display_name,
            manufacturer_count,
            manufacturers,
            label_count,
            has_any_boxed_warning,
            latest_effective_time,
            CASE
                WHEN manufacturer_count > 1 THEN 'multi_manufacturer'
                WHEN manufacturer_count = 1 THEN 'single_manufacturer'
                ELSE 'unknown'
            END AS preflight_mode
        FROM drug_products
        WHERE generic_name_norm = %(generic_name_norm)s
        """,
        {"generic_name_norm": generic_name_norm},
    )
    if not row:
        return {
            "found": False,
            "generic_name_norm": generic_name_norm,
            "manufacturer_count": 0,
            "manufacturers": [],
            "preflight_mode": "not_found",
        }
    out = dict(row)
    out["found"] = True
    if out.get("latest_effective_time"):
        out["latest_effective_time"] = str(out["latest_effective_time"])
    return out
