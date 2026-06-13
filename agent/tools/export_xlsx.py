"""Tool 5: write arbitrary rows to xlsx."""

from __future__ import annotations

from typing import Any

from services.xlsx_export import write_xlsx


def export_xlsx(
    *,
    rows: list[dict[str, Any]],
    columns: list[str] | None = None,
    filename_prefix: str = "export",
) -> dict[str, Any]:
    meta = write_xlsx(rows, columns=columns, filename_prefix=filename_prefix)
    return {
        **meta,
        "export_url": f"/downloads/{meta['filename']}",
    }
