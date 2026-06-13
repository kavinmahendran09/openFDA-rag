"""Write xlsx files to exports/."""

from __future__ import annotations

import os
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any

from openpyxl import Workbook

from environment import ROOT, load_env


def exports_dir() -> Path:
    load_env()
    path = Path(os.getenv("EXPORTS_DIR", str(ROOT / "exports")))
    path.mkdir(parents=True, exist_ok=True)
    return path


def cell_value(value: Any) -> str | int | float | bool | None:
    """Coerce Postgres arrays / nested values into Excel-safe scalars."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, list):
        parts = [str(v).strip() for v in value if v is not None and str(v).strip()]
        return ", ".join(parts) if parts else None
    if isinstance(value, dict):
        return str(value)
    return str(value)


def write_xlsx(
    rows: list[dict[str, Any]],
    *,
    columns: list[str] | None = None,
    filename_prefix: str = "export",
) -> dict[str, Any]:
    if not rows:
        columns = columns or []
    elif columns is None:
        columns = list(rows[0].keys())

    out_dir = exports_dir()
    export_id = str(uuid.uuid4())
    filename = f"{filename_prefix}_{export_id[:8]}.xlsx"
    path = out_dir / filename

    wb = Workbook(write_only=True)
    ws = wb.create_sheet("data")
    ws.append(columns)
    for row in rows:
        ws.append([cell_value(row.get(c)) for c in columns])
    wb.save(path)

    return {
        "export_id": export_id,
        "filename": filename,
        "relative_path": str(path.relative_to(ROOT)),
        "absolute_path": str(path),
        "row_count": len(rows),
    }
