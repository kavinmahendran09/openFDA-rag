"""Tool 7: guarded read-only SQL over the label catalog.

Lets the agent answer structured/relational questions it cannot express through the
fixed tools (counts, filters, joins, aggregates) by writing its own SELECT. Safety is
layered:

  1. Validation: must be a single SELECT/WITH statement; mutating keywords, multiple
     statements, sensitive tables (audit/PII), and system catalogs are rejected.
  2. Execution: runs in a READ-ONLY transaction with a statement timeout — Postgres
     physically blocks any write even if validation is bypassed.
  3. Output: row count capped and long text columns truncated for the LLM.

For full narrative text, the agent should take an `id` from the results and call
get_section_text / semantic_search rather than selecting huge `content` columns.
"""

from __future__ import annotations

import os
import re
from typing import Any

from environment import load_env
from services.db import run_readonly_query

# Mutating / dangerous keywords (word-bounded so column names like updated_at,
# set_id, offset are unaffected). Defense-in-depth on top of the read-only tx.
_FORBIDDEN = re.compile(
    r"\b("
    r"insert|update|delete|drop|alter|truncate|create|grant|revoke|merge|copy|"
    r"vacuum|analyze|reindex|cluster|call|do|lock|listen|notify|prepare|deallocate|"
    r"begin|commit|rollback|savepoint|set|reset|discard|refresh|import|"
    r"pg_sleep|pg_read_file|pg_ls_dir|lo_import|lo_export|dblink"
    r")\b",
    re.I,
)

# Tables/schemas the agent must never read (audit holds prior users' queries; system
# catalogs can leak structure/credentials).
_BLOCKED_REFS = re.compile(
    r"\b(agent_chat_log|pg_catalog|information_schema|pg_user|pg_shadow|pg_authid|pg_roles)\b"
    r"|\bpg_[a-z_]+\b",
    re.I,
)

_ALLOWED_START = re.compile(r"^\s*(with|select)\b", re.I)


def _max_rows() -> int:
    load_env()
    return int(os.getenv("SQL_QUERY_MAX_ROWS", "100"))


def _timeout_ms() -> int:
    load_env()
    return int(os.getenv("SQL_QUERY_TIMEOUT_MS", "5000"))


def _cell_cap() -> int:
    load_env()
    return int(os.getenv("SQL_QUERY_CELL_CHARS", "500"))


def _strip_trailing_semicolon(sql: str) -> str:
    return sql.strip().rstrip(";").strip()


def validate_sql(sql: str) -> str | None:
    """Return an error string if the query is unsafe, else None."""
    if not sql or not sql.strip():
        return "empty query"
    raw = sql.strip()

    # Reject stacked statements (allow a single optional trailing semicolon).
    if ";" in _strip_trailing_semicolon(raw):
        return "multiple statements are not allowed (single SELECT only)"

    body = _strip_trailing_semicolon(raw)
    if not _ALLOWED_START.match(body):
        return "only read-only SELECT (or WITH ... SELECT) queries are allowed"

    if _FORBIDDEN.search(body):
        return "query contains a forbidden (non-read-only) keyword"

    if _BLOCKED_REFS.search(body):
        return "query references a blocked table or system catalog"

    return None


def _shape_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cap = _cell_cap()
    shaped: list[dict[str, Any]] = []
    for row in rows:
        out: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, str) and len(v) > cap:
                out[k] = v[:cap] + "…[truncated]"
            elif isinstance(v, (list, tuple)):
                out[k] = [str(x) for x in v]
            elif hasattr(v, "isoformat"):
                out[k] = v.isoformat()
            else:
                out[k] = v
        shaped.append(out)
    return shaped


def sql_query(*, query: str) -> dict[str, Any]:
    error = validate_sql(query)
    if error:
        return {"ok": False, "error": error, "rows": [], "row_count": 0}

    body = _strip_trailing_semicolon(query)
    max_rows = _max_rows()
    try:
        rows = run_readonly_query(
            body, max_rows=max_rows + 1, timeout_ms=_timeout_ms()
        )
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "rows": [],
            "row_count": 0,
        }

    truncated = len(rows) > max_rows
    rows = rows[:max_rows]
    shaped = _shape_rows(rows)
    return {
        "ok": True,
        "row_count": len(shaped),
        "truncated": truncated,
        "columns": list(shaped[0].keys()) if shaped else [],
        "rows": shaped,
    }
