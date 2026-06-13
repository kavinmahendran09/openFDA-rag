"""PostgreSQL connection helpers (credentials from .env)."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Iterator

import psycopg
from psycopg.rows import dict_row

from environment import load_env


def _connect_kwargs() -> dict[str, Any]:
    load_env()
    if url := os.getenv("DATABASE_URL"):
        return {"conninfo": url}
    return {
        "host": os.getenv("POSTGRES_HOST", "localhost"),
        "port": int(os.getenv("POSTGRES_PORT", "5432")),
        "dbname": os.getenv("POSTGRES_DB", "openfda_rag"),
        "user": os.getenv("POSTGRES_USER", "postgres"),
        "password": os.getenv("POSTGRES_PASSWORD", ""),
    }


@contextmanager
def get_connection() -> Iterator[psycopg.Connection]:
    conn = psycopg.connect(
        **_connect_kwargs(),
        row_factory=dict_row,
        autocommit=False,
    )
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def fetch_one(sql: str, params: dict[str, Any] | tuple | None = None) -> dict[str, Any] | None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchone()


def fetch_all(sql: str, params: dict[str, Any] | tuple | None = None) -> list[dict[str, Any]]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return list(cur.fetchall())


def execute(sql: str, params: dict[str, Any] | tuple | None = None) -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)


def run_readonly_query(
    sql: str,
    params: dict[str, Any] | tuple | None = None,
    *,
    max_rows: int = 100,
    timeout_ms: int = 5000,
) -> list[dict[str, Any]]:
    """Execute a SELECT in a READ-ONLY transaction with a statement timeout.

    The read-only transaction is a hard guarantee: even if validation upstream is
    bypassed, Postgres physically rejects any write. Returns up to `max_rows` rows.
    """
    conn = psycopg.connect(**_connect_kwargs(), row_factory=dict_row, autocommit=False)
    try:
        conn.read_only = True
        with conn.cursor() as cur:
            # statement_timeout is an internal int (not user input); SET cannot be
            # parameterized, so it is coerced to int and inlined.
            cur.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
            cur.execute(sql, params)
            rows = cur.fetchmany(max_rows)
        conn.rollback()
        return list(rows)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
