"""Read/write agent_chat_log (one row per question)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from psycopg.types.json import Jsonb

from services.db import get_connection


class ChatAudit:
    def __init__(self, log_id: uuid.UUID | None = None) -> None:
        self.log_id = log_id or uuid.uuid4()
        self._seq = 0
        self.started_at = datetime.now(timezone.utc)

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def start(self, user_query: str, request_metadata: dict[str, Any] | None = None) -> uuid.UUID:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO agent_chat_log (
                        id, user_query, request_metadata, status, started_at
                    ) VALUES (%s, %s, %s, 'running', %s)
                    """,
                    (
                        self.log_id,
                        user_query,
                        Jsonb(request_metadata or {}),
                        self.started_at,
                    ),
                )
        self.append_event("run_started", phase="init", input={"query": user_query})
        return self.log_id

    def append_event(
        self,
        event_type: str,
        *,
        phase: str = "execute",
        tool_name: str | None = None,
        llm_role: str | None = None,
        input: dict[str, Any] | None = None,
        output: dict[str, Any] | None = None,
        text_content: str | None = None,
        duration_ms: int | None = None,
        status: str = "ok",
        error: str | None = None,
    ) -> None:
        event = {
            "seq": self._next_seq(),
            "event_type": event_type,
            "phase": phase,
            "at": datetime.now(timezone.utc).isoformat(),
            "tool_name": tool_name,
            "llm_role": llm_role,
            "input": input or {},
            "output": output or {},
            "text_content": text_content,
            "duration_ms": duration_ms,
            "status": status,
            "error": error,
        }
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE agent_chat_log
                    SET event_timeline = event_timeline || %s::jsonb
                    WHERE id = %s
                    """,
                    (Jsonb([event]), self.log_id),
                )

    def patch(self, **fields: Any) -> None:
        if not fields:
            return
        cols = []
        vals: list[Any] = []
        for key, value in fields.items():
            cols.append(f"{key} = %s")
            if isinstance(value, (dict, list)):
                vals.append(Jsonb(value))
            else:
                vals.append(value)
        vals.append(self.log_id)
        sql = f"UPDATE agent_chat_log SET {', '.join(cols)} WHERE id = %s"
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, vals)

    def append_tool_result(self, entry: dict[str, Any]) -> None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE agent_chat_log
                    SET tool_results = tool_results || %s::jsonb,
                        tool_call_count = tool_call_count + 1,
                        tool_success_count = tool_success_count + CASE WHEN %s = 'ok' THEN 1 ELSE 0 END,
                        tool_error_count = tool_error_count + CASE WHEN %s = 'error' THEN 1 ELSE 0 END
                    WHERE id = %s
                    """,
                    (
                        Jsonb([entry]),
                        entry.get("status", "ok"),
                        entry.get("status", "ok"),
                        self.log_id,
                    ),
                )

    def append_worker_summary(self, entry: dict[str, Any]) -> None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE agent_chat_log
                    SET worker_summaries = worker_summaries || %s::jsonb,
                        worker_llm_count = worker_llm_count + 1
                    WHERE id = %s
                    """,
                    (Jsonb([entry]), self.log_id),
                )

    def finish(
        self,
        *,
        status: str,
        final_answer: str | None,
        response_json: dict[str, Any],
        duration_ms: int,
        error_message: str | None = None,
        error_detail: dict[str, Any] | None = None,
        **extra: Any,
    ) -> None:
        completed = datetime.now(timezone.utc)
        self.append_event(
            "run_completed" if status == "completed" else "run_failed",
            phase="respond",
            output={"duration_ms": duration_ms},
            status=status,
            error=error_message,
        )
        fields = {
            "status": status,
            "completed_at": completed,
            "duration_ms": duration_ms,
            "final_answer": final_answer,
            "response_json": response_json,
            "error_message": error_message,
            "error_detail": error_detail,
            **extra,
        }
        self.patch(**fields)
