"""Audit log read endpoints backed by agent_chat_log."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from services.db import fetch_all, fetch_one

router = APIRouter(prefix="/audit", tags=["audit"])


class AuditLogSummary(BaseModel):
    id: str
    user_query: str
    status: str
    started_at: str | None = None
    completed_at: str | None = None
    duration_ms: int | None = None
    resolved_generic_name_norm: str | None = None
    step_count: int = 0
    tool_call_count: int = 0
    tool_success_count: int = 0
    tool_error_count: int = 0
    table_created: bool = False
    table_type: str | None = None
    table_row_count: int | None = None
    export_created: bool = False
    export_url: str | None = None
    final_answer: str | None = None
    response_json: dict[str, Any] | None = None
    error_message: str | None = None


class AuditLogListResponse(BaseModel):
    items: list[AuditLogSummary]
    total: int
    limit: int
    offset: int


class AuditLogDetail(AuditLogSummary):
    request_metadata: dict[str, Any] = Field(default_factory=dict)
    preflight: dict[str, Any] | None = None
    plan_json: dict[str, Any] | None = None
    plan_raw_text: str | None = None
    plan_model: str | None = None
    plan_duration_ms: int | None = None
    plan_token_usage: dict[str, Any] | None = None
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    worker_summaries: list[dict[str, Any]] = Field(default_factory=list)
    event_timeline: list[dict[str, Any]] = Field(default_factory=list)
    synthesis_raw_text: str | None = None
    synthesis_model: str | None = None
    synthesis_duration_ms: int | None = None
    synthesis_token_usage: dict[str, Any] | None = None
    response_json: dict[str, Any] | None = None
    comparison_table: dict[str, Any] | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    error_detail: dict[str, Any] | None = None
    llm_call_count: int = 0
    worker_llm_count: int = 0


def _serialize_row(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in row.items():
        if value is None:
            out[key] = None
        elif key == "id":
            out[key] = str(value)
        elif hasattr(value, "isoformat"):
            out[key] = value.isoformat()
        else:
            out[key] = value
    return out


@router.get("/logs", response_model=AuditLogListResponse)
def list_audit_logs(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    status: str | None = Query(default=None),
) -> AuditLogListResponse:
    where = ""
    params: list[Any] = []
    if status:
        where = "WHERE status = %s"
        params.append(status)

    count_row = fetch_one(
        f"SELECT COUNT(*) AS total FROM agent_chat_log {where}",
        tuple(params) if params else None,
    )
    total = int(count_row["total"]) if count_row else 0

    params.extend([limit, offset])
    rows = fetch_all(
        f"""
        SELECT
            id, user_query, status, started_at, completed_at, duration_ms,
            resolved_generic_name_norm, step_count, tool_call_count,
            tool_success_count, tool_error_count, table_created, table_type,
            table_row_count, export_created, export_url, final_answer,
            response_json, error_message
        FROM agent_chat_log
        {where}
        ORDER BY started_at DESC
        LIMIT %s OFFSET %s
        """,
        tuple(params),
    )

    items = [AuditLogSummary(**_serialize_row(r)) for r in rows]
    return AuditLogListResponse(items=items, total=total, limit=limit, offset=offset)


@router.get("/logs/{log_id}", response_model=AuditLogDetail)
def get_audit_log(log_id: str) -> AuditLogDetail:
    row = fetch_one(
        """
        SELECT *
        FROM agent_chat_log
        WHERE id = %s
        """,
        (log_id,),
    )
    if not row:
        raise HTTPException(status_code=404, detail="Audit log not found")
    return AuditLogDetail(**_serialize_row(row))
