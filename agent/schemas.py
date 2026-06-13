"""API request/response models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=8000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TablePayload(BaseModel):
    type: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    total_count: int | None = None
    preview_limit: int | None = None
    truncated: bool = False


class ChatResponse(BaseModel):
    answer: str
    log_id: str | None = None
    preflight: dict[str, Any] | None = None
    table: TablePayload | None = None
    export_url: str | None = None
    export_row_count: int | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    plan: dict[str, Any] | None = None
    duration_ms: int | None = None
