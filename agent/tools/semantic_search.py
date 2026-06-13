"""Tool 2: Qdrant semantic search — single drug or cross-drug (no generic filter)."""

from __future__ import annotations

import os
from typing import Any

from environment import load_env
from services import retrieval
from services.db import fetch_all
from services.drug_catalog import resolve_generic_arg
from services.citations import citations_for_label_ids, fetch_labels_metadata
from services.xlsx_export import write_xlsx


def _hydrate_full_chunk_text(hits: list[dict[str, Any]]) -> None:
    """Qdrant only stores a 300-char preview; fetch full chunk text from Postgres.

    Sets hit['text'] to the full label_chunks.content (falling back to the preview).
    """
    chunk_ids = [h.get("chunk_id") for h in hits if h.get("chunk_id")]
    by_id: dict[str, str] = {}
    if chunk_ids:
        rows = fetch_all(
            "SELECT id::text AS id, content FROM label_chunks WHERE id = ANY(%(ids)s::uuid[])",
            {"ids": chunk_ids},
        )
        by_id = {r["id"]: r["content"] for r in rows}
    for h in hits:
        h["text"] = by_id.get(h.get("chunk_id")) or h.get("text_preview") or ""


def _scalar_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, list):
        parts = [str(v).strip() for v in value if v is not None and str(v).strip()]
        return parts[0] if len(parts) == 1 else ", ".join(parts) if parts else None
    s = str(value).strip()
    return s or None


def _cross_drug_limit() -> int:
    load_env()
    return int(os.getenv("CROSS_DRUG_SEARCH_LIMIT", "40"))


def _cross_drug_export_cap() -> int:
    load_env()
    return int(os.getenv("CROSS_DRUG_EXPORT_CAP", "500"))


def _score_threshold() -> float | None:
    load_env()
    raw = os.getenv("SEMANTIC_SCORE_THRESHOLD", "").strip()
    if not raw:
        return None
    return float(raw)


def _dedupe_cross_drug(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per DRUG (generic_name_norm), preserving the incoming rank order.

    Hits arrive already ordered best-first (rerank / fusion), so keeping the first
    occurrence per drug gives diverse, relevance-ordered discovery results. Falls
    back to label_id when a generic name is missing.
    """
    seen: set[str] = set()
    ordered: list[dict[str, Any]] = []
    for hit in hits:
        key = (hit.get("generic_name_norm") or hit.get("label_id") or "").strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        ordered.append(hit)
    return ordered


def _enrich_drug_rows(deduped: list[dict[str, Any]]) -> list[dict[str, Any]]:
    label_ids = [h["label_id"] for h in deduped if h.get("label_id")]
    meta = fetch_labels_metadata(label_ids)
    rows: list[dict[str, Any]] = []
    for hit in deduped:
        lid = hit["label_id"]
        m = meta.get(lid, {})
        rows.append(
            {
                "label_id": lid,
                "generic_name_norm": _scalar_str(
                    hit.get("generic_name_norm") or m.get("generic_name_norm")
                ),
                "manufacturer_name": _scalar_str(
                    hit.get("manufacturer_name") or m.get("manufacturer_name")
                ),
                "section_name": hit.get("section_name"),
                "score": round(float(hit.get("score") or 0), 4),
                "text_preview": hit.get("text_preview"),
                "text": hit.get("text") or hit.get("text_preview"),
                "dailymed_url": m.get("dailymed_url"),
                "api_url": m.get("api_url"),
                "effective_time": m.get("effective_time"),
                "has_boxed_warning": m.get("has_boxed_warning"),
            }
        )
    return rows


def _empty_result(*, cross_drug: bool, error: str) -> dict[str, Any]:
    return {
        "error": error,
        "cross_drug": cross_drug,
        "count": 0,
        "results": [],
        "preview_rows": [],
        "citations": [],
        "export_url": None,
    }


def semantic_search(
    *,
    query: str,
    generic_name_norm: str | None = None,
    section_name: str | None = None,
    manufacturer_name: str | None = None,
    label_id: str | None = None,
    limit: int | None = None,
    cross_drug: bool = False,
) -> dict[str, Any]:
    load_env()
    if not query or not query.strip():
        return _empty_result(cross_drug=cross_drug, error="query is required")

    scoped = bool(generic_name_norm or label_id or manufacturer_name)
    if not cross_drug and not scoped:
        return _empty_result(
            cross_drug=False,
            error=(
                "semantic_search requires cross_drug=true for discovery across all labels, "
                "or generic_name_norm / label_id / manufacturer_name to scope the search"
            ),
        )

    if generic_name_norm:
        canonical, drug_error = resolve_generic_arg(generic_name_norm)
        if drug_error:
            return _empty_result(cross_drug=cross_drug, error=drug_error)
        generic_name_norm = canonical

    if cross_drug:
        generic_name_norm = None
        label_id = None
        limit = limit or _cross_drug_limit()
    elif limit is None:
        limit = int(os.getenv("SEMANTIC_SEARCH_LIMIT", "10"))

    hits = retrieval.hybrid_search(
        query,
        generic_name_norm=generic_name_norm,
        section_name=section_name,
        manufacturer_name=manufacturer_name,
        label_id=label_id,
        limit=limit,
        score_threshold=_score_threshold(),
    )

    _hydrate_full_chunk_text(hits)

    if not cross_drug:
        return {
            "cross_drug": False,
            "count": len(hits),
            "results": hits,
        }

    deduped = _dedupe_cross_drug(hits)
    drug_rows = _enrich_drug_rows(deduped)
    preview_limit = int(os.getenv("SEARCH_PREVIEW_LIMIT", "10"))
    # Table preview drops the full `text` (kept in `drugs` for the LLM) to avoid huge cells.
    preview_rows = [
        {k: v for k, v in row.items() if k != "text"}
        for row in drug_rows[:preview_limit]
    ]

    export_url = None
    export_meta = None
    if drug_rows:
        export_rows = drug_rows[: _cross_drug_export_cap()]
        export_meta = write_xlsx(
            export_rows,
            columns=[
                "generic_name_norm",
                "manufacturer_name",
                "section_name",
                "score",
                "text_preview",
                "dailymed_url",
                "label_id",
            ],
            filename_prefix="cross_drug_search",
        )
        export_url = f"/downloads/{export_meta['filename']}"

    citation_list = citations_for_label_ids(
        [r["label_id"] for r in drug_rows],
        section_name=section_name,
        manufacturer_by_label={
            r["label_id"]: r.get("manufacturer_name") or "" for r in drug_rows
        },
    )

    return {
        "cross_drug": True,
        "query": query,
        "section_name": section_name,
        "chunk_count": len(hits),
        "unique_drug_count": len(drug_rows),
        "truncated": len(drug_rows) > preview_limit,
        "preview_limit": preview_limit,
        "preview_rows": preview_rows,
        "drugs": drug_rows,
        "results": hits,
        "citations": citation_list,
        "export_url": export_url,
        "export_meta": export_meta,
    }
