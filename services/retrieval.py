"""Hybrid retrieval: dense (Qdrant) + keyword (Postgres FTS) fused with RRF,
then optionally reranked by the LLM. Degrades safely to dense-only on any error.

No schema changes: keyword search uses the existing GIN index
`idx_label_sections_content_fts` on label_sections.content, and representative
chunks come from label_chunks.
"""

from __future__ import annotations

import os
from typing import Any

from environment import load_env
from services import qdrant_service
from services.db import fetch_all
from services.llm import complete, parse_json_response

# Sections that are chunked + embedded (parity with Qdrant); keyword search is
# restricted to these so fused candidates always have a chunk to show.
_EMBEDDED_SECTIONS = [
    "warnings_and_cautions",
    "clinical_pharmacology",
    "adverse_reactions",
    "warnings",
    "drug_interactions",
    "boxed_warning",
    "indications_and_usage",
    "contraindications",
]

_RRF_K = 60


def _int_env(name: str, default: int) -> int:
    load_env()
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _candidate_pool() -> int:
    return _int_env("RETRIEVAL_CANDIDATES", 30)


def _hybrid_enabled() -> bool:
    load_env()
    return os.getenv("HYBRID_SEARCH_ENABLED", "true").strip().lower() != "false"


def _rerank_enabled() -> bool:
    load_env()
    return os.getenv("RERANK_ENABLED", "true").strip().lower() != "false"


def _default_score_threshold() -> float | None:
    load_env()
    raw = os.getenv("SEMANTIC_SCORE_THRESHOLD", "0.2").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Keyword (sparse) search over the existing FTS index
# ---------------------------------------------------------------------------


def _keyword_candidates(
    query: str,
    *,
    generic_name_norm: str | None,
    section_name: str | None,
    manufacturer_name: str | None,
    label_id: str | None,
    limit: int,
) -> list[dict[str, Any]]:
    sections = [section_name] if section_name else _EMBEDDED_SECTIONS
    clauses = [
        "to_tsvector('english', ls.content) @@ websearch_to_tsquery('english', %(q)s)",
        "ls.section_name = ANY(%(sections)s)",
    ]
    params: dict[str, Any] = {"q": query, "sections": sections, "limit": limit}
    if generic_name_norm:
        clauses.append("dl.generic_name_norm = %(generic)s")
        params["generic"] = generic_name_norm
    if manufacturer_name:
        clauses.append("dl.manufacturer_name @> ARRAY[%(manufacturer)s]::text[]")
        params["manufacturer"] = manufacturer_name
    if label_id:
        clauses.append("ls.label_id = %(label_id)s")
        params["label_id"] = label_id

    where = " AND ".join(clauses)
    section_rows = fetch_all(
        f"""
        SELECT ls.label_id, ls.section_name,
               ts_rank(to_tsvector('english', ls.content),
                       websearch_to_tsquery('english', %(q)s)) AS rank
        FROM label_sections ls
        JOIN drug_labels dl ON dl.id = ls.label_id
        WHERE {where}
        ORDER BY rank DESC
        LIMIT %(limit)s
        """,
        params,
    )
    if not section_rows:
        return []

    rank_by_pair = {
        (r["label_id"], r["section_name"]): float(r["rank"]) for r in section_rows
    }
    lids = list({r["label_id"] for r in section_rows})
    secs = list({r["section_name"] for r in section_rows})

    chunk_rows = fetch_all(
        """
        SELECT id::text AS chunk_id, label_id, section_name, chunk_index,
               left(content, 300) AS text_preview
        FROM label_chunks
        WHERE label_id = ANY(%(lids)s) AND section_name = ANY(%(secs)s)
        ORDER BY label_id, section_name, chunk_index
        """,
        {"lids": lids, "secs": secs},
    )

    # One representative chunk (lowest chunk_index) per matched (label, section).
    best_chunk: dict[tuple[str, str], dict[str, Any]] = {}
    for c in chunk_rows:
        pair = (c["label_id"], c["section_name"])
        if pair not in rank_by_pair:
            continue
        if pair not in best_chunk:
            best_chunk[pair] = c

    candidates = []
    for pair, chunk in best_chunk.items():
        candidates.append(
            {
                "chunk_id": chunk["chunk_id"],
                "label_id": chunk["label_id"],
                "section_name": chunk["section_name"],
                "chunk_index": chunk["chunk_index"],
                "text_preview": chunk["text_preview"],
                "score": None,
                "keyword_rank": rank_by_pair[pair],
            }
        )
    candidates.sort(key=lambda c: c["keyword_rank"], reverse=True)
    return candidates


# ---------------------------------------------------------------------------
# Fusion + rerank
# ---------------------------------------------------------------------------


def _reciprocal_rank_fusion(
    dense: list[dict[str, Any]], keyword: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    by_id: dict[str, dict[str, Any]] = {}

    for rank, hit in enumerate(dense):
        cid = hit.get("chunk_id")
        if not cid:
            continue
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank + 1)
        by_id.setdefault(cid, hit)

    for rank, hit in enumerate(keyword):
        cid = hit.get("chunk_id")
        if not cid:
            continue
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank + 1)
        # Prefer the dense version (richer payload) if we already have it.
        by_id.setdefault(cid, hit)

    ordered_ids = sorted(scores, key=lambda c: scores[c], reverse=True)
    fused = []
    for cid in ordered_ids:
        hit = dict(by_id[cid])
        hit["fusion_score"] = round(scores[cid], 6)
        fused.append(hit)
    return fused


def _llm_rerank(
    query: str, candidates: list[dict[str, Any]], limit: int
) -> list[dict[str, Any]]:
    if len(candidates) <= limit:
        return candidates

    listing = []
    for i, c in enumerate(candidates):
        preview = (c.get("text_preview") or "")[:300]
        listing.append(
            f"[{i}] drug={c.get('generic_name_norm') or '?'} "
            f"section={c.get('section_name') or '?'}: {preview}"
        )
    system = (
        "You rank FDA drug-label passages by how well they answer the user's "
        "question. Return ONLY JSON: {\"order\": [indices most relevant first]}. "
        "Include only passages that are actually relevant; drop irrelevant ones."
    )
    user = "Question: " + query + "\n\nPassages:\n" + "\n".join(listing)

    try:
        result = complete(system, user, json_mode=True)
        data = parse_json_response(result.text)
        order = data.get("order") or []
        seen: set[int] = set()
        ranked: list[dict[str, Any]] = []
        for idx in order:
            if isinstance(idx, int) and 0 <= idx < len(candidates) and idx not in seen:
                ranked.append(candidates[idx])
                seen.add(idx)
        # Backfill any not chosen (keeps recall if the model dropped too many).
        for i, c in enumerate(candidates):
            if i not in seen:
                ranked.append(c)
        return ranked
    except Exception:
        return candidates


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def hybrid_search(
    query: str,
    *,
    generic_name_norm: str | None = None,
    section_name: str | None = None,
    manufacturer_name: str | None = None,
    label_id: str | None = None,
    limit: int = 10,
    score_threshold: float | None = None,
    rerank: bool | None = None,
) -> list[dict[str, Any]]:
    """Return up to `limit` chunk hits, hybrid-fused and reranked.

    Hit shape matches qdrant_service.semantic_search:
    {score, chunk_id, label_id, generic_name_norm, manufacturer_name,
     section_name, text_preview, chunk_index}.
    """
    if score_threshold is None:
        score_threshold = _default_score_threshold()

    pool = max(limit, _candidate_pool())
    dense = qdrant_service.semantic_search(
        query,
        generic_name_norm=generic_name_norm,
        section_name=section_name,
        manufacturer_name=manufacturer_name,
        label_id=label_id,
        limit=pool,
        score_threshold=score_threshold,
    )

    candidates = dense
    if _hybrid_enabled():
        try:
            keyword = _keyword_candidates(
                query,
                generic_name_norm=generic_name_norm,
                section_name=section_name,
                manufacturer_name=manufacturer_name,
                label_id=label_id,
                limit=pool,
            )
            if keyword:
                candidates = _reciprocal_rank_fusion(dense, keyword)
        except Exception:
            candidates = dense

    # Fill metadata for keyword-only chunks so downstream fields are consistent.
    _fill_missing_metadata(candidates)

    do_rerank = _rerank_enabled() if rerank is None else rerank
    if do_rerank:
        candidates = _llm_rerank(query, candidates, limit)

    return candidates[:limit]


def _fill_missing_metadata(hits: list[dict[str, Any]]) -> None:
    from services.citations import fetch_labels_metadata

    need = [h["label_id"] for h in hits if not h.get("generic_name_norm") and h.get("label_id")]
    if not need:
        return
    meta = fetch_labels_metadata(list(dict.fromkeys(need)))
    for h in hits:
        if h.get("generic_name_norm"):
            continue
        m = meta.get(h.get("label_id")) or {}
        h["generic_name_norm"] = m.get("generic_name_norm")
        if not h.get("manufacturer_name"):
            h["manufacturer_name"] = m.get("manufacturer_name")
