"""Resolve user text to generic_name_norm via LLM extraction + Postgres verification."""

from __future__ import annotations

import re

from services.db import fetch_one
from services.llm import complete, parse_json_response

EXTRACT_SYSTEM = """You are a pharmaceutical entity extractor. Extract the generic drug name from the user query. Return ONLY a JSON object with one field: generic_name. If no specific drug is mentioned, return {"generic_name": null}. Do not explain anything. Return JSON only."""


def normalize_name(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _extract_generic_name_llm(user_query: str) -> str | None:
    result = complete(EXTRACT_SYSTEM, user_query, json_mode=True)
    data = parse_json_response(result.text)
    raw = data.get("generic_name")
    if raw is None:
        return None
    if not isinstance(raw, str):
        return None
    normalized = normalize_name(raw)
    return normalized or None


def canonicalize_generic_name_norm(value: str) -> str | None:
    """Lowercase, trim, and map to canonical drug_products.generic_name_norm."""
    normalized = normalize_name(value)
    if not normalized:
        return None
    return verify_generic_name_norm(normalized)


def verify_generic_name_norm(normalized: str) -> str | None:
    """Return canonical generic_name_norm if it exists in drug_products."""
    row = fetch_one(
        """
        SELECT generic_name_norm
        FROM drug_products
        WHERE generic_name_norm = %(q)s
        LIMIT 1
        """,
        {"q": normalized},
    )
    if row:
        return row["generic_name_norm"]

    row = fetch_one(
        """
        SELECT generic_name_norm,
               GREATEST(
                   similarity(generic_name_norm, %(q)s),
                   similarity(display_name, %(q)s)
               ) AS score
        FROM drug_products
        WHERE generic_name_norm %% %(q)s
           OR display_name ILIKE %(like)s
        ORDER BY score DESC
        LIMIT 1
        """,
        {"q": normalized, "like": f"%{normalized}%"},
    )
    if row and row.get("score", 0) > 0.35:
        return row["generic_name_norm"]
    return None


def resolve_generic_name(user_query: str) -> str | None:
    """Extract drug name with the planner LLM, then verify against drug_products."""
    if not user_query or not user_query.strip():
        return None
    extracted = _extract_generic_name_llm(user_query)
    if not extracted:
        return None
    return verify_generic_name_norm(extracted)


def resolve_drug(query: str) -> str | None:
    """Alias for resolve_generic_name."""
    return resolve_generic_name(query)
