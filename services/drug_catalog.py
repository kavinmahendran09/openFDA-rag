"""Canonical drug name lookup for tools (no LLM)."""

from __future__ import annotations

from services.drug_resolver import canonicalize_generic_name_norm, normalize_name

__all__ = ["canonicalize_generic_name_norm", "normalize_name", "resolve_generic_arg"]


def resolve_generic_arg(value: str | None) -> tuple[str | None, str | None]:
    """
    Normalize a planner-supplied generic name for DB/Qdrant lookups.
    Returns (canonical_name, error_message).
    """
    if not value or not str(value).strip():
        return None, None
    canonical = canonicalize_generic_name_norm(str(value))
    if canonical:
        return canonical, None
    return None, f"Drug not found in catalog: {value}"
