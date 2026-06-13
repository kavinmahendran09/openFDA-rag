"""OpenAI-style function specs for the agent loop + compaction of results for the LLM.

The LLM uses these schemas to decide which tools to call. Execution is handled by
agent.tools.TOOL_REGISTRY; the tools themselves validate and canonicalize inputs.
"""

from __future__ import annotations

from typing import Any

from agent.tools.get_section_text import ALLOWED_SECTIONS

# Sections embedded in Qdrant (semantic_search can only filter on these).
EMBEDDED_SECTIONS = [
    "adverse_reactions",
    "contraindications",
    "drug_interactions",
    "warnings_and_cautions",
    "indications_and_usage",
    "boxed_warning",
    "clinical_pharmacology",
    "warnings",
]

# Sections stored in Postgres label_sections (comparison / full-text retrieval).
ALL_SECTIONS = sorted(ALLOWED_SECTIONS)


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "preflight_check",
            "description": (
                "Look up a single generic drug in the catalog: how many manufacturers "
                "have a label, whether any has a boxed warning, latest label date. "
                "Call this FIRST for any question about a specific named drug — the "
                "manufacturer_count tells you whether to build a comparison table "
                "(multiple manufacturers) or do a simple search (one)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "generic_name_norm": {
                        "type": "string",
                        "description": "Generic drug name, e.g. 'naproxen' or 'metformin'.",
                    }
                },
                "required": ["generic_name_norm"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_comparison_table",
            "description": (
                "Build a per-manufacturer comparison of one section for ONE drug. "
                "Fetches the full section text for each manufacturer's latest label and "
                "summarizes each in parallel. Use this for section-level clinical "
                "questions (side effects, contraindications, interactions, warnings, "
                "indications) when preflight_check shows more than one manufacturer. "
                "Returns rich structured rows, citations, and a downloadable xlsx."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "generic_name_norm": {
                        "type": "string",
                        "description": "Generic drug name (lowercase).",
                    },
                    "section_name": {
                        "type": "string",
                        "enum": ALL_SECTIONS,
                        "description": "SPL section to compare across manufacturers.",
                    },
                    "max_manufacturers": {
                        "type": "integer",
                        "description": "Optional cap on manufacturers (default 5).",
                    },
                },
                "required": ["generic_name_norm", "section_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "semantic_search",
            "description": (
                "Vector search over label section text in Qdrant. Two modes: "
                "(1) scoped to one drug — pass generic_name_norm (and optionally "
                "section_name) for a quick lookup of one product; "
                "(2) cross-drug discovery — set cross_drug=true with a section_name to "
                "find which drugs match a clinical criterion (e.g. 'contraindicated in "
                "renal impairment'). Returns matching chunks (and a drug list + xlsx in "
                "cross-drug mode)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language search text.",
                    },
                    "generic_name_norm": {
                        "type": "string",
                        "description": "Scope to one drug. Omit for cross-drug discovery.",
                    },
                    "section_name": {
                        "type": "string",
                        "enum": EMBEDDED_SECTIONS,
                        "description": "Restrict to one embedded section.",
                    },
                    "manufacturer_name": {
                        "type": "string",
                        "description": "Optional manufacturer filter.",
                    },
                    "label_id": {
                        "type": "string",
                        "description": "Optional specific label id filter.",
                    },
                    "cross_drug": {
                        "type": "boolean",
                        "description": "True to search across ALL drugs (discovery).",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max results.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_drugs",
            "description": (
                "Structured metadata filter over the drug catalog (NOT semantic). Use "
                "ONLY for questions answerable purely by columns: manufacturer, "
                "pharmacologic class, or route of administration. At least one filter is "
                "required. Returns a preview + total count, and an xlsx when large. "
                "IMPORTANT: has_boxed_warning is a coarse yes/no flag meaning 'has SOME "
                "boxed warning' (~12k drugs) — it does NOT filter by what the warning is "
                "about. For 'boxed warning about cardiovascular/liver/etc. risk' or any "
                "clinical-topic question, use semantic_search on the boxed_warning "
                "section instead. Only use has_boxed_warning as a secondary filter "
                "alongside other criteria."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "manufacturer": {"type": "string"},
                    "generic_name_norm": {"type": "string"},
                    "pharm_class": {
                        "type": "string",
                        "description": "Established pharmacologic class or mechanism.",
                    },
                    "route": {
                        "type": "string",
                        "description": "Route of administration, e.g. 'ORAL'.",
                    },
                    "has_boxed_warning": {"type": "boolean"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_section_text",
            "description": (
                "Fetch the full verbatim text of one section for one specific label "
                "(by label_id). Use when you already know the label_id (e.g. from a "
                "previous tool result) and need the complete section, not a summary."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "label_id": {"type": "string"},
                    "section_name": {
                        "type": "string",
                        "enum": ALL_SECTIONS,
                    },
                },
                "required": ["label_id", "section_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sql_query",
            "description": (
                "Run a READ-ONLY SQL SELECT over the drug-label database for relational "
                "questions the other tools can't express: counts, aggregates, GROUP BY, "
                "joins, filters by array columns, date ranges, etc. Only SELECT/WITH is "
                "allowed (writes, DDL, multiple statements, and audit/system tables are "
                "rejected). Do NOT select large text columns (label_sections.content, "
                "label_chunks.content) — instead select ids, then call get_section_text "
                "or semantic_search for the narrative text. Results are row-capped and "
                "long cells truncated. See the database schema in the system prompt."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A single read-only SQL SELECT statement.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "export_xlsx",
            "description": (
                "Write arbitrary rows to a downloadable xlsx file. Most tools already "
                "export automatically; only use this to export custom assembled rows."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "rows": {
                        "type": "array",
                        "items": {"type": "object"},
                    },
                    "columns": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "filename_prefix": {"type": "string"},
                },
                "required": ["rows"],
            },
        },
    },
]


_MAX_SECTION_CHARS = 16000
_MAX_CHUNK_CHARS = 6000
_MAX_CROSS_DRUG_CHARS = 1500


def _clip(text: Any, limit: int) -> str | None:
    if not text:
        return text
    s = str(text)
    return s if len(s) <= limit else s[:limit] + "…[truncated]"


def compact_result_for_llm(tool_name: str, result: Any) -> Any:
    """Trim a tool result to what the model needs, bounding token usage."""
    if not isinstance(result, dict):
        return result

    if result.get("error"):
        return {"error": result["error"]}

    if tool_name == "preflight_check":
        return {
            k: result.get(k)
            for k in (
                "found",
                "generic_name_norm",
                "display_name",
                "manufacturer_count",
                "manufacturers",
                "label_count",
                "has_any_boxed_warning",
                "latest_effective_time",
                "preflight_mode",
            )
        }

    if tool_name == "semantic_search":
        if result.get("cross_drug"):
            drugs = result.get("drugs") or result.get("preview_rows") or []
            return {
                "cross_drug": True,
                "unique_drug_count": result.get("unique_drug_count"),
                "truncated": result.get("truncated"),
                "export_url": result.get("export_url"),
                "drugs": [
                    {
                        "generic_name_norm": d.get("generic_name_norm"),
                        "manufacturer_name": d.get("manufacturer_name"),
                        "section_name": d.get("section_name"),
                        "score": d.get("score"),
                        "dailymed_url": d.get("dailymed_url"),
                        # Full matched section text (bounded), not just a 300-char preview.
                        "text": _clip(
                            d.get("text") or d.get("text_preview"),
                            _MAX_CROSS_DRUG_CHARS,
                        ),
                    }
                    for d in drugs
                ],
            }
        hits = result.get("results") or []
        return {
            "cross_drug": False,
            "count": result.get("count"),
            "results": [
                {
                    "label_id": h.get("label_id"),
                    "generic_name_norm": h.get("generic_name_norm"),
                    "manufacturer_name": h.get("manufacturer_name"),
                    "section_name": h.get("section_name"),
                    "score": h.get("score"),
                    # Full matched chunk text (bounded), not just a 300-char preview.
                    "text": _clip(
                        h.get("text") or h.get("text_preview"), _MAX_CHUNK_CHARS
                    ),
                }
                for h in hits
            ],
        }

    if tool_name == "search_drugs":
        return {
            "total_count": result.get("total_count"),
            "truncated": result.get("truncated"),
            "preview_rows": result.get("preview_rows"),
            "export_url": result.get("export_url"),
        }

    if tool_name == "get_section_text":
        return {
            "found": result.get("found"),
            "label_id": result.get("label_id"),
            "section_name": result.get("section_name"),
            "manufacturer_name": result.get("manufacturer_name"),
            "generic_name_norm": result.get("generic_name_norm"),
            "content": _clip(result.get("content") or "", _MAX_SECTION_CHARS),
        }

    if tool_name == "create_comparison_table":
        return {
            "ok": result.get("ok"),
            "error": result.get("error"),
            "generic_name_norm": result.get("generic_name_norm"),
            "section_name": result.get("section_name"),
            "manufacturer_count": result.get("manufacturer_count"),
            "rows": [
                {
                    "rank": r.get("rank"),
                    "manufacturer_name": r.get("manufacturer_name"),
                    "summary": r.get("summary"),
                }
                for r in (result.get("rows") or [])
            ],
            "export_url": result.get("export_url"),
        }

    if tool_name == "export_xlsx":
        return {
            "filename": result.get("filename"),
            "export_url": result.get("export_url"),
            "row_count": result.get("row_count"),
        }

    if tool_name == "sql_query":
        return {
            "ok": result.get("ok"),
            "error": result.get("error"),
            "row_count": result.get("row_count"),
            "truncated": result.get("truncated"),
            "columns": result.get("columns"),
            "rows": result.get("rows"),
        }

    return result
