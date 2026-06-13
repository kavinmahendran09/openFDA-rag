"""Tool 4: full section text from Postgres."""

from __future__ import annotations

from typing import Any

from services.db import fetch_one

ALLOWED_SECTIONS = frozenset(
    {
        "warnings_and_cautions",
        "clinical_pharmacology",
        "adverse_reactions",
        "warnings",
        "drug_interactions",
        "boxed_warning",
        "indications_and_usage",
        "contraindications",
        "use_in_specific_populations",
        "dosage_and_administration",
        "overdosage",
        "pediatric_use",
        "geriatric_use",
        "description",
        "how_supplied",
    }
)


def get_section_text(*, label_id: str, section_name: str) -> dict[str, Any]:
    if section_name not in ALLOWED_SECTIONS:
        return {
            "found": False,
            "error": f"section_name not allowed: {section_name}",
            "allowed": sorted(ALLOWED_SECTIONS),
        }
    row = fetch_one(
        """
        SELECT ls.label_id, ls.section_name, ls.content, ls.char_count,
               dl.manufacturer_name, dl.generic_name_norm
        FROM label_sections ls
        JOIN drug_labels dl ON dl.id = ls.label_id
        WHERE ls.label_id = %(label_id)s AND ls.section_name = %(section_name)s
        """,
        {"label_id": label_id, "section_name": section_name},
    )
    if not row:
        return {"found": False, "label_id": label_id, "section_name": section_name}
    content = row["content"] or ""
    return {
        "found": True,
        "label_id": row["label_id"],
        "section_name": row["section_name"],
        "char_count": row["char_count"],
        "manufacturer_name": (row["manufacturer_name"] or [None])[0]
        if isinstance(row["manufacturer_name"], list)
        else row["manufacturer_name"],
        "generic_name_norm": row["generic_name_norm"],
        "content": content,
        "content_preview": content[:2000] + ("…" if len(content) > 2000 else ""),
    }
