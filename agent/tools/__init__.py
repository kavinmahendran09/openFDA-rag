"""Agent tools."""

from agent.tools.create_comparison_table import create_comparison_table
from agent.tools.export_xlsx import export_xlsx
from agent.tools.get_section_text import get_section_text
from agent.tools.preflight_check import preflight_check
from agent.tools.search_drugs import search_drugs
from agent.tools.semantic_search import semantic_search
from agent.tools.sql_query import sql_query

TOOL_REGISTRY = {
    "preflight_check": preflight_check,
    "semantic_search": semantic_search,
    "search_drugs": search_drugs,
    "get_section_text": get_section_text,
    "export_xlsx": export_xlsx,
    "create_comparison_table": create_comparison_table,
    "sql_query": sql_query,
}
