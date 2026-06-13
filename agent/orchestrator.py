"""Agentic tool-calling loop: the LLM calls tools, reads results, and iterates
until it can answer. No hardcoded query routing — strategy lives in the prompt and
robustness lives in the tools."""

from __future__ import annotations

import os
import time
from typing import Any

from agent.audit import ChatAudit
from agent.prompts import AGENT_SYSTEM
from agent.schemas import ChatRequest, ChatResponse, TablePayload
from agent.tool_schemas import TOOL_SCHEMAS, compact_result_for_llm
from agent.tools import TOOL_REGISTRY
from environment import load_env
from services.citations import build_citation, fetch_labels_metadata, merge_citations
from services.llm import (
    AgentTurn,
    ToolCall,
    assistant_message_from_turn,
    run_agent_turn,
    tool_message,
)


def _max_iterations() -> int:
    load_env()
    return int(os.getenv("AGENT_MAX_ITERATIONS", "8"))


class _Artifacts:
    """Accumulates the table / citations / export surfaced to the API client."""

    def __init__(self) -> None:
        self.preflight: dict[str, Any] | None = None
        self.table: TablePayload | None = None
        self.export_url: str | None = None
        self.export_row_count: int | None = None
        self.citations: list[dict[str, Any]] = []


def run_chat(request: ChatRequest) -> ChatResponse:
    audit = ChatAudit()
    audit.start(request.query, request.metadata)
    t0 = time.perf_counter()

    artifacts = _Artifacts()
    executed_steps: list[dict[str, Any]] = []
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM},
        {"role": "user", "content": request.query},
    ]
    llm_calls = 0
    final_answer: str | None = None
    final_model: str | None = None

    try:
        max_iters = _max_iterations()
        for iteration in range(max_iters):
            force_answer = iteration == max_iters - 1
            t_turn = time.perf_counter()
            turn: AgentTurn = run_agent_turn(
                messages,
                TOOL_SCHEMAS,
                tool_choice="none" if force_answer else "auto",
            )
            turn_ms = int((time.perf_counter() - t_turn) * 1000)
            llm_calls += 1
            audit.append_event(
                "llm_response",
                phase="agent",
                llm_role="agent",
                text_content=turn.text,
                duration_ms=turn_ms,
                output={
                    "iteration": iteration + 1,
                    "tool_calls": [
                        {"name": tc.name, "arguments": tc.arguments}
                        for tc in turn.tool_calls
                    ],
                    "token_usage": turn.token_usage,
                },
            )

            if not turn.tool_calls:
                final_answer = turn.text or ""
                final_model = turn.model
                break

            messages.append(assistant_message_from_turn(turn))

            for tc in turn.tool_calls:
                result = _execute_tool(tc, audit, executed_steps)
                _collect_artifacts(tc.name, result, artifacts, audit)
                messages.append(
                    tool_message(tc, compact_result_for_llm(tc.name, result))
                )
        else:
            final_answer = final_answer or ""

        if final_answer is None:
            final_answer = ""

        plan_snapshot = {"steps": executed_steps, "iterations": llm_calls}
        audit.patch(
            plan_json=plan_snapshot,
            step_count=len(executed_steps),
            llm_call_count=llm_calls,
            preflight=artifacts.preflight,
            final_answer=final_answer,
            synthesis_model=final_model,
            synthesis_raw_text=final_answer,
        )

        duration_ms = int((time.perf_counter() - t0) * 1000)
        response = ChatResponse(
            answer=final_answer,
            log_id=str(audit.log_id),
            preflight=artifacts.preflight,
            table=artifacts.table,
            export_url=artifacts.export_url,
            export_row_count=artifacts.export_row_count,
            citations=artifacts.citations,
            plan=plan_snapshot,
            duration_ms=duration_ms,
        )
        audit.finish(
            status="completed",
            final_answer=final_answer,
            response_json=response.model_dump(),
            duration_ms=duration_ms,
            citations=artifacts.citations,
        )
        return response

    except Exception as exc:
        duration_ms = int((time.perf_counter() - t0) * 1000)
        error_message = str(exc)
        err_detail = (
            f"{type(exc).__name__}: {error_message}"
            if error_message
            else type(exc).__name__
        )
        response = ChatResponse(
            answer=(
                "Sorry, something went wrong while processing your question: "
                f"{err_detail}"
            ),
            log_id=str(audit.log_id),
            preflight=artifacts.preflight,
            duration_ms=duration_ms,
        )
        audit.finish(
            status="failed",
            final_answer=response.answer,
            response_json=response.model_dump(),
            duration_ms=duration_ms,
            error_message=error_message,
            error_detail={"type": type(exc).__name__},
        )
        return response


def _execute_tool(
    tc: ToolCall,
    audit: ChatAudit,
    executed_steps: list[dict[str, Any]],
) -> dict[str, Any]:
    seq = len(executed_steps) + 1
    executed_steps.append({"tool": tc.name, "args": tc.arguments})

    if tc.name not in TOOL_REGISTRY:
        audit.append_tool_result(
            {"seq": seq, "tool": tc.name, "status": "error", "error": "unknown_tool"}
        )
        return {"error": f"unknown_tool: {tc.name}"}

    audit.append_event(
        "tool_start", phase="execute", tool_name=tc.name, input=tc.arguments
    )
    t_tool = time.perf_counter()

    try:
        if tc.name == "create_comparison_table":

            def on_worker(entry: dict[str, Any]) -> None:
                audit.append_worker_summary(entry)
                audit.append_event(
                    "worker_llm_end",
                    phase="execute",
                    llm_role="worker",
                    output={
                        "manufacturer": entry.get("manufacturer_name"),
                        "label_id": entry.get("label_id"),
                    },
                    duration_ms=entry.get("worker_duration_ms"),
                )

            result = TOOL_REGISTRY[tc.name](**tc.arguments, on_worker_done=on_worker)
        else:
            result = TOOL_REGISTRY[tc.name](**tc.arguments)
    except TypeError as exc:
        duration_ms = int((time.perf_counter() - t_tool) * 1000)
        msg = f"invalid_arguments: {exc}"
        audit.append_event(
            "tool_end",
            phase="execute",
            tool_name=tc.name,
            status="error",
            duration_ms=duration_ms,
            error=msg,
        )
        audit.append_tool_result(
            {
                "seq": seq,
                "tool": tc.name,
                "args": tc.arguments,
                "status": "error",
                "error": msg,
                "duration_ms": duration_ms,
            }
        )
        return {"error": msg}
    except Exception as exc:
        duration_ms = int((time.perf_counter() - t_tool) * 1000)
        msg = f"{type(exc).__name__}: {exc}"
        audit.append_event(
            "tool_end",
            phase="execute",
            tool_name=tc.name,
            status="error",
            duration_ms=duration_ms,
            error=msg,
        )
        audit.append_tool_result(
            {
                "seq": seq,
                "tool": tc.name,
                "args": tc.arguments,
                "status": "error",
                "error": msg,
                "duration_ms": duration_ms,
            }
        )
        return {"error": msg}

    duration_ms = int((time.perf_counter() - t_tool) * 1000)
    preview = compact_result_for_llm(tc.name, result)
    audit.append_event(
        "tool_end",
        phase="execute",
        tool_name=tc.name,
        output=preview if isinstance(preview, dict) else {"result": preview},
        duration_ms=duration_ms,
    )
    audit.append_tool_result(
        {
            "seq": seq,
            "tool": tc.name,
            "args": tc.arguments,
            "status": "ok",
            "output": preview,
            "duration_ms": duration_ms,
        }
    )
    return result


def _collect_artifacts(
    tool_name: str,
    result: dict[str, Any],
    artifacts: _Artifacts,
    audit: ChatAudit,
) -> None:
    if not isinstance(result, dict) or result.get("error"):
        return

    if tool_name == "preflight_check":
        artifacts.preflight = result
        audit.patch(preflight=result)
        if result.get("generic_name_norm"):
            audit.patch(resolved_generic_name_norm=result["generic_name_norm"])
        return

    if tool_name == "semantic_search":
        if result.get("cross_drug"):
            preview = result.get("preview_rows") or []
            if preview:
                artifacts.table = TablePayload(
                    type="cross_drug_discovery",
                    columns=list(preview[0].keys()),
                    rows=preview,
                    total_count=result.get("unique_drug_count"),
                    preview_limit=result.get("preview_limit"),
                    truncated=result.get("truncated", False),
                )
                audit.patch(
                    table_created=True,
                    table_type="cross_drug_discovery",
                    table_row_count=len(preview),
                    table_total_count=result.get("unique_drug_count"),
                    table_truncated=result.get("truncated"),
                )
            artifacts.citations = merge_citations(
                artifacts.citations, result.get("citations") or []
            )
            _apply_export(result, artifacts, audit)
        else:
            hits = result.get("results") or []
            label_ids = [h["label_id"] for h in hits if h.get("label_id")]
            meta = fetch_labels_metadata(list(dict.fromkeys(label_ids)))
            for hit in hits:
                if not hit.get("label_id"):
                    continue
                artifacts.citations = merge_citations(
                    artifacts.citations,
                    [
                        build_citation(
                            hit["label_id"],
                            section_name=hit.get("section_name"),
                            manufacturer_name=hit.get("manufacturer_name"),
                            chunk_id=hit.get("chunk_id"),
                            metadata=meta,
                        )
                    ],
                )
        return

    if tool_name == "search_drugs":
        preview = result.get("preview_rows") or []
        if preview:
            artifacts.table = TablePayload(
                type="search_preview",
                columns=list(preview[0].keys()),
                rows=preview,
                total_count=result.get("total_count"),
                preview_limit=result.get("preview_limit"),
                truncated=result.get("truncated", False),
            )
            audit.patch(
                table_created=True,
                table_type="search_preview",
                table_row_count=len(preview),
                table_total_count=result.get("total_count"),
                table_truncated=result.get("truncated"),
            )
        _apply_export(result, artifacts, audit)
        return

    if tool_name == "create_comparison_table" and result.get("ok"):
        artifacts.table = TablePayload(
            type="manufacturer_comparison",
            columns=result.get("columns") or [],
            rows=result.get("rows") or [],
            total_count=result.get("manufacturer_count"),
            truncated=False,
        )
        artifacts.citations = merge_citations(
            artifacts.citations, result.get("citations") or []
        )
        _apply_export(result, artifacts, audit)
        audit.patch(
            table_created=True,
            table_type="manufacturer_comparison",
            table_row_count=len(result.get("rows") or []),
            comparison_table={
                "columns": result.get("columns"),
                "rows": result.get("rows"),
            },
        )
        return

    if tool_name == "get_section_text" and result.get("found"):
        lid = result.get("label_id")
        if lid:
            meta = fetch_labels_metadata([lid])
            artifacts.citations = merge_citations(
                artifacts.citations,
                [
                    build_citation(
                        lid,
                        section_name=result.get("section_name"),
                        manufacturer_name=result.get("manufacturer_name"),
                        metadata=meta,
                    )
                ],
            )
        return

    if tool_name == "export_xlsx":
        _apply_export(result, artifacts, audit)
        return


def _apply_export(
    result: dict[str, Any], artifacts: _Artifacts, audit: ChatAudit
) -> None:
    if not result.get("export_url"):
        return
    artifacts.export_url = result["export_url"]
    meta = result.get("export_meta") or result
    artifacts.export_row_count = meta.get("row_count")
    audit.patch(
        export_created=True,
        export_filename=meta.get("filename"),
        export_path=meta.get("absolute_path"),
        export_url=artifacts.export_url,
        export_row_count=artifacts.export_row_count,
    )
