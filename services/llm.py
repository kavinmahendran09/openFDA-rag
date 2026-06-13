"""LLM calls — provider from environment.py (Gemini or OpenAI)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

from environment import Provider, get_llm_config


@dataclass
class LLMResult:
    text: str
    model: str
    token_usage: dict[str, Any] | None = None


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class AgentTurn:
    """One assistant turn in the tool-calling loop: text and/or tool calls."""

    text: str | None
    tool_calls: list[ToolCall]
    model: str
    token_usage: dict[str, Any] | None = None


def run_agent_turn(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    tool_choice: str = "auto",
) -> AgentTurn:
    """Provider-agnostic tool-calling turn.

    `messages` is the canonical OpenAI-style transcript:
      {"role": "system"|"user"|"assistant"|"tool", ...}
    `tools` is a list of OpenAI-style function tool specs.
    `tool_choice` is "auto" (model decides) or "none" (force a text answer).
    """
    config = get_llm_config()
    if config.llm_provider == Provider.OPENAI:
        return _agent_turn_openai(messages, tools, tool_choice=tool_choice)
    return _agent_turn_gemini(messages, tools, tool_choice=tool_choice)


def assistant_message_from_turn(turn: AgentTurn) -> dict[str, Any]:
    """Rebuild a canonical assistant message to append to the transcript."""
    msg: dict[str, Any] = {"role": "assistant", "content": turn.text or None}
    if turn.tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments),
                },
            }
            for tc in turn.tool_calls
        ]
    return msg


def tool_message(tool_call: ToolCall, content: Any) -> dict[str, Any]:
    """Build a canonical tool-result message for the transcript."""
    text = content if isinstance(content, str) else json.dumps(content, default=str)
    return {
        "role": "tool",
        "tool_call_id": tool_call.id,
        "name": tool_call.name,
        "content": text,
    }


def complete(
    system: str,
    user: str,
    *,
    json_mode: bool = False,
) -> LLMResult:
    config = get_llm_config()
    if config.llm_provider == Provider.OPENAI:
        return _complete_openai(system, user, json_mode=json_mode)
    return _complete_gemini(system, user, json_mode=json_mode)


def parse_json_response(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def _complete_gemini(system: str, user: str, *, json_mode: bool) -> LLMResult:
    from google import genai
    from google.genai import types

    config = get_llm_config()
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY", "").strip())
    gen_config = None
    if json_mode:
        gen_config = types.GenerateContentConfig(response_mime_type="application/json")
    response = client.models.generate_content(
        model=config.llm_model,
        contents=f"{system}\n\n---\n\n{user}",
        config=gen_config,
    )
    text = response.text or ""
    usage = None
    if response.usage_metadata:
        usage = {
            "prompt_tokens": getattr(response.usage_metadata, "prompt_token_count", None),
            "completion_tokens": getattr(
                response.usage_metadata, "candidates_token_count", None
            ),
            "total_tokens": getattr(response.usage_metadata, "total_token_count", None),
        }
    return LLMResult(text=text, model=config.llm_model, token_usage=usage)


def _complete_openai(system: str, user: str, *, json_mode: bool) -> LLMResult:
    from openai import OpenAI

    config = get_llm_config()
    client = OpenAI()
    kwargs: dict[str, Any] = {
        "model": config.llm_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(**kwargs)
    choice = response.choices[0].message
    usage = None
    if response.usage:
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }
    return LLMResult(
        text=choice.content or "",
        model=config.llm_model,
        token_usage=usage,
    )


# ---------------------------------------------------------------------------
# Tool-calling (agentic loop)
# ---------------------------------------------------------------------------


def _usage_dict(usage: Any, *, gemini: bool = False) -> dict[str, Any] | None:
    if not usage:
        return None
    if gemini:
        return {
            "prompt_tokens": getattr(usage, "prompt_token_count", None),
            "completion_tokens": getattr(usage, "candidates_token_count", None),
            "total_tokens": getattr(usage, "total_token_count", None),
        }
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def _agent_turn_openai(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    tool_choice: str,
) -> AgentTurn:
    from openai import OpenAI

    config = get_llm_config()
    client = OpenAI()
    kwargs: dict[str, Any] = {
        "model": config.llm_model,
        "messages": messages,
        "tool_choice": tool_choice,
    }
    if tool_choice != "none":
        kwargs["tools"] = tools
    response = client.chat.completions.create(**kwargs)
    msg = response.choices[0].message

    tool_calls: list[ToolCall] = []
    for tc in msg.tool_calls or []:
        try:
            args = json.loads(tc.function.arguments or "{}")
        except (json.JSONDecodeError, TypeError):
            args = {}
        if not isinstance(args, dict):
            args = {}
        tool_calls.append(
            ToolCall(id=tc.id, name=tc.function.name, arguments=args)
        )

    return AgentTurn(
        text=msg.content,
        tool_calls=tool_calls,
        model=config.llm_model,
        token_usage=_usage_dict(response.usage),
    )


_GEMINI_TYPE_MAP = {
    "object": "OBJECT",
    "string": "STRING",
    "integer": "INTEGER",
    "number": "NUMBER",
    "boolean": "BOOLEAN",
    "array": "ARRAY",
}


def _to_gemini_schema(js: dict[str, Any] | None):
    from google.genai import types

    if not js:
        return None
    js_type = js.get("type", "object")
    schema = types.Schema(type=_GEMINI_TYPE_MAP.get(js_type, "STRING"))
    if js.get("description"):
        schema.description = js["description"]
    if js.get("enum"):
        schema.enum = js["enum"]
    if js_type == "object":
        props = js.get("properties") or {}
        schema.properties = {k: _to_gemini_schema(v) for k, v in props.items()}
        if js.get("required"):
            schema.required = js["required"]
    if js_type == "array" and js.get("items"):
        schema.items = _to_gemini_schema(js["items"])
    return schema


def _to_gemini_tools(tools: list[dict[str, Any]]):
    from google.genai import types

    decls = []
    for t in tools:
        fn = t["function"]
        decls.append(
            types.FunctionDeclaration(
                name=fn["name"],
                description=fn.get("description", ""),
                parameters=_to_gemini_schema(fn.get("parameters")),
            )
        )
    return [types.Tool(function_declarations=decls)]


def _to_gemini_contents(messages: list[dict[str, Any]]):
    from google.genai import types

    system_instruction: str | None = None
    contents = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            system_instruction = m.get("content")
        elif role == "user":
            contents.append(
                types.Content(
                    role="user", parts=[types.Part(text=m.get("content") or "")]
                )
            )
        elif role == "assistant":
            parts = []
            if m.get("content"):
                parts.append(types.Part(text=m["content"]))
            for tc in m.get("tool_calls") or []:
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                except (json.JSONDecodeError, TypeError):
                    args = {}
                parts.append(
                    types.Part(
                        function_call=types.FunctionCall(
                            name=tc["function"]["name"], args=args
                        )
                    )
                )
            if parts:
                contents.append(types.Content(role="model", parts=parts))
        elif role == "tool":
            raw = m.get("content")
            try:
                payload = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError:
                payload = {"result": raw}
            if not isinstance(payload, dict):
                payload = {"result": payload}
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(
                            name=m.get("name") or "tool", response=payload
                        )
                    ],
                )
            )
    return system_instruction, contents


def _agent_turn_gemini(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    tool_choice: str,
) -> AgentTurn:
    from google import genai
    from google.genai import types

    config = get_llm_config()
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY", "").strip())
    system_instruction, contents = _to_gemini_contents(messages)

    gen_config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            disable=True
        ),
    )
    if tool_choice == "none":
        gen_config.tool_config = types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(mode="NONE")
        )
    else:
        gen_config.tools = _to_gemini_tools(tools)

    response = client.models.generate_content(
        model=config.llm_model, contents=contents, config=gen_config
    )

    text_chunks: list[str] = []
    tool_calls: list[ToolCall] = []
    candidates = response.candidates or []
    parts = candidates[0].content.parts if candidates and candidates[0].content else []
    for i, part in enumerate(parts or []):
        fc = getattr(part, "function_call", None)
        if fc is not None:
            tool_calls.append(
                ToolCall(
                    id=f"call_{i}_{fc.name}",
                    name=fc.name,
                    arguments=dict(fc.args or {}),
                )
            )
        elif getattr(part, "text", None):
            text_chunks.append(part.text)

    return AgentTurn(
        text="".join(text_chunks) or None,
        tool_calls=tool_calls,
        model=config.llm_model,
        token_usage=_usage_dict(response.usage_metadata, gemini=True),
    )
