# Vendored from mlx-lm 0.31.3 (mlx_lm/tool_parsers/mistral.py).
# Copyright © 2026 Apple Inc.

import json
import re
from typing import Any

# Mistral emits two official tool-call shapes after the [TOOL_CALLS] marker:
#   - v11/tekken tokenizer: ``name[ARGS]{json}`` (Mistral-Small-3.x, Devstral,
#     Mistral 5), repeated as ``[TOOL_CALLS]name[ARGS]{json}`` for parallel calls
#   - classic v3 tokenizer: a JSON array ``[{"name": ..., "arguments": ...}]``
#     (Mistral-7B-v0.3, Mixtral, Ministral-8B)
_DECODER = json.JSONDecoder()
_ARGS_CALL_HEADER = re.compile(r"\s*([\w.:/-]+)\[ARGS\]\s*")

tool_call_start = "[TOOL_CALLS]"
tool_call_end = ""


def _parse_json_calls(json_text: str) -> list[dict] | None:
    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError:
        return None
    calls = parsed if isinstance(parsed, list) else [parsed]
    if calls and all(
        isinstance(c, dict) and isinstance(c.get("name"), str) for c in calls
    ):
        return [dict(name=c["name"], arguments=c.get("arguments", {})) for c in calls]
    return None


def _match_first_args_header(text: str) -> re.Match[str] | None:
    """Locate the first ``name[ARGS]`` header, skipping optional leading prose."""
    match = _ARGS_CALL_HEADER.match(text)
    if match is not None:
        return match

    stripped = text.lstrip()
    if stripped.startswith(tool_call_start):
        after_marker = text.find(tool_call_start) + len(tool_call_start)
        return _ARGS_CALL_HEADER.match(text, after_marker)

    if stripped.startswith(("{", "[")):
        return None

    search_pos = 0
    while True:
        marker_pos = text.find(tool_call_start, search_pos)
        if marker_pos < 0:
            return None
        after_marker = marker_pos + len(tool_call_start)
        match = _ARGS_CALL_HEADER.match(text, after_marker)
        if match is not None:
            return match
        tail = text[after_marker:].strip()
        if tail.startswith(("{", "[")) and _parse_json_calls(tail) is not None:
            return None
        search_pos = after_marker


def _parse_args_calls(text: str) -> list[dict] | None:
    """Parse one or more ``name[ARGS]{json}`` calls separated by ``[TOOL_CALLS]``."""
    match = _match_first_args_header(text)
    if match is None:
        return None

    calls: list[dict] = []
    length = len(text)
    while True:
        name = match.group(1)
        arg_pos = match.end()
        if arg_pos >= length or text[arg_pos] != "{":
            raise ValueError(f"Could not parse tool call from: {text}")
        try:
            arguments, pos = _DECODER.raw_decode(text, arg_pos)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Could not parse tool call from: {text}") from exc
        if not isinstance(arguments, dict):
            raise ValueError(f"Could not parse tool call from: {text}")
        calls.append(dict(name=name, arguments=arguments))

        while pos < length and text[pos].isspace():
            pos += 1
        if pos >= length:
            return calls
        if not text.startswith(tool_call_start, pos):
            raise ValueError(f"Could not parse tool call from: {text}")

        pos += len(tool_call_start)
        match = _ARGS_CALL_HEADER.match(text, pos)
        if match is None:
            raise ValueError(f"Could not parse tool call from: {text}")


def parse_tool_call(text: str, tools: Any | None = None):
    stripped = text.strip()
    if stripped.startswith(("{", "[")) and not stripped.startswith(tool_call_start):
        calls = _parse_json_calls(stripped)
        if calls is not None:
            return calls

    if stripped.startswith(tool_call_start):
        after_marker = stripped[len(tool_call_start) :].strip()
        if after_marker.startswith(("{", "[")):
            calls = _parse_json_calls(after_marker)
            if calls is not None:
                return calls

    args_calls = _parse_args_calls(text)
    if args_calls is not None:
        return args_calls[0] if len(args_calls) == 1 else args_calls

    search_pos = 0
    while True:
        marker_pos = stripped.find(tool_call_start, search_pos)
        if marker_pos < 0:
            break
        after_marker = marker_pos + len(tool_call_start)
        calls = _parse_json_calls(stripped[after_marker:].strip())
        if calls is not None:
            return calls
        search_pos = after_marker

    raise ValueError(f"Could not parse tool call from: {text}")
