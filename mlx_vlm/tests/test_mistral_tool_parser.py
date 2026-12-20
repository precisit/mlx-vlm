import json

import pytest
from mlx_vlm.server.responses_state import ToolCallStreamState, strip_protocol_markers
from mlx_vlm.tools import load_tool_module, process_tool_calls
from mlx_vlm.tools.parsers import mistral


def test_single_args_call():
    parsed = mistral.parse_tool_call('get_weather[ARGS]{"city": "Paris", "days": 3}')
    assert parsed == {
        "name": "get_weather",
        "arguments": {"city": "Paris", "days": 3},
    }

    with_marker = mistral.parse_tool_call(
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "days": 3}'
    )
    assert with_marker == parsed


def test_parallel_args_calls_same_line():
    raw = (
        '[TOOL_CALLS]read[ARGS]{"filePath": "a.py"}'
        '[TOOL_CALLS]read[ARGS]{"filePath": "b.py"}'
        '[TOOL_CALLS]grep[ARGS]{"pattern": "def main", "limit": 5}'
    )
    stripped = raw.removeprefix(mistral.tool_call_start)
    expected = [
        {"name": "read", "arguments": {"filePath": "a.py"}},
        {"name": "read", "arguments": {"filePath": "b.py"}},
        {"name": "grep", "arguments": {"pattern": "def main", "limit": 5}},
    ]
    assert mistral.parse_tool_call(stripped) == expected
    assert mistral.parse_tool_call(raw) == expected

    result = process_tool_calls(raw, load_tool_module("mistral"), None)
    assert result.errors == []
    assert result.remaining_text == ""
    assert len(result.calls) == 3
    assert len({call["id"] for call in result.calls}) == 3
    assert [
        (
            call["index"],
            call["function"]["name"],
            json.loads(call["function"]["arguments"]),
        )
        for call in result.calls
    ] == [
        (0, "read", {"filePath": "a.py"}),
        (1, "read", {"filePath": "b.py"}),
        (2, "grep", {"pattern": "def main", "limit": 5}),
    ]


def test_parallel_args_calls_with_whitespace_and_newlines():
    raw = (
        '[TOOL_CALLS]read[ARGS]{"filePath": "a.py"}\n'
        '  [TOOL_CALLS]read[ARGS]{"filePath": "b.py"}'
    )
    assert mistral.parse_tool_call(raw) == [
        {"name": "read", "arguments": {"filePath": "a.py"}},
        {"name": "read", "arguments": {"filePath": "b.py"}},
    ]

    result = process_tool_calls(raw, load_tool_module("mistral"), None)
    assert result.errors == []
    assert result.remaining_text == ""
    assert [
        (call["function"]["name"], json.loads(call["function"]["arguments"]))
        for call in result.calls
    ] == [
        ("read", {"filePath": "a.py"}),
        ("read", {"filePath": "b.py"}),
    ]


def test_nested_braces_brackets_and_markers_inside_json_strings():
    first_args = {
        "filePath": "parser.py",
        "content": (
            "def parse():\n"
            '    sample = "[TOOL_CALLS]fake[ARGS]{\\"nested\\": [1, {\\"k\\": \\"}\\"}]}"\n'
            '    return {"ok": [True, False, None], "path": "a\\\\b\\"c"}\n'
        ),
        "meta": {"tags": ["a", {"b": [1, 2, 3]}]},
    }
    second_args = {
        "query": "}",
        "filters": [{"op": "in", "values": ["{", "}", "[ARGS]", "[TOOL_CALLS]"]}],
    }
    raw = (
        f"[TOOL_CALLS]write[ARGS]{json.dumps(first_args)}"
        f"[TOOL_CALLS]search[ARGS]{json.dumps(second_args)}"
    )

    result = process_tool_calls(raw, load_tool_module("mistral"), None)
    assert result.errors == []
    assert result.remaining_text == ""
    assert [
        (call["function"]["name"], json.loads(call["function"]["arguments"]))
        for call in result.calls
    ] == [
        ("write", first_args),
        ("search", second_args),
    ]


def test_multiline_json_arguments_direct_parse():
    raw = (
        "[TOOL_CALLS]edit[ARGS]{\n"
        '  "file": "app.py",\n'
        '  "changes": [\n'
        '    {"line": 1, "text": "x = {}"}\n'
        "  ]\n"
        "}[TOOL_CALLS]get_time[ARGS]{}"
    )
    assert mistral.parse_tool_call(raw) == [
        {
            "name": "edit",
            "arguments": {"file": "app.py", "changes": [{"line": 1, "text": "x = {}"}]},
        },
        {"name": "get_time", "arguments": {}},
    ]


def test_tool_names_with_punctuation_and_empty_args():
    raw = (
        "[TOOL_CALLS]mcp-fs.read_file[ARGS]{}"
        '[TOOL_CALLS]ns:tool/v2[ARGS]{"ok": true}'
    )
    result = process_tool_calls(raw, load_tool_module("mistral"), None)
    assert result.errors == []
    assert [
        (call["function"]["name"], json.loads(call["function"]["arguments"]))
        for call in result.calls
    ] == [
        ("mcp-fs.read_file", {}),
        ("ns:tool/v2", {"ok": True}),
    ]


def test_text_before_tool_calls_and_streaming_parity():
    raw = (
        "Let me inspect both files."
        '[TOOL_CALLS]read[ARGS]{"filePath": "a.py"}'
        '[TOOL_CALLS]read[ARGS]{"filePath": "b.py"}'
    )
    assert mistral.parse_tool_call(raw) == [
        {"name": "read", "arguments": {"filePath": "a.py"}},
        {"name": "read", "arguments": {"filePath": "b.py"}},
    ]

    module = load_tool_module("mistral")
    for text, expected_remaining in [
        (raw, "Let me inspect both files."),
        (
            'Before [TOOL_CALLS]foo[ARGS]{"a": 1}[TOOL_CALLS]bar[ARGS]{"b": 2}\nAfter',
            "Before  After",
        ),
    ]:
        result = process_tool_calls(text, module, None)
        assert result.errors == []
        assert len(result.calls) == 2
        assert result.remaining_text == expected_remaining

        expected_stream = strip_protocol_markers(result.remaining_text, module)
        for chunks in ([text], list(text)):
            state = ToolCallStreamState(module.tool_call_start, module.tool_call_end)
            streamed = "".join(
                state.feed(chunk, last=i == len(chunks) - 1) or ""
                for i, chunk in enumerate(chunks)
            )
            assert streamed == expected_stream


def test_prose_mentioning_markers_before_real_call():
    raw = (
        "Syntax uses [TOOL_CALLS] and name[ARGS]{}. "
        '[TOOL_CALLS]read[ARGS]{"filePath": "a.py"}'
        '[TOOL_CALLS]read[ARGS]{"filePath": "b.py"}'
    )
    assert mistral.parse_tool_call(raw) == [
        {"name": "read", "arguments": {"filePath": "a.py"}},
        {"name": "read", "arguments": {"filePath": "b.py"}},
    ]


@pytest.mark.parametrize(
    "payload,expected",
    [
        (
            '[{"name": "get_weather", "arguments": {"city": "Paris"}}]',
            [{"name": "get_weather", "arguments": {"city": "Paris"}}],
        ),
        (
            '[{"name": "a", "arguments": {"x": 1}}, {"name": "b", "arguments": {"y": 2}}]',
            [
                {"name": "a", "arguments": {"x": 1}},
                {"name": "b", "arguments": {"y": 2}},
            ],
        ),
        (
            '{"name": "ping"}',
            [{"name": "ping", "arguments": {}}],
        ),
        (
            '[TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Paris"}}]',
            [{"name": "get_weather", "arguments": {"city": "Paris"}}],
        ),
        (
            'Sure. [TOOL_CALLS] [{"name": "a", "arguments": {"x": 1}}]',
            [{"name": "a", "arguments": {"x": 1}}],
        ),
        (
            '[{"name": "write", "arguments": {"text": "[TOOL_CALLS]fake[ARGS]{}"}}]',
            [{"name": "write", "arguments": {"text": "[TOOL_CALLS]fake[ARGS]{}"}}],
        ),
        (
            '[TOOL_CALLS][{"name": "write", "arguments": {"text": "[TOOL_CALLS]fake[ARGS]{}"}}]',
            [{"name": "write", "arguments": {"text": "[TOOL_CALLS]fake[ARGS]{}"}}],
        ),
        (
            'Let me write. [TOOL_CALLS] [{"name": "write", "arguments": {"text": "[TOOL_CALLS]fake[ARGS]{}"}}]',
            [{"name": "write", "arguments": {"text": "[TOOL_CALLS]fake[ARGS]{}"}}],
        ),
    ],
)
def test_legacy_json_array_and_object_formats(payload, expected):
    assert mistral.parse_tool_call(payload) == expected


@pytest.mark.parametrize(
    "bad_input",
    [
        "",
        "   ",
        "plain assistant text",
        "[TOOL_CALLS]",
        "foo[ARGS]",
        "foo[ARGS]not-json",
        "foo[ARGS][1, 2, 3]",
        'foo[ARGS]{"a": 1',
        'foo[ARGS]{"a": 1}}',
        'foo[ARGS]{"a": 1} trailing',
        'foo[ARGS]{"a": 1}[TOOL_CALLS]',
        'foo[ARGS]{"a": 1}[TOOL_CALLS]bar',
        'foo[ARGS]{"a": 1}[TOOL_CALLS]bar[ARGS]{broken',
        "[]",
        '[{"arguments": {}}]',
        '[{"name": 123, "arguments": {}}]',
    ],
)
def test_invalid_tool_calls_raise_value_error(bad_input):
    with pytest.raises(ValueError):
        mistral.parse_tool_call(bad_input)
