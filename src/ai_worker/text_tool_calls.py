"""
Tool calls a model wrote as TEXT instead of through the tool-calling interface.

Seen live on 2026-12-08 with qwen2.5 7B on Ollama: asked how to create a role,
the model replied with the literal text `get_help("roles")`, and on the next
turn — that line now in its history — wrote `create_pdf_template("...", ...)`
the same way. Nothing ran, and the person saw a line of code as the answer.
Small local models do this; hosted ones essentially never do.

Later the same day it found a third form: prose naming the tool in backticks,
then a fenced block holding just the arguments as JSON — and then "confirm it
on the card", with no card anywhere, because nothing had run.

Three shapes are recovered, and nothing else:
- the whole reply is a call, `name(literal, key=literal)`;
- the whole reply is Qwen's `<tool_call>{"name": ..., "arguments": ...}</tool_call>`;
- the reply holds exactly ONE JSON object, and exactly one tool both is named
  in the reply and accepts that object (every required key present, no key
  its schema does not declare) — or the object itself says
  `{"name": <tool>, "arguments": {...}}`.

The name is always one of THIS turn's tools and nothing is ever evaluated.
Anything else — prose that mentions a tool, an expression, two objects, a
name the turn does not offer — is left as the reply it is. A recovered call
then goes through exactly the same path as a real one (the grant, the
allowlist, the schema, the permission check), and a writing tool only ever
PROPOSES, so recovery adds no capability: it only stops a formatting slip from
ending the turn with a promise of a card that does not exist.
"""

from __future__ import annotations

import ast
import json
import re
from types import SimpleNamespace

from .models import ToolSpec

# Qwen's own wire format, when the server failed to parse it out of the text.
_TAGGED = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


def recover(content: str | None, tools: list[ToolSpec], round_number: int) -> list[SimpleNamespace]:
    """The calls `content` consists of, shaped like the SDK's tool calls; [] when it is a real reply."""
    if not content or not tools:
        return []

    by_name = {tool.function.name: tool for tool in tools}
    text = _FENCE.sub("", content.strip()).strip().strip("`").strip()

    calls = _from_tags(text, by_name) or _from_python_call(text, by_name) or _from_embedded_json(content, by_name)

    return [
        SimpleNamespace(
            id=f"text_call_{round_number}_{index}",
            type="function",
            function=SimpleNamespace(name=name, arguments=json.dumps(arguments, ensure_ascii=False)),
        )
        for index, (name, arguments) in enumerate(calls)
    ]


def _from_tags(text: str, by_name: dict[str, ToolSpec]) -> list[tuple[str, dict]]:
    found = _TAGGED.findall(text)
    if not found or _TAGGED.sub("", text).strip():
        return []

    calls = []
    for raw in found:
        try:
            data = json.loads(raw)
        except ValueError:
            return []
        name, arguments = data.get("name"), data.get("arguments", {})
        if name not in by_name or not isinstance(arguments, dict):
            return []
        calls.append((name, _drop_empty(arguments, by_name[name])))

    return calls


def _from_python_call(text: str, by_name: dict[str, ToolSpec]) -> list[tuple[str, dict]]:
    if not re.match(r"^[a-z_][a-z0-9_]*\s*\(", text):
        return []

    try:
        node = ast.parse(text, mode="eval").body
    except SyntaxError:
        return []

    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in by_name):
        return []

    spec = by_name[node.func.id]
    order = list((spec.function.parameters or {}).get("properties", {}).keys())

    if len(node.args) > len(order):
        return []

    try:
        arguments = {order[i]: ast.literal_eval(arg) for i, arg in enumerate(node.args)}
        for keyword in node.keywords:
            if keyword.arg is None:
                return []
            arguments[keyword.arg] = ast.literal_eval(keyword.value)
    except (ValueError, SyntaxError):
        return []

    return [(node.func.id, _drop_empty(arguments, spec))]


def _from_embedded_json(text: str, by_name: dict[str, ToolSpec]) -> list[tuple[str, dict]]:
    objects = _top_level_objects(text)
    if len(objects) != 1:
        return []
    [data] = objects

    name, arguments = data.get("name"), data.get("arguments")
    if name in by_name and isinstance(arguments, dict) and set(data) <= {"name", "arguments"}:
        return [(name, _drop_empty(arguments, by_name[name]))]

    # Not a dict key: a tool is "named" when its name stands as a word of its own.
    named = [tool for tool in by_name if re.search(rf"(?<![A-Za-z0-9_]){re.escape(tool)}(?![A-Za-z0-9_])", text)]
    fits = [tool for tool in named if _accepts(by_name[tool], data)]
    if len(fits) != 1:
        return []

    return [(fits[0], _drop_empty(data, by_name[fits[0]]))]


def _top_level_objects(text: str) -> list[dict]:
    """Every JSON object in `text` that is not inside another one."""
    decoder = json.JSONDecoder()
    found, position = [], 0
    while (start := text.find("{", position)) != -1:
        try:
            value, end = decoder.raw_decode(text, start)
        except ValueError:
            position = start + 1
            continue
        if isinstance(value, dict):
            found.append(value)
        position = end
    return found


def _accepts(spec: ToolSpec, arguments: dict) -> bool:
    schema = spec.function.parameters or {}
    declared = set(schema.get("properties", {}))
    return bool(arguments) and set(arguments) <= declared and set(schema.get("required", [])) <= set(arguments)


def _drop_empty(arguments: dict, spec: ToolSpec) -> dict:
    """A positional "" or None for an optional argument means "nothing", not "an empty value"."""
    required = set((spec.function.parameters or {}).get("required", []))
    return {k: v for k, v in arguments.items() if k in required or v not in ("", None)}
