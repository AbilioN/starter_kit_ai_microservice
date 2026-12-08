"""A tool call the model wrote as text is recovered only when it is unmistakably one."""

import json

from ai_worker import text_tool_calls
from ai_worker.models import ToolSpec

TOOLS = [
    ToolSpec.model_validate({"type": "function", "function": {
        "name": "get_help", "description": "",
        "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}},
    }}),
    ToolSpec.model_validate({"type": "function", "function": {
        "name": "create_pdf_template", "description": "",
        "parameters": {
            "type": "object",
            "properties": {k: {"type": "string"} for k in ["name", "title", "body", "footer", "logo", "logo_file_id", "locale"]},
            "required": ["name", "title", "body"],
        },
    }}),
]


def _arguments(call):
    return json.loads(call.function.arguments)


def test_the_call_seen_live_is_recovered_with_positional_arguments_mapped_in_schema_order():
    # The exact reply qwen2.5 7B gave on 2026-12-08.
    content = ('create_pdf_template("Relatório de visita", "Relatório de visita - {first_name} {last_name}", '
               '"## Resumo\\nA visita foi realizada em {date}.", "Obrigado pela preferência.", "none", "", "pt")')

    [call] = text_tool_calls.recover(content, TOOLS, 1)

    assert call.function.name == "create_pdf_template"
    assert _arguments(call) == {
        "name": "Relatório de visita",
        "title": "Relatório de visita - {first_name} {last_name}",
        "body": "## Resumo\nA visita foi realizada em {date}.",
        "footer": "Obrigado pela preferência.",
        "logo": "none",
        # "" for an optional argument means "nothing": dropped.
        "locale": "pt",
    }


def test_keyword_arguments_and_backticks_are_understood():
    [call] = text_tool_calls.recover('`get_help(topic="roles")`', TOOLS, 2)

    assert (call.function.name, _arguments(call), call.id) == ("get_help", {"topic": "roles"}, "text_call_2_0")


def test_qwens_own_tagged_format_is_recovered_when_the_server_left_it_in_the_text():
    content = '<tool_call>\n{"name": "get_help", "arguments": {"topic": "agenda"}}\n</tool_call>'

    [call] = text_tool_calls.recover(content, TOOLS, 1)

    assert _arguments(call) == {"topic": "agenda"}


def test_prose_is_a_reply_not_a_call():
    for content in [
        'Use get_help("roles") to read about roles.',
        "Vá em Gerenciamento > Papéis e clique em Criar papel.",
        'get_help("roles") and then create_role("x")',
        "",
        None,
    ]:
        assert text_tool_calls.recover(content, TOOLS, 1) == [], content


def test_a_name_this_turn_does_not_offer_is_never_recovered():
    assert text_tool_calls.recover('delete_everything("now")', TOOLS, 1) == []
    assert text_tool_calls.recover('<tool_call>{"name": "drop_db", "arguments": {}}</tool_call>', TOOLS, 1) == []


def test_only_literal_arguments_are_accepted():
    # Nothing is evaluated: a name, a call or an attribute is not a value.
    assert text_tool_calls.recover("get_help(topic)", TOOLS, 1) == []
    assert text_tool_calls.recover('get_help(__import__("os").getcwd())', TOOLS, 1) == []
    assert text_tool_calls.recover("get_help(**kwargs)", TOOLS, 1) == []


def test_more_positional_arguments_than_the_schema_has_is_not_a_call():
    assert text_tool_calls.recover('get_help("roles", "extra")', TOOLS, 1) == []
