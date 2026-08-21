"""The worker's log lines are only useful if the ids passed as `extra=` survive
formatting. The stock formatter drops them without a word, so this is the guard
that keeps `request_id` reaching the log at all."""

import json
import logging

from ai_worker.logging_config import JsonFormatter, KeyValueFormatter


def _record(**extra) -> logging.LogRecord:
    record = logging.LogRecord(
        name="ai_worker.worker",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="request processed",
        args=None,
        exc_info=None,
    )
    record.__dict__.update(extra)
    return record


def test_key_value_formatter_keeps_the_extras():
    line = KeyValueFormatter("%(levelname)s %(message)s").format(
        _record(request_id="trace-1", chat_id="chat-9")
    )

    assert "request_id=trace-1" in line
    assert "chat_id=chat-9" in line


def test_key_value_formatter_without_extras_is_unchanged():
    assert KeyValueFormatter("%(levelname)s %(message)s").format(_record()) == "INFO request processed"


def test_json_formatter_emits_the_extras_as_fields():
    payload = json.loads(JsonFormatter().format(_record(request_id="trace-1")))

    assert payload["request_id"] == "trace-1"
    assert payload["message"] == "request processed"
    assert payload["level"] == "INFO"


def test_json_formatter_output_is_one_parseable_object():
    line = JsonFormatter().format(_record(chat_id="chat-9"))

    assert "\n" not in line
    assert json.loads(line)["chat_id"] == "chat-9"
