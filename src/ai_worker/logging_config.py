import json
import logging
import sys

# Attributes every LogRecord carries. Anything outside this set was passed by
# the caller as `extra=` and is what actually makes a line useful — the chat
# id, the request id, which consumer thread. The stock formatter drops all of
# it silently, which is how `extra={"request_id": ...}` can look like it works
# while producing logs that cannot be correlated with anything.
_STANDARD_ATTRS = frozenset(logging.LogRecord("", 0, "", 0, "", None, None).__dict__) | {
    "message",
    "asctime",
    "taskName",
}


def _extras(record: logging.LogRecord) -> dict:
    return {
        key: value
        for key, value in record.__dict__.items()
        if key not in _STANDARD_ATTRS and not key.startswith("_")
    }


class KeyValueFormatter(logging.Formatter):
    """Human-readable, with the caller's extras appended as key=value."""

    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        extras = _extras(record)

        if not extras:
            return base

        return base + " " + " ".join(f"{key}={value}" for key, value in extras.items())


class JsonFormatter(logging.Formatter):
    """One JSON object per line, mirroring the Laravel side's `json` log
    channel so both halves of a request can be filtered the same way."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "thread": record.threadName,
            **_extras(record),
        }

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def configure_logging(level: str, log_format: str = "plain") -> None:
    handler = logging.StreamHandler(stream=sys.stdout)

    if log_format == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(KeyValueFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Replace rather than add: configure_logging() may run more than once in a
    # test process, and duplicate handlers mean duplicate lines.
    root.handlers = [handler]
