"""
Telling an outage apart from a misconfiguration.

Every failure used to reach the person in the chat as the same sentence —
"Sorry, I encountered an error processing your request. Please try again
later." That is fine for a timeout and actively wrong for the two failures
that will never fix themselves: an exhausted credit balance and a bad API key.
Retrying those is not a suggestion, it is a lie, and the person keeps doing it.

It is also what made a real outage invisible. On 2026-09-05 the account ran out
of credits and every reply for hours read as a transient glitch: the AI bus was
healthy, the queues were empty, the worker heartbeat was seconds old, and
`GET /api/health/ready` said `ok`. Nothing was wrong with the plumbing —
which is exactly why nothing noticed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

TRANSIENT_REPLY = (
    "Sorry, I encountered an error processing your request. Please try again later."
)

# Deliberately does not say "try again": nothing this person can do will make
# it work, and the one thing that would — telling whoever runs the workspace —
# is only possible if the message says so.
UNRECOVERABLE_REPLY = (
    "The AI assistant is unavailable because this workspace's AI provider is not "
    "accepting requests. This will not resolve on its own — please tell an "
    "administrator."
)

# Substrings of the provider's own error `code`. Matched on the code rather
# than the message, because the message is prose the provider rewrites.
UNRECOVERABLE_CODES = (
    "insufficient_quota",
    "credit_balance_exhausted",
    "invalid_api_key",
    "account_deactivated",
)

UNRECOVERABLE_TYPES = (
    "AuthenticationError",
    "PermissionDeniedError",
)


class MissingCredential(Exception):
    """
    No credential, and no endpoint of our own to send the request to instead.

    Raised by build_client BEFORE anything reaches the wire, so a worker nobody
    gave a key to does not ship the system prompt and ten messages of history
    to api.openai.com just to have them rejected.

    Matched by IDENTITY in classify() rather than by class name. Name matching
    is what let redis-py's own AuthenticationError read as the AI provider
    refusing requests.
    """


@dataclass(frozen=True)
class Classified:
    """What to say, and whether anybody needs to be told."""

    reply: str
    unrecoverable: bool
    code: str
    detail: str


def classify(exc: BaseException) -> Classified:
    """
    Sort a provider failure into "wait" or "somebody has to act".

    Errs towards transient. A misclassified transient failure costs one
    unnecessary alert; a misclassified unrecoverable one costs a silent outage,
    which is the failure this module exists to prevent — but calling every
    blip unrecoverable would page people until they stopped reading the pages,
    which is the same outcome by a longer road.
    """
    if isinstance(exc, MissingCredential):
        # Unrecoverable on purpose: retrying cannot conjure a key, and this is
        # precisely the misconfiguration somebody has to be told about.
        return Classified(
            reply=UNRECOVERABLE_REPLY,
            unrecoverable=True,
            code="missing_api_key",
            detail=redact(str(exc))[:500],
        )

    name = type(exc).__name__
    body = str(exc)

    field = _code_from_field(body)
    code = field or name

    # The provider's own `code` field decides when there is one. Scanning the
    # whole body was the shortcut, and it read a 400 whose PROSE quoted
    # "insufficient_quota" as a billing outage — then reported it under the
    # unrelated code the field actually held, so the health check printed a
    # string matching none of the four anybody would grep for. The body scan
    # survives only as a fallback for errors that carry no code field at all.
    if field is not None:
        by_code = field in UNRECOVERABLE_CODES
    else:
        by_code = any(c in body for c in UNRECOVERABLE_CODES)

    if name in UNRECOVERABLE_TYPES or by_code:
        return Classified(
            reply=UNRECOVERABLE_REPLY,
            unrecoverable=True,
            code=code,
            detail=redact(body)[:500],
        )

    return Classified(
        reply=TRANSIENT_REPLY,
        unrecoverable=False,
        code=code,
        detail=redact(body)[:500],
    )


# The provider's own `code` field, which is more specific than its `type`.
# A credit failure carries type=insufficient_quota AND
# code=credit_balance_exhausted, and the second is the one that says what to
# actually do about it, so it is read first rather than whichever happens to
# appear earliest in the string.
_CODE_FIELD = re.compile(r"""['"]code['"]\s*:\s*['"]([a-z0-9_]+)['"]""")


def _code_from_field(body: str) -> str | None:
    """
    Pull the provider's `code` out of the stringified error, or None if it
    carries no code field at all.

    The SDK raises with the response body interpolated into the message rather
    than parsed onto the exception, so there is no attribute to read. A string
    search is unlovely and it is what the data supports.

    Returning None rather than guessing is the point: it is what lets
    classify() tell "the provider said invalid_value" apart from "the word
    insufficient_quota appears somewhere in this prose".
    """
    match = _CODE_FIELD.search(body)

    return match.group(1) if match else None


# Anything that could identify or authenticate somebody. `detail` is written to
# Redis and read back by an operator, and until this existed it also reached an
# UNAUTHENTICATED health endpoint verbatim -- OpenAI's own 401 body quotes the
# key as `sk-proj-Ab****9xYz`, which is a prefix and the last four characters of
# a live credential, and a 429 body names the organisation.
_SECRETS = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{4,}"),
    re.compile(r"\borg-[A-Za-z0-9_\-]{4,}"),
    re.compile(r"\bproj_[A-Za-z0-9_\-]{4,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{8,}"),
)


def redact(body: str) -> str:
    """
    Strip credentials out of a provider's error text before anything stores it.

    Belt and braces: the Laravel health check no longer publishes `detail` at
    all. This is the other half, so a future reader of the key -- or a log
    aggregator, or the next endpoint somebody wires it to -- never sees the
    credential either.
    """
    for pattern in _SECRETS:
        body = pattern.sub("[redacted]", body)

    return body
