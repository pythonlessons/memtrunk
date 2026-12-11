"""The strict single-attempt vocabulary memory shares with the gateway's ``/v1/messages`` route.

A strict call is refused by the receiving route BEFORE any generation with a native error plus
``x-memtrunk-no-generation: <token>``; the client believes that proof only from the instance
gateway and only for a token and status pair listed here. The gateway holds its own copy
(memory may not import the gateway), pinned equal by the gateway's vocabulary contract test.

``LIVE_NO_GENERATION_TOKENS`` lists the tokens that a call without the strict flag also honors.
Every other token has a status of its own that the live path already classifies.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

NO_GENERATION_HEADER = "x-memtrunk-no-generation"
ACCEPT_TRUNCATED_HEADER = "x-memtrunk-accept-truncated"
NO_GENERATION_TOKEN_STATUSES: Mapping[str, frozenset[int]] = {
    "rate_limited": frozenset({429}),
    "auth_rejected": frozenset({401, 403}),
    "no_account": frozenset({503}),
    "overloaded": frozenset({529}),
    "pool_capacity": frozenset({429, 529}),
    "model_unserved": frozenset({500}),
}
NO_GENERATION_TOKENS = tuple(NO_GENERATION_TOKEN_STATUSES)
LIVE_NO_GENERATION_TOKENS = frozenset({"model_unserved"})
UPSTREAM_STATUS_HEADER = "x-memtrunk-upstream-status"
UPSTREAM_ERROR_STATUSES = frozenset({500, 502, 503, 504, 529})
_PLAIN_CLAUDE_MODEL = re.compile(r"claude-[a-z0-9][a-z0-9.-]*")


def no_generation_status_allowed(token: str, status: int) -> bool:
    """True iff *token* is a known no-generation token that may accompany *status*."""
    return status in NO_GENERATION_TOKEN_STATUSES.get(token, frozenset())


def no_generation_token(*, trusted: bool, status: int, headers: Mapping[str, str]) -> str | None:
    """The receiver's proof that a refused strict call never generated, or None.

    Honored only from the trusted instance gateway, on an error status, for a known token
    whose status pairing is valid; a missing, unknown or mismatched header proves nothing.
    """
    token = headers.get(NO_GENERATION_HEADER)
    if not (trusted and status >= 400 and token):
        return None
    return token if no_generation_status_allowed(token, status) else None


def upstream_error_status(*, trusted: bool, status: int, headers: Mapping[str, str]) -> int | None:
    """The upstream HTTP status the gateway reports for a failed strict call, or None.

    Honored only from the trusted instance gateway, on a 5xx response, for exactly three plain
    ASCII digits that name a member of ``UPSTREAM_ERROR_STATUSES``. The length test comes first
    so a huge header value costs one comparison and never reaches ``int()``.
    """
    value = headers.get(UPSTREAM_STATUS_HEADER)
    if not (trusted and status >= 500 and value and len(value) == 3):
        return None
    if not (value.isascii() and value.isdecimal()):
        return None
    return code if (code := int(value)) in UPSTREAM_ERROR_STATUSES else None


def is_plain_claude_model(model: str) -> bool:
    """True for a bare Anthropic id such as ``claude-sonnet-4-6``: no provider prefix, no
    ``[1m]``-style suffix, no whitespace or display-name form."""
    return _PLAIN_CLAUDE_MODEL.fullmatch(model) is not None
