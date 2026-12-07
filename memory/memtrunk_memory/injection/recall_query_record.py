"""The query text one memory injection event recalled with, as a storable record.

``build_record`` turns the constructed recall query into the stored record (secret-scrubbed,
tail-capped, with a hash of the full text). ``capture_requested`` and
``mirror_consents`` decide whether a request may store one at all: the first is the cheap,
I/O-free half that runs before any persist task is scheduled, the second reads memory's own
mirror of the user's consent. Neither logs the text; it leaves this module only in the returned
record.

Consent here is a conjunction of the gateway's verdict (``request.state.recall_query_consent``,
which already folds in the effective session-content opt-in and the project collect gate) and
memory's own floor: a hint the caller supplies can narrow the answer, never widen it. Every
unreadable or failing state reads as "do not store".
"""

from __future__ import annotations

import hashlib
from typing import Final, TypedDict

from sqlalchemy.ext.asyncio import AsyncSession

from ..repositories import principals
from ..retrieval.query_construction import keep_tail
from ..shared.gateway_policy import current_policy
from ..shared.platform.logs import logger
from ..shared.request_state import RequestStateCarrier
from ..shared.runtime_config import recall_query_capture_mode
from ..shared.text_scrub import scrub_for_storage

RECALL_QUERY_VERSION: Final = 1
RECALL_QUERY_MAX_CHARS: Final = 4096
CAPTURE_PATH_EAGER: Final = "eager"


class RecallQueryRecord(TypedDict):
    text: str
    chars: int
    truncated: bool
    sha256: str
    rawChars: int
    capChars: int
    path: str
    questionType: str | None
    multiHop: bool
    timeWindow: bool
    version: int


def build_record(
    query_text: str,
    raw_query: str,
    *,
    cap_chars: int,
    question_type: str | None,
    multi_hop: bool,
    time_window: bool,
) -> RecallQueryRecord | None:
    """The record for *query_text*, or None when scrubbing fails (unscrubbed text is never kept).

    NULs are dropped first: a PostgreSQL text column rejects them. ``chars`` and ``sha256``
    describe the FULL scrubbed text; ``text`` is its capped tail.
    """
    try:
        scrubbed = scrub_for_storage(query_text.replace("\x00", ""))
    except Exception as exc:  # noqa: BLE001 - fail closed: unscrubbed text is never stored
        logger.warn(f"[memory] recall query scrub failed: {type(exc).__name__}")
        return None
    text = keep_tail(scrubbed, RECALL_QUERY_MAX_CHARS)
    return RecallQueryRecord(
        text=text,
        chars=len(scrubbed),
        truncated=text != scrubbed,
        sha256=hashlib.sha256(scrubbed.encode("utf-8")).hexdigest(),
        rawChars=len(raw_query),
        capChars=cap_chars,
        path=CAPTURE_PATH_EAGER,
        questionType=question_type,
        multiHop=multi_hop,
        timeWindow=time_window,
        version=RECALL_QUERY_VERSION,
    )


def capture_requested(request: RequestStateCarrier, *, has_selector_experiment: bool) -> bool:
    """The I/O-free half of the verdict: the gateway's consent hint, the capture mode and the
    policy master switch. Only an explicit True hint counts; a mode that is not ``all`` needs a
    selector-experiment event."""
    try:
        if getattr(request.state, "recall_query_consent", False) is not True:
            return False
        mode = recall_query_capture_mode()
        if mode == "off" or (mode == "selector" and not has_selector_experiment):
            return False
        return current_policy().sessionCaptureEnabled
    except Exception as exc:  # noqa: BLE001 - fail closed
        logger.debug(f"[memory] recall query capture gate failed: {type(exc).__name__}")
        return False


async def mirror_consents(session: AsyncSession, user_id: str, project: str | None) -> bool:
    """Whether memory's mirrored consent lets *user_id* have a query stored for *project*: an
    enabled principal that opted in to session content, and a project (or the unattributed
    bucket) that is not capture-disabled. No mirror row reads as no consent."""
    try:
        principal = await principals.get_principal_dict(session, user_id)
        if principal is None or not principal["enabled"] or not principal["sessionContentOptIn"]:
            return False
        if project is None:
            return bool(principal["captureUnattributedEnabled"])
        return project not in await principals.get_capture_disabled_projects(session, user_id)
    except Exception as exc:  # noqa: BLE001 - fail closed: no verdict, no storage
        logger.debug(f"[memory] recall query consent lookup failed: {type(exc).__name__}")
        return False
