"""The model requests of one digest chunk, and the split of a chunk whose answer is cut.

A request never asks for more output than the first request of the chunk. So it needs no more time
than that request. A cut answer splits the chunk in two halves: at a turn boundary, or inside the
text of a single turn. The halves run one after the other. The second half reads the end of the
first half as context, and the claims of the first half as known facts. The two digests merge.

One chunk sends at most ``MAX_CHUNK_REQUESTS`` requests to one model, with the stricter retry of
the quality gate. A part does not split when it is under ``MIN_SPLIT_CHARS``, when no request is
left for each half, when ``digest_cap`` allows no further request, or when
``digestTruncationRetryEnabled`` is off. Then the complete XML blocks
of the cut answer count, if they hold a valid summary. If they do not, the part fails.

A refused further request is different, because a later run can send it. Then the cut answer gives
nothing. A half that has a digest and holds whole turns stays, else the chunk fails with the reason.
The first request of the chunk to a model has no reservation, also on a second model after a
failover.

The check of a cut chunk also refuses each value that the prompt of the whole chunk refuses, since
a part holds only a piece of that prompt.

A failed half of a turn-boundary split gives the digest of the other half, and the result names
the turns of the failed half (``digest_coverage``). A single turn is one unit, so a failed part of
it fails the whole turn.

Synthesis does not split (``whole_answers``). It replaces other digests, so it must not be partial.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import accumulate
from typing import Any, Final

from ..shared.platform.logs import logger
from ..shared.runtime_config import get_settings
from ..shared.text_scrub import scrub_derived_text, scrub_for_storage
from . import digest_cap
from . import summarizer as base
from .digest_coverage import name_turns
from .tagged_claims import listed

# Two levels of halves are 7 requests (1 + 2 + 4). The 8th is for one stricter retry. In the worst
# case, 12 chunks of 8 requests, 3 chunks at a time and 60 s for a request, take 1,920 s. That is
# under the default item ceiling of 2,400 s.
MAX_CHUNK_REQUESTS: Final = 8
# About 2,000 tokens of input, half of the smallest output limit of a digest request. A cut below
# this size comes from a model that repeats itself, so more requests do not help.
MIN_SPLIT_CHARS: Final = 8_000
# About 500 tokens: the last few sentences before the cut, and a quarter of the smallest part.
CONTEXT_CHARS: Final = 2_000

_CONTEXT_RULE = (
    "The <earlier_context> above is the end of the part before this one. That part is digested"
    " already. Do not summarize it, and state no fact, decision or procedure from it alone. Use it"
    " to understand the session below. A claim that needs both texts is new, so state it."
)
_CONTEXT_TAG_RE = re.compile(r"<(?=/?earlier_context\b)", re.IGNORECASE)

Turns = list[dict[str, Any]]

_SPLIT: ContextVar[bool] = ContextVar("digest_split_cut_answers", default=True)
_PROGRESS: ContextVar[base.ProgressCallback | None] = ContextVar("digest_progress", default=None)


class SummarizerDailyCapError(base.SummarizerTransientError):
    """The daily cap allows no further request of the chunk. It is a counted failure."""


class SummarizerReclaimedJobError(base.SummarizerTransientError):
    """The job was reclaimed, so the chunk sends no further request in this run. No cap stopped
    it. It is a counted failure."""


def stop_error(errors: list[Exception]) -> Exception | None:
    """The error of *errors* that says why a chunk sent no further request. The cap comes first,
    since the job then waits for the next day."""
    kinds = (SummarizerDailyCapError, SummarizerReclaimedJobError)
    return next((error for kind in kinds for error in errors if isinstance(error, kind)), None)


@contextmanager
def whole_answers() -> Iterator[None]:
    """A cut answer gets the retry of ``_complete`` with a larger limit, and no split."""
    token = _SPLIT.set(False)
    try:
        yield
    finally:
        _SPLIT.reset(token)


@contextmanager
def reporting(progress: base.ProgressCallback | None) -> Iterator[None]:
    """Report each finished request of a cut chunk to *progress*."""
    token = _PROGRESS.set(progress)
    try:
        yield
    finally:
        _PROGRESS.reset(token)


def _whole_index(text: str, at: int) -> int:
    """*at*, moved back when it is inside a surrogate pair or an escaped ``<``."""
    if (escaped := text.find("&lt;", max(0, at - 3), at + 3)) >= 0 and escaped < at:
        return escaped
    if "\udc00" <= text[at] <= "\udfff" and "\ud800" <= text[at - 1] <= "\udbff":
        return at - 1
    return at


def _cut_point(text: str) -> int:
    """The index near the middle of *text* where a second part starts: after the line break or
    the space that is nearest to the middle, within the middle half."""
    middle, low, high = len(text) // 2, len(text) // 4, len(text) * 3 // 4
    for separator in ("\n", " "):
        found = (text.rfind(separator, low, middle), text.find(separator, middle, high))
        if ends := [index + 1 for index in found if index >= 0]:
            return min(ends, key=lambda end: abs(end - middle))
    return _whole_index(text, middle)


def _safe_content(turn: dict[str, Any]) -> str:
    """The content of *turn*, scrubbed and escaped, so that a later cut splits no secret and no
    live tag."""
    return base._neutralize_digest_tags(scrub_for_storage(str(turn.get("content") or "")))


def _halves(turns: Turns) -> tuple[Turns, Turns, bool] | None:
    """The two halves of *turns*, and True when the cut is inside the text of a turn. None when
    *turns* is too small to split."""
    costs = list(accumulate(len(base._render_turn(turn)) + 1 for turn in turns))
    if (total := costs[-1]) < MIN_SPLIT_CHARS:
        return None
    if len(turns) > 1:
        at = min(range(1, len(turns)), key=lambda i: abs(2 * costs[i - 1] - total))
        return turns[:at], turns[at:], False
    # A scrubbed text can be much shorter than the raw one.
    if len(content := _safe_content(turns[0])) < 2:
        return None
    at = _cut_point(content)
    return [turns[0] | {"content": content[:at]}], [turns[0] | {"content": content[at:]}], True


def _context_of(turns: Turns) -> str:
    """The last ``CONTEXT_CHARS`` characters of the transcript of *turns*. The scrub runs on each
    whole turn before the cut."""
    lines: list[str] = []
    size = 0
    for turn in reversed(turns):
        lines.append(base._render_turn(turn | {"content": _safe_content(turn)}))
        if (size := size + len(lines[-1]) + 1) > CONTEXT_CHARS:
            break
    text = "\n".join(reversed(lines))
    if len(text) <= CONTEXT_CHARS:
        return text
    start = len(text) - CONTEXT_CHARS
    for separator in ("\n", " "):
        if (at := text.find(separator, start, start + CONTEXT_CHARS // 4)) >= 0:
            return text[at + 1 :]
    return text[_whole_index(text, start) :]


def _claims(digest: dict[str, Any]) -> list[str]:
    """The facts and procedures of *digest*, in the form of stored known facts."""
    texts = [fact["text"] for fact in digest["facts"]] + list(digest["procedures"])
    return [clean for text in texts if (clean := scrub_derived_text(text))]


@dataclass(frozen=True, slots=True)
class _Part:
    turns: Turns
    known_facts: list[str]
    context: str = ""


class _Chunk:
    """The requests of one chunk to one model."""

    def __init__(self, model: base.ApiSummarizer, observation_date: str, key: int) -> None:
        self.model = model
        self.observation_date = observation_date
        # The chunk in the check of the daily cap. Each model of the failover sees the same key.
        self.key = key
        # Resolved once so no request of the chunk can land on the other pitfall-gate arm.
        self.system = base.digest_system_prompt()
        self.requests = 0
        self.cut = False
        # The prompt of the whole chunk, which is the first one.
        self.whole = ""

    async def send(self, system: str, prompt: str) -> tuple[str, bool]:
        """One request, as ``(reply, cut)``. The request before it is reported once an answer
        was cut."""
        if self.cut:
            await base._report_progress(_PROGRESS.get(), "digest_part")
        model = self.model
        estimate = digest_cap.request_estimate(
            model._provider or "anthropic",
            model._model or get_settings().memory_summarizer_model,
            input_chars=len(system) + len(prompt),
            output_tokens=max(model._max_tokens or 0, base._DIGEST_MIN_MAX_TOKENS),
        )
        further = self.requests > 0
        async with digest_cap.request(model, self.key, further=further, estimate=estimate) as ok:
            if not ok:
                if digest_cap.reclaimed():
                    raise SummarizerReclaimedJobError("summarizer job was reclaimed", status=None)
                raise SummarizerDailyCapError("summarizer daily cap reached", status=None)
            self.requests += 1
            if not _SPLIT.get():
                return await model._complete(system, prompt), False
            try:
                return await model._complete(system, prompt, retry_cut=False), False
            except base.SummarizerTruncatedError as exc:
                self.cut = True
                return exc.text, True

    def prompt(self, part: _Part) -> str:
        """The user prompt of *part*. An uncut chunk gets the plain digest prompt."""
        transcript, context = self.model._transcript(part.turns), ""
        if self.cut:
            transcript = _CONTEXT_TAG_RE.sub("&lt;", transcript)
        if part.context:
            earlier = _CONTEXT_TAG_RE.sub("&lt;", part.context)
            context = f"<earlier_context>\n{earlier}\n</earlier_context>\n\n{_CONTEXT_RULE}\n\n"
        return base._digest_user_prompt(
            transcript, self.observation_date, part.known_facts, context=context
        )

    def parse(self, reply: str, prompt: str) -> dict[str, Any]:
        """The digest of *reply*, checked against *prompt* and, for a cut chunk, the whole one."""
        also = base._forged_digest_values(self.whole) if self.cut else frozenset()
        return base.parse_digest_xml(reply, prompt=prompt, also=also)

    async def digest(self, part: _Part, allowance: int) -> tuple[dict[str, Any], Turns]:
        """The digest of *part* with at most *allowance* requests, and the turns that it does not
        cover.

        The provenance check reads the whole prompt, not only its transcript: the known facts and
        the context hold third-party text too, so a value that is tag-delimited anywhere in that
        text is refused on the way back."""
        prompt, before, cut = self.prompt(part), self.requests, False
        self.whole = self.whole or prompt
        for system in (self.system, self.system + base._DIGEST_STRICTER_SUFFIX):
            reply, cut = await self.send(system, prompt)
            if cut:
                break
            if base._digest_is_valid(parsed := self.parse(reply, prompt)):
                return parsed, []
            if self.requests - before >= allowance:
                break
        if not cut:
            # Terminal quality-gate failure raises TRANSIENT (not a payload fault): the failover
            # driver then advances to the next candidate, which may satisfy the gate.
            raise base.SummarizerTransientError(
                "summarizer api digest failed validation twice", status=None
            )
        left = allowance - (self.requests - before)
        if left >= 2 and base._truncation_retry_enabled() and (halves := _halves(part.turns)):
            return await self.split(part, *halves, allowance=left)
        # Text before the root of a cut answer is not part of the digest.
        if root := base._DIGEST_ROOT_OPEN_RE.search(reply):
            reply = reply[root.start() :]
        if base._digest_is_valid(parsed := self.parse(reply, prompt)):
            logger.info("[memory] cut digest answer kept: its complete blocks are valid")
            return parsed, []
        raise base.SummarizerTruncatedError("summarizer output truncated", status=None)

    async def split(
        self, part: _Part, first: Turns, second: Turns, inside_turn: bool, *, allowance: int
    ) -> tuple[dict[str, Any], Turns]:
        """The merged digest of both halves of *part*. The first half gets half of *allowance*,
        rounded up, and the second half gets the rest."""
        logger.warn(f"[memory] digest answer cut, splitting the chunk, calls={self.requests}")
        before, digests, uncovered = self.requests, [], []
        failure: base.SummarizerError | None = None
        try:
            head = _Part(first, part.known_facts, part.context)
            digest, missed = await self.digest(head, allowance - allowance // 2)
            digests.append(digest)
            uncovered += missed
        except (
            base.SummarizerUnavailableError,
            base.SummarizerQuotaError,
            base.SummarizerNoGenerationError,
            base.SummarizerNoGenerationTransientError,
        ):
            # The endpoint refused. The second half would get the same answer.
            raise
        except base.SummarizerError as exc:
            if inside_turn:
                raise
            failure, uncovered = exc, list(first)
        known = [claim for digest in digests for claim in _claims(digest)] + part.known_facts
        try:
            tail = _Part(second, known, _context_of(first))
            digest, missed = await self.digest(tail, allowance - (self.requests - before))
            digests.append(digest)
            uncovered += missed
        except base.SummarizerError as exc:
            if inside_turn or not digests:
                raise exc if digest_cap.refused(self.key) else failure or exc
            failure, uncovered = exc, uncovered + second
        # A turn without an id cannot be named, so it must not be lost without a word.
        if failure and any("id" not in turn for turn in uncovered):
            raise failure
        return base._merge_digests(digests), uncovered


async def digest_chunk(
    model: base.ApiSummarizer,
    turns: Turns,
    *,
    observation_date: str,
    known_facts: list[str] | None,
) -> dict[str, Any]:
    """The digest of one chunk. It names the turns that a failed part left out."""
    key = hash(tuple((turn.get("id"), turn.get("ts")) for turn in turns))
    chunk = _Chunk(model, observation_date, key)
    part = _Part(turns, list(known_facts or []))
    digest, uncovered = await chunk.digest(part, MAX_CHUNK_REQUESTS)
    # The summaries of two halves join, so the joined one is new to the check.
    if chunk.cut and listed(digest["summary"], base._forged_digest_values(chunk.whole), "summary"):
        raise base.SummarizerTransientError("summarizer api digest failed validation", status=None)
    return name_turns(digest, uncovered)
