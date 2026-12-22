"""The consolidated arm of the QA runner: the summarizer settings, the checks and the manifest block.

Consolidation turns the sessions of a case into digests, facts and procedures with an LLM
summarizer inside the memory package. The runner points that summarizer at the reader endpoint and
model, turns consolidation on in its own throwaway store, and stops a run when a case did not get
its LLM digests. A silent fallback to the extractive digest would score the wrong corpus.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from memtrunk_memory.hooks_cli import (
    Transport,
    consolidation_digests,
    consolidation_switches,
    digested_session_ids,
    drain_local_enrichment,
    effective_min_content_chars,
    estimated_case_spend,
    fallback_daily_cap_usd,
    forget_summarizer_settings,
    unenriched_turns,
)

from . import _common, _qa_cost, _qa_llm

_PROVIDER: Final = "MEMORY_SUMMARIZER_PROVIDER"
_BASE_URL: Final = "MEMORY_SUMMARIZER_BASE_URL"
_MODEL: Final = "MEMORY_SUMMARIZER_MODEL"
_KEY: Final = "MEMORY_SUMMARIZER_API_KEY"
_GATEWAY: Final = "MEMORY_GATEWAY_URL"
_NO_GATEWAY: Final = "http://qa-runner.invalid"
_NAMES: Final = (_PROVIDER, _BASE_URL, _MODEL, _KEY, _GATEWAY)
_NAMED_IDS: Final = 5
_VERSION_SUFFIX: Final = "/v1"
LOOKAHEAD_KEY: Final = "consolidationLookahead"
_SUMMARIZER_PREFIX: Final = "MEMORY_SUMMARIZER_"
# The switches that turn an LLM write-path feature on, with the variable that sets each one.
WRITE_PATH_SWITCHES: Final = {
    "memorySynthesisEnabled": "MEMORY_SYNTHESIS_ENABLED",
    "memoryDigestPitfallEnabled": "MEMORY_DIGEST_PITFALL_ENABLED",
    "memoryDedupAdjudicatorEnabled": "MEMORY_DEDUP_ADJUDICATOR_ENABLED",
    "memoryKnownFactsEnabled": "MEMORY_KNOWN_FACTS_ENABLED",
    "memoryFactQualityGateEnabled": "MEMORY_FACT_QUALITY_GATE_ENABLED",
}


class ConsolidationError(_qa_llm.QaLlmError):
    """The consolidated arm cannot run or a case was not consolidated. The message is safe to print."""


@dataclass(frozen=True, slots=True)
class Setup:
    """The summarizer of a consolidated run. A smoke run uses the offline fake summarizer."""

    smoke: bool
    model: str
    base_url: str
    api_key: str = field(repr=False)


def plan(settings: _qa_llm.QaSettings | None) -> Setup:
    """The summarizer setup from the reader endpoint, or the fake one when there is no endpoint."""
    if settings is None:
        return Setup(True, "none", "", "")
    reader = settings.reader
    if reader.protocol != "anthropic":
        raise ConsolidationError(
            "--consolidate needs MEMTRUNK_QA_PROTOCOL=anthropic: the memory package sends its "
            "summarizer calls as Anthropic messages"
        )
    if not reader.base_url.endswith(_VERSION_SUFFIX):
        raise ConsolidationError(
            "--consolidate needs MEMTRUNK_QA_BASE_URL to end with /v1: the summarizer posts to the "
            "same /v1/messages route as the reader"
        )
    return Setup(False, reader.model, reader.base_url.removesuffix(_VERSION_SUFFIX), reader.api_key)


def check_switches(
    values: Mapping[str, Any] | None = None, *, lookahead: int = 1
) -> dict[str, bool]:
    """Stop a consolidated run when a write-path switch is off. Return the five values.

    A run with a switch off writes another corpus than the one that the shipped settings write.
    A run with a *lookahead* above 1 is the one exception: it needs known facts off, because the
    lookahead has no effect while the digest prompt carries known facts. It stops when they are on."""
    values = consolidation_switches() if values is None else values
    if lookahead <= 1:
        exempt: frozenset[str] = frozenset()
    elif values["memoryKnownFactsEnabled"] is True and values["memoryKnownFactsK"] > 0:
        raise ConsolidationError(
            f"--consolidation-lookahead {lookahead} has no effect while known facts are on: each "
            "digest then waits for the sessions before it. Set MEMORY_KNOWN_FACTS_ENABLED=false "
            "(or MEMORY_KNOWN_FACTS_K=0), or drop the option"
        )
    else:
        exempt = frozenset({"memoryKnownFactsEnabled"})
    if off := [n for n in WRITE_PATH_SWITCHES if n not in exempt and values[n] is not True]:
        named = ", ".join(f"{name} ({WRITE_PATH_SWITCHES[name]})" for name in off)
        raise ConsolidationError(
            f"--consolidate needs every write-path switch on, and these are off: {named}. Set "
            "each one to true, or leave its variable unset"
        )
    return {name: values[name] is True for name in WRITE_PATH_SWITCHES}


def check_summarizer_env(env: Mapping[str, str], *, allow: bool) -> str:
    """Stop a raw run when a summarizer variable is set. Return ``absent`` or ``allowed``.

    A raw run must prove that no LLM wrote its corpus. The message names the variables and never
    their values."""
    if not (present := sorted(name for name in env if name.startswith(_SUMMARIZER_PREFIX))):
        return "absent"
    if allow:
        return "allowed"
    raise ConsolidationError(
        f"a raw run found {', '.join(present)} in the environment. Unset them, add --consolidate, "
        "or pass --allow-summarizer-env: the run is raw only when summarizer_calls.jsonl stays "
        "empty"
    )


def check_write_path(
    setup: Setup | None, env: Mapping[str, str], *, allow_env: bool, lookahead: int = 1
) -> dict[str, Any]:
    """Run the check of the mode and return what the manifest records about the write path.

    A consolidated run records its *lookahead* as a build fact, also when it is 1: the stored
    corpus is the same for every value, so the value is volatile and no twin or merge compares it."""
    if setup:
        return {
            "mode": "llm",
            "switches": check_switches(lookahead=lookahead),
            "summarizerEnv": None,
            LOOKAHEAD_KEY: lookahead,
        }
    return {
        "mode": "raw",
        "switches": None,
        "summarizerEnv": check_summarizer_env(env, allow=allow_env),
    }


def manifest_block(setup: Setup) -> dict[str, Any]:
    """The part of the manifest ``memory`` block that a consolidated run adds."""
    return {
        "consolidation": "on",
        "corpus": "raw turns, digests, facts and procedures",
        "summarizer": {
            "provider": "fake" if setup.smoke else "api",
            "model": setup.model,
            "protocol": "none" if setup.smoke else "anthropic",
            "key_header": "none" if setup.smoke else "x-api-key",
            "extra_headers_sent": False,
        },
        "consolidation_switches": consolidation_switches(),
    }


@contextlib.contextmanager
def summarizer_environment(setup: Setup) -> Iterator[None]:
    """Set the summarizer variables for the time that the store is open, then put them back.

    The memory settings read the key from the process environment only, so the key sits in
    ``os.environ`` of this process for this time: it goes to no argument vector, file, log line or
    child process, and it leaves the environment when the store closes.

    The memory package adds a usage accounting header to a call whose base URL is the gateway URL
    of the instance. An empty URL falls back to the loopback address of the process, so the runner
    sets a URL that no summarizer uses, and the summarizer never sends an extra header. At the
    end the cached settings and the cached summarizer are dropped, because they hold the key. They
    are dropped at the start too: code that ran before the context can have built them without the
    key, and a stale copy would hide it.
    """
    values = {_GATEWAY: _NO_GATEWAY} | (
        {_PROVIDER: "fake"}
        if setup.smoke
        else {
            _PROVIDER: "api",
            _BASE_URL: setup.base_url,
            _MODEL: setup.model,
            _KEY: setup.api_key,
        }
    )
    saved = {name: os.environ.get(name) for name in _NAMES}
    os.environ.update(values)
    forget_summarizer_settings()
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        forget_summarizer_settings()


def draining(send: Transport) -> Transport:
    """Wrap a transport so each ``memory_consolidate`` call finds every turn of its session enriched.

    One enrichment batch runs before each digest, and the batch size shrinks after a failed embed
    call, so without this a digest could cover a part of its session.
    """

    async def wrapped(payload: Any) -> tuple[int, Any]:
        if isinstance(payload, dict) and payload.get("method") == "tools/call":
            if payload.get("params", {}).get("name") == "memory_consolidate":
                await drain_local_enrichment()
        return await send(payload)

    return wrapped


def sessions_without_qualifying_turn(
    sessions: Sequence[_common.Session], speakers: _common.Speakers, floor: int
) -> tuple[str, ...]:
    """The ids of the sessions that hold no captured turn of *floor* characters or more.

    The memory package enriches no turn below its floor, so such a session has no working turn
    and its consolidation job ends with no summarizer call and no digest."""
    return tuple(
        session.id
        for session in sessions
        if not any(_common.captured_chars(turn, speakers) >= floor for turn in session.turns)
    )


def _named(ids: Sequence[str] | set[str]) -> str:
    shown = sorted(ids)[:_NAMED_IDS]
    return ", ".join(shown) + (" and more" if len(ids) > len(shown) else "")


async def check_case(
    client: _common.McpClient,
    store_user: str,
    *,
    case: str,
    sessions: Sequence[_common.Session],
    setup: Setup,
    speakers: _common.Speakers = "role",
) -> dict[str, Any]:
    """Read the store of one ingested case and stop unless the LLM digests are the expected ones.

    A session has a digest if and only if it holds a captured turn of at least the memory floor
    of characters. The sets of the sessions with no digest and of the sessions with no such turn
    must be equal."""
    status = (await client.tool("memory_status", {"project": _common.PROJECT}))["structuredContent"]
    digests = await consolidation_digests(store_user)
    llm = bool(status["llmEndpointConfigured"])
    wrong_corpus = "a score on this corpus would not be a consolidated score"
    if not setup.smoke and not llm:
        raise ConsolidationError(
            f"{case}: the store has no LLM summarizer, so digests would come from the extractive "
            f"fallback: {wrong_corpus}"
        )
    if digests["extractive"]:
        raise ConsolidationError(
            f"{case}: {digests['extractive']} of {digests['rows']} digests came from the extractive "
            f"fallback, not from the LLM: {wrong_corpus}"
        )
    if left := status["tierCounts"].get("working", 0):
        raise ConsolidationError(
            f"{case}: {left} captured turns are still in the working tier, so no digest covers "
            f"them: {wrong_corpus}"
        )
    if waiting := await unenriched_turns(store_user):
        raise ConsolidationError(
            f"{case}: {waiting} captured turns wait in the capture inbox after the enrichment, so "
            f"no digest covers them: {wrong_corpus}"
        )
    floor = effective_min_content_chars()
    undigested = sessions_without_qualifying_turn(sessions, speakers, floor)
    missing = {session.id for session in sessions} - await digested_session_ids(store_user)
    if unexpected := missing - set(undigested):
        raise ConsolidationError(
            f"{case}: {len(unexpected)} of {len(sessions)} sessions have no digest and hold a turn "
            f"of at least {floor} characters, so the summarizer failed or was skipped "
            f"({_named(unexpected)}): {wrong_corpus}"
        )
    if surplus := set(undigested) - missing:
        raise ConsolidationError(
            f"{case}: {len(surplus)} sessions have a digest and hold no turn of at least {floor} "
            f"characters, so the digests do not match the captured turns ({_named(surplus)}): "
            f"{wrong_corpus}"
        )
    return {
        "measured": "consolidated",
        "llm_summarizer_configured": llm,
        "consolidated_sessions": digests["sessions"],
        "digest_rows": digests["rows"],
        "undigested_sessions": {
            "count": len(undigested),
            "session_ids": list(undigested),
            "reason": f"no turn at or above the memory floor of {floor} characters",
        },
        "tier_counts": status["tierCounts"],
        "graph_counts": status["graphCounts"],
    }


async def check_raw(client: _common.McpClient, store_user: str, *, case: str) -> dict[str, Any]:
    """Read the store of one raw case and stop when it holds a digest: it would not be a raw corpus."""
    status = (await client.tool("memory_status", {"project": _common.PROJECT}))["structuredContent"]
    digests = await consolidation_digests(store_user)
    if digests["rows"]:
        raise ConsolidationError(
            f"{case}: the store holds {digests['rows']} digests, so a score on this corpus would "
            "not be a raw-turn score"
        )
    if derived := sum(status["tierCounts"].get(tier, 0) for tier in ("semantic", "procedural")):
        raise ConsolidationError(
            f"{case}: the store holds {derived} semantic or procedural rows, so a score on this "
            "corpus would not be a raw-turn score"
        )
    return {
        "measured": "raw",
        "digest_rows": 0,
        "tier_counts": status["tierCounts"],
        "llm_summarizer_configured": bool(status["llmEndpointConfigured"]),
    }


def recalled_counts(items: list[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    """How many recalled items sit in each tier and have each role, for the recall row."""
    counts: dict[str, dict[str, int]] = {"by_tier": {}, "by_role": {}}
    for item in items:
        for kind, key in (("by_tier", "tier"), ("by_role", "role")):
            counts[kind][str(item[key])] = counts[kind].get(str(item[key]), 0) + 1
    return {kind: dict(sorted(found.items())) for kind, found in counts.items()}


def _session_size(session: _common.Session) -> tuple[int, int]:
    """The rendered characters of a session and the digest chunks that they need."""
    chars = sum(len(f"[{session.when}] {t.speaker}: {t.text}") + 1 for t in session.turns)
    return chars, _qa_cost.digest_chunks(chars, len(session.turns))


def spend_note(cases: Sequence[_common.Case], model: str) -> str:
    """One line on the daily spend cap of the memory package for the largest case of the run.

    The package serves a user from the LLM summarizer only while the estimated digest spend of
    that user in the UTC day stays under a cap. The runner makes one user for each case. Past the
    cap the digests silently come from the extractive fallback, the run stops at that case, and a
    resume stops there again. The runner cannot raise the cap: the stored row that does it
    carries its own endpoint key.
    """
    cap = fallback_daily_cap_usd()
    worst: tuple[float, float, int] = (0.0, 0.0, 0)
    for case in cases:
        sizes = [_session_size(session) for session in case.sessions]
        low, high = estimated_case_spend(
            model, sizes, adjudicator_prompt_chars=_qa_cost.ADJUDICATOR_PROMPT_CHARS
        )
        worst = max(worst, (high, low, len(sizes)))
    high, low, count = worst
    shown = (
        f"the largest case has {count} sessions and an estimated daily spend of "
        f"{low:.2f} to {high:.2f} USD"
    )
    if high >= cap:
        return (
            f"warning: {shown}. The memory package serves a user from the LLM summarizer only "
            f"below {cap:.2f} USD a day. Past it, digests come from the extractive fallback, the "
            "run stops at that case, and a resume stops there again. The estimate uses the "
            "catalog price of the model, or the floor of the package for a model with no price."
        )
    return (
        f"note: {shown}, under the {cap:.2f} USD a day that the memory package allows for each "
        "user."
    )
