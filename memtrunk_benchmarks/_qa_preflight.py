"""The preflight of the QA runner: a few fixed calls that run before a paid run.

It uses the client of a real run, so it sends the same URL form, headers and key. It checks that the
route answers, that the served model is the one that was asked for, that the same prompt costs the
same prompt tokens twice, and that prompt tokens grow in a straight line with the prompt size, so
that nobody adds hidden context to a request. It sends the sampling fields and the request extras
of the real run, so an endpoint that refuses one of them stops the preflight. A small reasoning
question with the output limit of the real run shows whether thinking can use up the limit. The
straight-line fit also gives the characters for each token and the constant overhead of a request.
A run with ``--consolidate`` also puts one synthetic session through consolidation in a throwaway
store. The report never holds a key, a header value or a URL.
"""

from __future__ import annotations

import hmac
import json
import re
import secrets
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from memtrunk_memory.hooks_cli import enable_local_deep_memory, local_memory, local_transport

from . import _common, _qa_consolidate, _qa_judge, _qa_llm

UNIT: Final = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike\n"
SIZES: Final = (2, 10, 40, 100)
REPEAT_TOLERANCE: Final = 2
LINE_TOLERANCE_TOKENS: Final = 2
LINE_TOLERANCE_SHARE: Final = 0.02
FIXED_TOKENS_ALLOWED: Final = 40
PROBE_MAX_TOKENS: Final = 1024
SUMMARIZER_MAX_TOKENS: Final = 4096
REASONING_PROMPT: Final = "What is 17 times 23? Reply with the number only."
_SAMPLING_FIELD: Final = re.compile(r"\b(temperature|top_p|top_k)\b")
ECHO_NOTE: Final = "a chat completions route can echo the request, so this is an echo, not proof"
CANNOT_PROVE: Final = (
    "It cannot prove that no later prompt gets added context: a gateway can add context that "
    "depends on the question text, and the preflight only sends its own fixed prompts.",
    "It cannot prove that the gateway stores no request text. Read the stored records of the "
    "gateway before and after the run.",
    "It cannot read the state of the gateway: counters, stored text and logs. Compare them yourself.",
    "It cannot prove the served model on a route that echoes the name of the request.",
    "It cannot prove that the served model stays the same: a routing rule can change later. "
    "The run records the served model of every reply.",
    "It cannot prove what the model provider keeps or logs.",
    "It cannot find added context below the allowed fixed overhead of the shortest prompt.",
)
CONSOLIDATION_CANNOT_PROVE: Final = (
    "The consolidation calls come from the memory package. They send no extra headers, and their "
    "token counts are not visible to the runner or to --max-total-tokens.",
)


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    role: str
    passed: bool
    detail: str
    warn: bool = False


@dataclass(frozen=True, slots=True)
class Report:
    checks: tuple[Check, ...]
    calls: int
    consolidation: bool
    warnings: tuple[str, ...] = ()
    measured: Mapping[str, Mapping[str, float | None]] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)


def prompt_of(nonce: str, units: int) -> str:
    return f"Reply with the single word OK. Nonce {nonce}\n" + UNIT * units


def fit_line(points: Sequence[tuple[int, int]]) -> tuple[float, float]:
    """The least squares line ``tokens = slope * size + intercept`` through *points*."""
    count = len(points)
    mean_x = sum(x for x, _ in points) / count
    mean_y = sum(y for _, y in points) / count
    spread = sum((x - mean_x) ** 2 for x, _ in points)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / spread
    return slope, mean_y - slope * mean_x


def endpoint_fingerprint(
    settings: _qa_llm.QaSettings, key: bytes, *, consolidate: bool, limits: tuple[int, int]
) -> str:
    """A 16-character keyed hash of the endpoints, models, protocols, headers, request fields and
    output limits of a run.

    The key of the run directory makes the hash useless to anyone who only reads the manifest. The
    API keys and the header values go into the hash and into nothing else.
    """
    material = [
        [
            role,
            endpoint.base_url,
            endpoint.model,
            endpoint.protocol,
            endpoint.auth_style,
            endpoint.api_key,
            sorted((name.lower(), value) for name, value in endpoint.headers.items()),
            endpoint.temperature,
            endpoint.request_extra,
            *([endpoint.effort] if endpoint.effort else []),
        ]
        for role, endpoint in (("reader", settings.reader), ("judge", settings.judge))
    ]
    text = json.dumps([material, consolidate, limits], sort_keys=True)
    return hmac.new(key, text.encode(), "sha256").hexdigest()[:16]


async def _ask(
    chat: _qa_llm.Chat, prompt: str, max_tokens: int = PROBE_MAX_TOKENS
) -> tuple[_qa_llm.Reply | None, _qa_llm.QaLlmError | None]:
    """The reply, or None with the error that stopped the call."""
    try:
        return await chat.complete(prompt, max_tokens=max_tokens), None
    except _qa_llm.QaLlmError as exc:
        return None, exc


def _variable(role: str, name: str) -> str:
    return f"MEMTRUNK_QA_{'JUDGE_' * (role == 'judge')}{name}"


def request_fields(endpoint: _qa_llm.Endpoint) -> str:
    """The sampling field, the request extras and the effort that each request of the role carries."""
    sent = "not sent" if endpoint.temperature is None else f"{endpoint.temperature:g}"
    fields = (
        f"temperature {sent}, request extras {json.dumps(endpoint.request_extra, sort_keys=True)}"
    )
    return fields + (f", effort {endpoint.effort}" if endpoint.effort else "")


def _rejected(endpoint: _qa_llm.Endpoint, role: str, error: _qa_llm.RequestRejected) -> str:
    """The reason for a refused request. A refused field gets the setting that removes it."""
    sent = request_fields(endpoint)
    named = _SAMPLING_FIELD.search(str(error)) if error.status == 400 else None
    field = named.group(1) if named else None
    if field == "temperature" and endpoint.temperature is not None:
        fix = f"set {_variable(role, 'TEMPERATURE')}={_qa_llm.NOT_SENT} to send no temperature"
    elif field in endpoint.request_extra:
        fix = f"remove {field} from {_variable(role, 'REQUEST_EXTRA')}"
    else:
        return f"the endpoint refused the request ({sent}): {error}"
    return f"the endpoint refuses the field {field} ({sent}): {fix}: {error}"


def _served(role: str, requested: str, anthropic: bool, reply: _qa_llm.Reply) -> Check:
    named = reply.model or "no model"
    if _qa_llm.serves_model(requested, reply.model):
        note = "" if anthropic else f": {ECHO_NOTE}"
        return Check("served model", role, True, f"the reply names {named}{note}")
    if anthropic or reply.model:
        return Check("served model", role, False, f"the reply names {named}, not {requested}")
    return Check("served model", role, True, "the reply names no model: recorded only, not proven")


def _thinking_share(replies: Sequence[_qa_llm.Reply]) -> float | None:
    """The share of the output tokens that the replies spent on thinking, or None when none says."""
    reported = [r for r in replies if r.thinking_tokens is not None]
    if not (output := sum(r.completion_tokens for r in reported)):
        return None
    return round(sum(r.thinking_tokens or 0 for r in reported) / output, 3)


async def check_role(
    chat: _qa_llm.Chat,
    endpoint: _qa_llm.Endpoint,
    role: str,
    nonce: str,
    *,
    full: bool,
    limit: int = _qa_llm.DEFAULT_MAX_TOKENS,
) -> tuple[list[Check], int, dict[str, float | None]]:
    """The checks of one endpoint, the calls that they took and what they measured.

    The route, request fields, model and thinking checks use two calls. *full* adds four.
    """
    anthropic = endpoint.protocol == "anthropic"
    checks: list[Check] = []
    probe = max(PROBE_MAX_TOKENS, limit)
    first, error = await _ask(chat, prompt_of(nonce, SIZES[0]), probe)
    if first is None:
        if isinstance(error, _qa_llm.ModelMismatch):
            answered = Check("route", role, True, "the endpoint answered")
            return [answered, Check("served model", role, False, str(error))], 1, {}
        if isinstance(error, _qa_llm.RequestRejected) and error.status == 400:
            return [Check("request fields", role, False, _rejected(endpoint, role, error))], 1, {}
        return [Check("route", role, False, str(error))], 1, {}
    checks.append(Check("route", role, True, "the endpoint answered"))
    checks.append(
        Check(
            "request fields",
            role,
            True,
            f"the endpoint accepted the request fields of the run: {request_fields(endpoint)}",
        )
    )
    checks.append(_served(role, endpoint.model, anthropic, first))
    if not first.prompt_tokens:
        checks.append(
            Check("usage", role, False, "the reply reports no token usage: no token check can work")
        )
        return checks, 1, {}
    replies, calls = [first], 1
    reasoning, error = await _ask(chat, REASONING_PROMPT, limit)
    calls += 1
    if reasoning is None:
        checks.append(
            Check(
                "thinking limit",
                role,
                False,
                f"a small reasoning question with the output limit of {limit} tokens failed: "
                f"{error}",
            )
        )
        return checks, calls, {}
    replies.append(reasoning)
    spent = (
        ""
        if reasoning.thinking_tokens is None
        else f", {reasoning.thinking_tokens} of them thinking"
    )
    checks.append(
        Check(
            "thinking limit",
            role,
            True,
            f"a small reasoning question with the output limit of {limit} tokens returned answer "
            f"text in {reasoning.completion_tokens} output tokens{spent}",
        )
    )
    if not full:
        return checks, calls, {"thinking_share": _thinking_share(replies)}
    second, error = await _ask(chat, prompt_of(nonce, SIZES[0]), probe)
    calls += 1
    if second is None:
        return [*checks, Check("repeat", role, False, str(error))], calls, {}
    replies.append(second)
    gap = abs(first.prompt_tokens - second.prompt_tokens)
    checks.append(
        Check(
            "repeat",
            role,
            gap <= REPEAT_TOLERANCE,
            f"two identical prompts cost {first.prompt_tokens} and {second.prompt_tokens} prompt "
            f"tokens (allowed gap {REPEAT_TOLERANCE})",
        )
    )
    points = [(len(prompt_of(nonce, SIZES[0])), first.prompt_tokens)]
    for units in SIZES[1:]:
        prompt = prompt_of(nonce, units)
        reply, error = await _ask(chat, prompt, probe)
        calls += 1
        if reply is None:
            return [*checks, Check("linearity", role, False, str(error))], calls, {}
        replies.append(reply)
        points.append((len(prompt), reply.prompt_tokens))
    slope, intercept = fit_line(points)
    worst = max(
        (abs(tokens - (slope * size + intercept)) - LINE_TOLERANCE_SHARE * tokens, size, tokens)
        for size, tokens in points
    )
    straight = worst[0] <= LINE_TOLERANCE_TOKENS
    checks.append(
        Check(
            "linearity",
            role,
            straight,
            f"prompt tokens over {len(points)} sizes ({', '.join(str(t) for _, t in points)}) "
            + (
                "lie on one straight line"
                if straight
                else f"leave the line by more than {LINE_TOLERANCE_TOKENS} tokens plus "
                f"{LINE_TOLERANCE_SHARE:.0%} at {worst[1]} characters"
            ),
        )
    )
    shortest_size, shortest_tokens = points[0]
    allowed = shortest_size // 2 + FIXED_TOKENS_ALLOWED
    checks.append(
        Check(
            "overhead",
            role,
            shortest_tokens <= allowed,
            f"the shortest prompt of {shortest_size} characters costs {shortest_tokens} prompt "
            f"tokens (allowed {allowed})",
        )
    )
    measured: dict[str, float | None] = {"thinking_share": _thinking_share(replies)}
    if slope > 0:
        measured |= {"chars_per_token": round(1 / slope, 3), "overhead_tokens": round(intercept, 1)}
        checks.append(
            Check(
                "measured ratio",
                role,
                True,
                f"{1 / slope:.2f} characters for each prompt token and a constant overhead of "
                f"{intercept:.0f} tokens for each request, from the straight-line fit",
            )
        )
    return checks, calls, measured


def synthetic_case(nonce: str) -> _common.Case:
    lines = (
        (
            "user",
            "Maya",
            f"I adopted a golden retriever puppy named Biscuit last weekend. Code {nonce}.",
        ),
        ("assistant", "Bot", "Congratulations on Biscuit. Are you enrolling the puppy in a class?"),
        (
            "user",
            "Maya",
            "Yes, I enrolled Biscuit in an obedience class at the Riverside Park center.",
        ),
        (
            "assistant",
            "Bot",
            "Obedience classes help a puppy a lot. Classes at Riverside Park start in June.",
        ),
        ("user", "Maya", "I also plan a trip to Banff in July and I will bring Biscuit along."),
        ("assistant", "Bot", "Banff in July sounds good. Pack water and a leash for Biscuit."),
    )
    turns = tuple(
        _common.Turn(f"preflight:{n}", role, speaker, text)
        for n, (role, speaker, text) in enumerate(lines)
    )
    session = _common.Session(
        "preflight-session", "8 May, 2023", "2023-05-08T10:00:00+00:00", turns
    )
    return _common.Case("preflight", (session,), ())


THINKING_ADVICE: Final = (
    "The memory package sends no thinking setting and has no public setting for one, and the "
    "limits and extras of the reader and the judge do not apply to its calls. What applies is the "
    "default thinking of the model on this route. Ask the owner of the gateway to turn thinking "
    "off for this model, or choose another summarizer model."
)

VERDICT_PROMPT: Final = (
    "I will give you a question, a correct answer, and a response from a model. Answer yes if the "
    "response contains the correct answer. Otherwise, answer no.\n\nQuestion: What is 2 plus 2?\n\n"
    "Correct Answer: 4\n\nModel Response: 4\n\n"
    "Is the model response correct? Answer yes or no only."
)
BARE_ADVICE: Final = (
    "The runner scores a reply by the upstream rule that the word yes occurs anywhere in it, so a "
    "reply that reasons can score wrongly. Set MEMTRUNK_QA_JUDGE_MAX_TOKENS=10 and turn thinking "
    "off for the judge through MEMTRUNK_QA_JUDGE_REQUEST_EXTRA. At that limit the judge must "
    "answer with one word, and a longer reply is an error."
)


async def check_verdict(judge: _qa_llm.Chat, limit: int) -> Check:
    """One judge-shaped prompt with the judge settings of the run: is the reply a bare verdict?"""
    reply, error = await _ask(judge, VERDICT_PROMPT, limit)
    if reply is None:
        return Check("bare verdict", "judge", False, f"the judge-shaped probe failed: {error}")
    if _qa_judge.is_ambiguous_verdict(reply.text):
        words = len(reply.text.split())
        detail = f"the judge reply to a judge-shaped prompt is no bare verdict ({words} words). "
        return Check("bare verdict", "judge", True, detail + BARE_ADVICE, warn=True)
    return Check(
        "bare verdict",
        "judge",
        True,
        "the judge answered a judge-shaped prompt with a bare verdict",
    )


async def check_summarizer_key(probe: _qa_llm.Chat, nonce: str) -> Check:
    """One call that the memory package could send: the key in x-api-key, no other header, no
    sampling field, no request extra and the output limit of a digest call."""
    reply, error = await _ask(probe, prompt_of(nonce, SIZES[0]), SUMMARIZER_MAX_TOKENS)
    if isinstance(error, _qa_llm.EmptyReply):
        return Check(
            "summarizer reply",
            "summarizer",
            False,
            f"a call like the summarizer calls, with an output limit of {SUMMARIZER_MAX_TOKENS} "
            "tokens, returned no answer text. A digest from such a reply is empty. "
            f"{THINKING_ADVICE}",
        )
    if reply is None:
        return Check(
            "summarizer key header",
            "summarizer",
            False,
            "the call with the key in the x-api-key header failed, and the memory package sends "
            f"its summarizer key only there, with no extra header: {error}",
        )
    return Check("summarizer key header", "summarizer", True, "the route accepts x-api-key")


async def check_consolidation(setup: _qa_consolidate.Setup, nonce: str) -> Check:
    """One synthetic session through consolidation in a throwaway store. The embedder stays off."""
    case = synthetic_case(nonce)
    user = f"preflight~{secrets.token_hex(4)}"
    try:
        with tempfile.TemporaryDirectory(prefix="memtrunk-preflight-") as state:
            _common.isolated_environment(Path(state), offline=True)
            with _qa_consolidate.summarizer_environment(setup):
                async with local_memory():
                    send = local_transport(user)
                    client = _common.McpClient(_qa_consolidate.draining(send))
                    await enable_local_deep_memory(user, _common.PROJECT)
                    await _common.ingest(client, _replace_user(case, user), consolidate=True)
                    await _qa_consolidate.check_case(
                        client,
                        user,
                        case="the synthetic session",
                        sessions=case.sessions,
                        setup=setup,
                    )
    except _qa_llm.QaLlmError as exc:
        return Check(
            "consolidation",
            "summarizer",
            False,
            f"{exc}. A possible cause: the model returned only a thinking block for a digest "
            f"request, so the digest was empty. {THINKING_ADVICE}",
        )
    return Check(
        "consolidation", "summarizer", True, "an LLM digest exists for the synthetic session"
    )


def _replace_user(case: _common.Case, user: str) -> _common.Case:
    return _common.Case(user, case.sessions, case.questions)


async def run(
    settings: _qa_llm.QaSettings,
    reader: _qa_llm.Chat,
    judge: _qa_llm.Chat,
    *,
    setup: _qa_consolidate.Setup | None,
    limits: tuple[int, int] = (_qa_llm.DEFAULT_MAX_TOKENS, _qa_llm.DEFAULT_MAX_TOKENS),
    summarizer_probe: _qa_llm.Chat | None = None,
    warnings: Sequence[str] = (),
    bare_verdict: bool = True,
) -> Report:
    nonce = secrets.token_hex(8)
    reader_checks, calls, reader_measured = await check_role(
        reader, settings.reader, "reader", nonce, full=True, limit=limits[0]
    )
    same = (settings.judge.base_url, settings.judge.api_key, dict(settings.judge.headers)) == (
        settings.reader.base_url,
        settings.reader.api_key,
        dict(settings.reader.headers),
    )
    judge_checks, judge_calls, judge_measured = await check_role(
        judge, settings.judge, "judge", nonce, full=not same, limit=limits[1]
    )
    checks = [*reader_checks, *judge_checks]
    extra_calls = 0
    if bare_verdict and all(check.passed for check in judge_checks):
        checks.append(await check_verdict(judge, limits[1]))
        extra_calls += 1
    if setup is not None:
        if summarizer_probe is not None:
            checks.append(await check_summarizer_key(summarizer_probe, nonce))
            extra_calls += 1
        if all(check.passed for check in checks):
            checks.append(await check_consolidation(setup, nonce))
    measured = {
        role: found
        for role, found in (("reader", reader_measured), ("judge", judge_measured))
        if found
    }
    return Report(
        tuple(checks),
        calls + judge_calls + extra_calls,
        setup is not None,
        tuple(warnings),
        measured,
    )


def format_report(report: Report) -> str:
    lines = [
        f"preflight: {report.calls} calls to the endpoint"
        + (", and one synthetic session through consolidation" if report.consolidation else "")
    ]
    lines += [
        f"  {'WARN' if check.warn else 'PASS' if check.passed else 'STOP'}  {check.name} "
        f"({check.role}): {check.detail}"
        for check in report.checks
    ]
    if report.warnings:
        lines.append("warnings:")
        lines += [f"  - {text}" for text in report.warnings]
    lines.append("what this preflight cannot prove:")
    lines += [f"  - {text}" for text in CANNOT_PROVE]
    if report.consolidation:
        lines += [f"  - {text}" for text in CONSOLIDATION_CANNOT_PROVE]
    failed = [check for check in report.checks if not check.passed]
    lines.append(
        "result: PASS"
        if not failed
        else f"result: STOP ({len(failed)} of {len(report.checks)} checks failed)"
    )
    return "\n".join(lines)


def as_json(report: Report) -> dict[str, Any]:
    return {
        "passed": report.passed,
        "calls": report.calls,
        "warnings": list(report.warnings),
        "measured": report.measured,
        "checks": [
            {"name": c.name, "role": c.role, "passed": c.passed, "warn": c.warn, "detail": c.detail}
            for c in report.checks
        ],
        "cannot_prove": [*CANNOT_PROVE, *(CONSOLIDATION_CANNOT_PROVE * report.consolidation)],
    }


def as_record(report: Report, fingerprint: str) -> dict[str, Any]:
    """What the run directory keeps: the verdicts and the fingerprint, never a detail text."""
    return {
        "schema": 1,
        "passed": report.passed,
        "endpoint_fingerprint": fingerprint,
        "consolidation": report.consolidation,
        "calls": report.calls,
        "measured": report.measured,
        "checks": [
            {"name": check.name, "role": check.role, "passed": check.passed, "warn": check.warn}
            for check in report.checks
        ],
    }
