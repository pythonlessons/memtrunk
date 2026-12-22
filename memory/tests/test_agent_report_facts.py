"""The agent report facts stage: typed rows derived from one committed report.

The embedder is the fake provider and the summarizer call is a stub, so no test loads a model or
opens a network connection. The stage runs the real fence, the real dedup path and a real SQLite
database.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from sqlalchemy import select, update

from memtrunk_memory.clients.embedder_client import reset_models_for_testing
from memtrunk_memory.ingestion import agent_report_facts as facts_stage
from memtrunk_memory.ingestion.agent_report_facts import ReportFactsJob, extract_report_facts
from memtrunk_memory.ingestion.consolidation_throttle import RateLimiter
from memtrunk_memory.ingestion.single_attempt import SummarizerSingleAttemptError
from memtrunk_memory.ingestion.summarizer import ApiSummarizer, reset_summarizer_for_testing
from memtrunk_memory.repositories import session_erasure
from memtrunk_memory.shared import knob_store, runtime_config
from memtrunk_memory.shared.llm_vocab import ACCEPT_TRUNCATED_HEADER
from memtrunk_memory.shared.models import (
    MEMORY_NON_PROMOTABLE_ORIGIN_CLASSES,
    DigestSpendDaily,
    MemoryAttemptFence,
    SessionMemory,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.settings_support import reset_settings_caches

KNOB = "memoryAgentReportFactsEnabled"
PROJECT = "/w/acme"
REPORT_ID = 4242
CONSENT = "2026-10-01T00:00:00.000Z"
FACT = "The memory service keeps its own database so that its schema history stays separate."
PROCEDURE = "Run the memory migrations with alembic upgrade head before starting the service."
REPLY = (
    "<digest><title>Memory service layout</title>"
    "<summary>The report explains the separate memory database and the startup step.</summary>"
    f'<fact type="architecture" confidence="0.8">{FACT}</fact>'
    f"<procedure>{PROCEDURE}</procedure></digest>"
)


def _job(**overrides: Any) -> ReportFactsJob:
    values: dict[str, Any] = {
        "user_id": "owner",
        "project": PROJECT,
        "session_id": "session",
        "report_id": REPORT_ID,
        "content": "The subagent split the memory database from the gateway database.",
        "ts": "2026-10-02T00:00:00.000Z",
        "subject_key": "subject-1",
        "consent": CONSENT,
        "pricing": {"input": 3.0, "output": 15.0},
        "cap": 100.0,
        "source_origins": frozenset({"agent"}),
    }
    return ReportFactsJob(**(values | overrides))


def _summarizer(reply: Any = REPLY) -> SimpleNamespace:
    send = (
        AsyncMock(side_effect=reply)
        if isinstance(reply, Exception)
        else AsyncMock(return_value=reply)
    )
    return SimpleNamespace(complete_single_attempt=send)


async def _always() -> bool:
    return True


async def _never() -> bool:
    return False


def _set_knob(enabled: Any) -> None:
    knob_store._cache = {KNOB: enabled}
    knob_store._normalized_cache = None


@pytest.fixture(autouse=True)
def owner_consent(monkeypatch):
    """The memory-side database has no owner rows, so the lock-and-compare read is stubbed."""
    enrollment = AsyncMock(return_value=CONSENT)
    monkeypatch.setattr(facts_stage.report_repository, "enrollment", enrollment)
    # The job names a report row that no test stores, so the source check is stubbed.
    monkeypatch.setattr(facts_stage, "require_sources", AsyncMock())
    return enrollment


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_SUMMARIZER_PROVIDER", "fake")
    reset_settings_caches()
    reset_models_for_testing()
    reset_summarizer_for_testing()
    yield
    knob_store._cache = None
    knob_store._normalized_cache = None
    reset_models_for_testing()
    reset_summarizer_for_testing()
    reset_settings_caches()


async def _run(summarizer: SimpleNamespace, *, eligible=_always, **job_overrides: Any) -> str:
    return await extract_report_facts(
        get_memory_sessionmaker(),
        _job(**job_overrides),
        summarizer=summarizer,
        eligible=eligible,
        limiter=RateLimiter(),
    )


async def _rows(model: Any) -> list[Any]:
    async with get_memory_sessionmaker()() as session:
        return list((await session.scalars(select(model))).all())


async def _assert_nothing_written() -> None:
    assert await _rows(SessionMemory) == []
    assert await _rows(MemoryAttemptFence) == []
    assert await _rows(DigestSpendDaily) == []


def test_the_knob_is_off_unless_it_holds_a_literal_true():
    assert runtime_config.agent_report_facts_enabled() is False
    for stored, expected in [
        (True, True),
        (False, False),
        (1, False),
        ("true", False),
        (None, False),
    ]:
        _set_knob(stored)
        assert runtime_config.agent_report_facts_enabled() is expected


async def test_off_makes_no_llm_call_and_writes_nothing(db_engine_concurrent):
    summarizer = _summarizer()
    for stored in (False, 1, "true"):
        _set_knob(stored)
        assert await _run(summarizer) == "off"
    summarizer.complete_single_attempt.assert_not_awaited()
    await _assert_nothing_written()


async def test_on_writes_typed_rows_with_the_report_lineage(db_engine_concurrent):
    _set_knob(True)
    summarizer = _summarizer()
    assert await _run(summarizer) == "written"
    summarizer.complete_single_attempt.assert_awaited_once()
    assert summarizer.complete_single_attempt.await_args.kwargs == {
        "max_tokens": facts_stage.MAX_TOKENS,
        "no_persist": True,
    }
    rows = {row.tier: row for row in await _rows(SessionMemory)}
    assert set(rows) == {"semantic", "procedural"}
    for tier, role, content in [("semantic", "fact", FACT), ("procedural", "procedure", PROCEDURE)]:
        row = rows[tier]
        assert (row.role, row.content) == (role, content)
        assert (row.userId, row.project, row.originClass) == ("owner", PROJECT, "agent")
        assert row.sourceIds == [REPORT_ID]
        assert row.sessionId is None
        assert row.sessionKind is None
    (fence,) = await _rows(MemoryAttemptFence)
    assert (fence.family, fence.status, fence.subjectKey) == (
        facts_stage.FACTS_FAMILY,
        "settled",
        "subject-1",
    )


@pytest.mark.parametrize(
    ("linked", "remaining"), [(True, 0), (False, 2)], ids=["report-lineage", "no-lineage-control"]
)
async def test_session_erasure_removes_the_derived_rows_through_the_report_lineage(
    db_engine_concurrent, linked, remaining
):
    """The derived rows carry no sessionId. Only the report id in their sourceIds reaches them."""
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add(
            SessionMemory(
                id=REPORT_ID,
                userId="owner",
                sessionId="session",
                project=PROJECT,
                ts=CONSENT,
                enrichedAt=CONSENT,
                role="agent_reported",
                tier="agent_reported",
                content="The report text.",
                originClass="agent",
                sessionKind="subagent",
            )
        )
    _set_knob(True)
    assert await _run(_summarizer()) == "written"
    assert len(await _rows(SessionMemory)) == 3
    async with get_memory_sessionmaker()() as session, session.begin():
        if not linked:
            await session.execute(
                update(SessionMemory).where(SessionMemory.id != REPORT_ID).values(sourceIds=[])
            )
        await session_erasure.remove(
            session, user_id="owner", project=PROJECT, session_ids=["session"]
        )
    survivors = await _rows(SessionMemory)
    assert len(survivors) == remaining
    assert all(row.id != REPORT_ID and row.sessionId is None for row in survivors)


async def test_the_second_run_never_repeats_the_paid_call(db_engine_concurrent):
    _set_knob(True)
    summarizer = _summarizer()
    assert await _run(summarizer) == "written"
    assert await _run(summarizer) != "written"
    summarizer.complete_single_attempt.assert_awaited_once()
    assert len(await _rows(SessionMemory)) == 2


@pytest.mark.parametrize(
    ("status", "overrides", "eligible"),
    [
        ("no_project", {"project": None}, _always),
        ("untrusted_source", {"source_origins": frozenset({"agent", "untrusted"})}, _always),
        ("ineligible", {}, _never),
    ],
)
async def test_a_skipped_stage_makes_no_call_and_claims_nothing(
    db_engine_concurrent, status, overrides, eligible
):
    _set_knob(True)
    summarizer = _summarizer()
    assert await _run(summarizer, eligible=eligible, **overrides) == status
    summarizer.complete_single_attempt.assert_not_awaited()
    await _assert_nothing_written()


async def test_the_consent_check_runs_again_before_the_write(db_engine_concurrent):
    _set_knob(True)
    answers = iter([True, True, False])

    async def eligible() -> bool:
        return next(answers)

    summarizer = _summarizer()
    assert await _run(summarizer, eligible=eligible) == "ineligible"
    summarizer.complete_single_attempt.assert_awaited_once()
    assert await _rows(SessionMemory) == []


async def test_a_consent_change_inside_the_write_rolls_the_rows_back(
    db_engine_concurrent, owner_consent
):
    _set_knob(True)
    owner_consent.return_value = "2026-10-05T00:00:00.000Z"
    summarizer = _summarizer()
    assert await _run(summarizer) == "ineligible"
    summarizer.complete_single_attempt.assert_awaited_once()
    assert await _rows(SessionMemory) == []
    (fence,) = await _rows(MemoryAttemptFence)
    assert fence.status == "settled"
    assert await _rows(DigestSpendDaily)


async def test_the_consent_lock_is_taken_after_both_writes(db_engine_concurrent, monkeypatch):
    _set_knob(True)
    order: list[str] = []
    real_facts, real_procedures = facts_stage.ingest_facts, facts_stage._ingest_procedures

    async def facts(*args, **kwargs):
        order.append("facts")
        return await real_facts(*args, **kwargs)

    async def procedures(*args, **kwargs):
        order.append("procedures")
        return await real_procedures(*args, **kwargs)

    async def enrollment(session, **kwargs):
        order.append(f"enrollment-lock={kwargs['lock']}")
        return CONSENT

    monkeypatch.setattr(facts_stage, "ingest_facts", facts)
    monkeypatch.setattr(facts_stage, "_ingest_procedures", procedures)
    monkeypatch.setattr(facts_stage.report_repository, "enrollment", enrollment)
    assert await _run(_summarizer()) == "written"
    assert order == ["facts", "procedures", "enrollment-lock=True"]


async def test_a_spent_day_cap_refuses_before_the_call(db_engine_concurrent):
    _set_knob(True)
    summarizer = _summarizer()
    assert await _run(summarizer, cap=0.01) == "over_budget"
    summarizer.complete_single_attempt.assert_not_awaited()
    assert await _rows(SessionMemory) == []
    assert await _rows(MemoryAttemptFence) == []


async def test_a_cut_off_reply_on_the_real_wire_extracts_nothing_and_is_never_requested(
    db_engine_concurrent, monkeypatch
):
    _set_knob(True)
    monkeypatch.setenv("MEMORY_GATEWAY_URL", "http://relay.internal.test:8090")
    reset_settings_caches()
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "id": "msg-test",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-4-5",
                "stop_reason": "max_tokens",
                "content": [{"type": "text", "text": REPLY}],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    summarizer = ApiSummarizer(base_url=None, api_key="k", model="claude-haiku-4-5")
    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
        with patch(
            "memtrunk_memory.ingestion.summarizer.get_single_attempt_client", return_value=client
        ):
            assert await _run(summarizer) == "unknown"
    assert len(seen) == 1 and ACCEPT_TRUNCATED_HEADER not in seen[0].headers
    assert await _rows(SessionMemory) == []


@pytest.mark.parametrize(
    ("reply", "status"),
    [
        (SummarizerSingleAttemptError(), "unknown"),
        (RuntimeError("upstream down"), "unknown"),
        ("not xml at all", "empty"),
        ("<digest><fact>unclosed", "empty"),
        ("<digest></digest>", "empty"),
        (REPLY + " " * facts_stage.MAX_REPLY_CHARS, "empty"),
    ],
)
async def test_a_failed_extraction_writes_nothing_and_keeps_the_spend(
    db_engine_concurrent, reply, status
):
    _set_knob(True)
    summarizer = _summarizer(reply)
    assert await _run(summarizer) == status
    summarizer.complete_single_attempt.assert_awaited_once()
    assert await _rows(SessionMemory) == []
    (fence,) = await _rows(MemoryAttemptFence)
    assert fence.family == facts_stage.FACTS_FAMILY
    assert await _rows(DigestSpendDaily)


async def test_the_facts_family_holds_its_own_spend_bucket(db_engine_concurrent):
    _set_knob(True)
    await _run(_summarizer())
    buckets = {row.bucketDay for row in await _rows(DigestSpendDaily)}
    assert any(bucket.endswith(f"#{facts_stage.FACTS_FAMILY}") for bucket in buckets)
    assert not any(bucket.endswith("#agent-report") for bucket in buckets)


def test_the_derived_origin_class_is_not_a_non_promotable_origin():
    assert facts_stage.ORIGIN_CLASS == "agent"
    assert facts_stage.ORIGIN_CLASS not in MEMORY_NON_PROMOTABLE_ORIGIN_CLASSES


@pytest.mark.parametrize(
    "payload",
    [
        "<fact>" * 9_000,
        "<digest>" + "<fact type=" * 5_000,
        "<fact " + 'a="b" ' * 9_000,
        "<digest><procedure>" * 4_000,
        "`" * 50_000,
        "<" * 50_000,
    ],
)
def test_a_50000_character_adversarial_reply_parses_in_under_a_second(payload):
    reply = payload[:50_000]
    started = time.perf_counter()
    assert facts_stage.parse_claims(reply, prompt="prompt") == ([], [])
    assert time.perf_counter() - started < 1.0


@pytest.mark.parametrize(
    "tag", ["<fact>", "<decision>", "<procedure>", "<summary>", '<fact type="fact">', "<digest>"]
)
def test_the_worst_reply_under_both_bounds_parses_in_under_a_second(tag):
    reply = (tag * facts_stage.MAX_REPLY_TAGS).ljust(facts_stage.MAX_REPLY_CHARS, "x")
    started = time.perf_counter()
    facts_stage.parse_claims(reply, prompt="prompt")
    assert time.perf_counter() - started < 1.0


def test_a_reply_with_too_many_tags_is_refused_before_the_parser_runs(monkeypatch):
    parser = AsyncMock()
    monkeypatch.setattr(facts_stage, "parse_digest_xml", parser)
    reply = "<fact>x</fact>" * (facts_stage.MAX_REPLY_TAGS // 2 + 1)
    assert facts_stage.parse_claims(reply, prompt="p") == ([], [])
    parser.assert_not_called()


def test_the_claim_counts_are_bounded():
    many = "".join(
        f'<fact type="fact">Claim number {n} states one durable and checkable thing.</fact>'
        for n in range(60)
    )
    facts, procedures = facts_stage.parse_claims(f"<digest>{many}</digest>", prompt="p")
    assert len(facts) == facts_stage.MAX_FACTS
    assert procedures == []


def test_a_credential_shaped_string_is_scrubbed_from_every_derived_claim():
    secret = "sk-" + "ant-api03-" + "Zq7Xk2Mv9Rt4Lp8Wd3Bn6Hs1"
    reply = (
        f'<digest><fact type="setup">The deploy script reads the key {secret} from its env file.</fact>'
        f"<procedure>Export {secret} before running the deploy script from the repo root.</procedure>"
        "</digest>"
    )
    facts, procedures = facts_stage.parse_claims(reply, prompt="p")
    assert len(facts) == len(procedures) == 1
    assert secret not in facts[0]["text"]
    assert secret not in procedures[0]


def test_an_adversarial_10000_character_prompt_parses_in_under_a_second():
    prompt = ("<fact>" * 2_000)[:10_000]
    started = time.perf_counter()
    facts_stage.parse_claims(REPLY, prompt=prompt)
    assert time.perf_counter() - started < 1.0
    hostile = "<fact>" + "&lt;" * 2_500
    started = time.perf_counter()
    facts_stage.parse_claims(REPLY, prompt=hostile)
    assert time.perf_counter() - started < 1.0
