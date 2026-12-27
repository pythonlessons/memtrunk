"""Tests for the structural fact-quality gate at the ingest boundary.

Two complementary guards exist and this file covers the second one plus its
wiring. The first (ExtractiveSummarizer no longer emitting durable claims — covered
by the host application's tier tests) closes the regex path at the source; this
one also catches a DEGRADED LLM emitting the same shapes, which is why it is not
redundant with it.

The predicate is STRUCTURAL and its errors are deliberately asymmetric: a false accept
costs one redundant row, a false reject silently loses real knowledge. So the positive
fixtures below are the contract — legitimate durable preferences must pass — and every
ambiguous class is allowed through on purpose.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.claim_support import claimed_job
from tests.settings_support import reset_settings_caches
from memtrunk_memory.shared.platform import metrics
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.ingestion.fact_quality import claim_reject_reason, is_well_formed_claim

# Debris shapes that reach the semantic tier, one per reject class.
_DEBRIS = {
    "agent_narration": (
        "I am the Frontend implementer subagent for PHASE 2 of a billing library refactor"
    ),
    "list_fragment": "- the Invoice model gains a ledger_id foreign key",
    "truncated": "The three files that need editing are:",
    "too_short": "All green.",
}

# The hard requirement: a legitimate durable preference must never be rejected.
_LEGITIMATE = [
    "I prefer 2-space indent",
    "We use pnpm, not npm",
    "My timezone is Europe/Vilnius",
]


class TestClaimRejectReason:
    @pytest.mark.parametrize(("reason", "text"), sorted(_DEBRIS.items()))
    def test_debris_is_rejected_with_its_class(self, reason, text):
        assert claim_reject_reason(text) == reason
        assert not is_well_formed_claim(text)

    @pytest.mark.parametrize("text", _LEGITIMATE)
    def test_legitimate_durable_preferences_pass(self, text):
        assert claim_reject_reason(text) is None
        assert is_well_formed_claim(text)

    @pytest.mark.parametrize(
        "text",
        [
            "I am a vegetarian and always have been",
            "I am the CTO of the company",
            "My project uses subagents for parallel implementation",
            "My role at the company is technical lead",
            "phase 2 of the rollout ships in June 2026",
            "The user is a peer reviewer for two journals",
        ],
    )
    def test_ambiguous_shapes_are_let_through_on_purpose(self, text):
        """Each of these trips a marker the gate deliberately does NOT use: bare
        self-identification, "my <noun>", lowercase "phase N", or an agent-role word in a
        biographical sentence. A false reject here would silently lose real knowledge."""
        assert claim_reject_reason(text) is None

    @pytest.mark.parametrize(
        ("text", "reason"),
        [
            ("* bullet with an asterisk marker", "list_fragment"),
            ("+ bullet with a plus marker", "list_fragment"),
            ("1. numbered list fragment goes here", "list_fragment"),
            ("2) numbered list fragment goes here", "list_fragment"),
            ("   - leading whitespace does not help", "list_fragment"),
            ("A claim that trails off with a comma,", "truncated"),
            ("A claim that trails off with an ellipsis...", "truncated"),
            ("A claim that trails off with one character…", "truncated"),
            ("Yes.", "too_short"),
            ("   ", "too_short"),
            ("", "too_short"),
            ("I'm the reviewer subagent on this task", "agent_narration"),
            ("My system prompt says to be concise", "agent_narration"),
            ("My task is to refactor the Invoice model", "agent_narration"),
            ("Ported for PHASE 3 of the port plan", "agent_narration"),
        ],
    )
    def test_reject_classes(self, text, reason):
        assert claim_reject_reason(text) == reason

    def test_surrounding_whitespace_is_not_a_defect(self):
        assert claim_reject_reason("  I prefer 2-space indent  \n") is None


class TestQualityGateWiring:
    """`_keep_claim` is the seam `_digest_and_store` and the two legacy mining stages
    share: it owns both the gate knob and the `rejected_low_quality` counter."""

    @pytest.fixture
    def _counted(self, monkeypatch):
        seen: list[str] = []
        monkeypatch.setattr(metrics, "record_fact_ingest_outcome", seen.append)
        return seen

    def test_debris_is_dropped_and_counted_once_each(self, _counted):
        kept = [t for t in _DEBRIS.values() if consolidation._keep_claim(t, gate_on=True)]
        assert kept == []
        assert _counted == ["rejected_low_quality"] * len(_DEBRIS)

    def test_legitimate_claims_survive_and_count_nothing(self, _counted):
        kept = [t for t in _LEGITIMATE if consolidation._keep_claim(t, gate_on=True)]
        assert kept == _LEGITIMATE
        assert _counted == []

    def test_gate_off_keeps_everything_and_counts_nothing(self, _counted):
        kept = [t for t in _DEBRIS.values() if consolidation._keep_claim(t, gate_on=False)]
        assert kept == list(_DEBRIS.values())
        assert _counted == []

    def test_gate_defaults_on_from_env_and_follows_the_admin_knob(self, monkeypatch):
        assert consolidation.fact_quality_gate_enabled() is True
        monkeypatch.setattr(consolidation, "bool_setting", lambda key, *, default=False: False)
        assert consolidation.fact_quality_gate_enabled() is False

    def test_env_setting_is_the_fallback_when_no_admin_row_exists(self, monkeypatch):
        monkeypatch.setenv("MEMORY_FACT_QUALITY_GATE_ENABLED", "false")
        reset_settings_caches()
        try:
            assert consolidation.fact_quality_gate_enabled() is False
        finally:
            reset_settings_caches()


class TestDigestPathAppliesTheGate:
    """End-to-end at the `_digest_and_store` boundary: a digest carrying debris in its
    facts, key_decisions and procedures reaches `plan_tiers` already filtered."""

    @pytest.fixture
    def _captured(self, monkeypatch):
        captured: dict[str, Any] = {}

        async def _fake_plan_tiers(sm, **kw):
            captured["facts"] = [str(f.get("text") or "") for f in kw["facts"]]
            captured["procedures"] = list(kw["procedures"])
            return []

        async def _noop_graph(sm, **kw):
            return None

        monkeypatch.setattr(consolidation, "plan_tiers", _fake_plan_tiers)
        monkeypatch.setattr(consolidation, "_ingest_graph", _noop_graph)
        monkeypatch.setattr(consolidation, "_insert_derived_row", _insert_ok)
        monkeypatch.setattr(consolidation, "_known_facts_for_digest", _no_known_facts)
        # The turns have no stored row, so the source check is stubbed. No admission runs, so
        # the consent check is stubbed too.
        monkeypatch.setattr(consolidation, "require_sources", _sources_hold)
        monkeypatch.setattr(consolidation, "require_memory_on", _sources_hold)
        monkeypatch.setattr(consolidation, "require_memory_still_on", _sources_hold)
        return captured

    async def test_debris_never_reaches_ingest(self, _captured, monkeypatch, db_engine):
        digest = {
            "title": "T",
            "summary": "A summary long enough to clear the digest validity gate.",
            "key_decisions": [_DEBRIS["truncated"], "We decided to use Postgres for state"],
            "facts": [
                {"text": _DEBRIS["agent_narration"], "type": "fact", "confidence": 0.5},
                {"text": "I prefer 2-space indent", "type": "preference", "confidence": 0.9},
            ],
            "procedures": [_DEBRIS["list_fragment"], "To run the tests, use python -m pytest"],
            "entities": [],
            "relations": [],
        }
        await _run_digest_and_store(digest)
        assert _captured["facts"] == [
            "We decided to use Postgres for state",
            "I prefer 2-space indent",
        ]
        assert _captured["procedures"] == ["To run the tests, use python -m pytest"]

    async def test_gate_off_lets_the_same_debris_through(self, _captured, monkeypatch, db_engine):
        """Non-vacuity for the test above: with the knob off, the identical digest reaches
        ingest untouched, so the filtering is the gate's doing and not some other stage's."""
        monkeypatch.setattr(consolidation, "fact_quality_gate_enabled", lambda: False)
        digest = {
            "title": "T",
            "summary": "A summary long enough to clear the digest validity gate.",
            "key_decisions": [_DEBRIS["truncated"]],
            "facts": [{"text": _DEBRIS["agent_narration"], "type": "fact", "confidence": 0.5}],
            "procedures": [_DEBRIS["list_fragment"]],
            "entities": [],
            "relations": [],
        }
        await _run_digest_and_store(digest)
        assert _captured["facts"] == [_DEBRIS["truncated"], _DEBRIS["agent_narration"]]
        assert _captured["procedures"] == [_DEBRIS["list_fragment"]]


async def _insert_ok(sm, row, **_kw):
    return 4242


async def _no_known_facts(sm, **kw):
    return [], []


async def _sources_hold(*_args, **_kwargs):
    return None


async def _run_digest_and_store(digest: dict[str, Any]) -> None:
    """Drive `_digest_and_store` with a canned digest against the in-memory test engine.

    `promote_and_stamp` and `consolidation_jobs.complete` are left real. The first changes no
    row in a fresh DB, and the second ends the claimed job. Only the row insert, the graph write
    and the plans are stubbed by the caller's fixture.
    """

    class _Summarizer:
        async def digest_session(self, turns, *, known_facts=None, progress=None):
            return digest

    turns = [{"id": 1, "ts": "2026-01-01T10:00:00.000Z", "role": "user", "content": "hi there"}]
    await consolidation._digest_and_store(
        get_memory_sessionmaker(),
        job=await claimed_job("u1", "s1"),
        turns=turns,
        project=None,
        candidates=[_Summarizer()],  # type: ignore[list-item]
    )
