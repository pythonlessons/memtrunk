"""The adjudicator verdict records how the model's own answer became the decision.

``raw_decision`` and ``raw_ref`` are what the model said before the confidence bar, the candidate
check and the retirement cap. ``gate`` names the check that changed the answer. A pair with no
model answer carries none of these fields, so a label hook never sees it.
"""

# ruff: noqa: F811 -- the imported autouse fixture is requested by name

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from typing import Any

import pytest

from memtrunk_memory.ingestion import adjudicator
from memtrunk_memory.ingestion.adjudicator import (
    ADJUDICATOR_PROMPT_SHA256,
    ClaimPair,
    StoredClaim,
    Verdict,
    _RawVerdict,
    _resolve,
    _served_model,
    adjudicate,
    retirement_cap,
)
from memtrunk_memory.ingestion.summarizer import FakeSummarizer
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.dedup_sweep_support import fake_providers, script, verdict_per_pair  # noqa: F401


def _pair(*refs: int) -> ClaimPair:
    return ClaimPair(
        text="a claim",
        knowledge_type="fact",
        stored=[StoredClaim(ref, f"stored {ref}", "semantic", "fact", 0.9) for ref in refs],
    )


def _raw(pair: int, stored: int, decision: str, confidence: float = 0.97) -> _RawVerdict:
    return _RawVerdict(pair=pair, stored=stored, decision=decision, confidence=confidence)


def _one(raw: _RawVerdict, *refs: int, model: str | None = "judge-1") -> Verdict:
    verdicts, _dropped, _capped = _resolve([_pair(*refs)], [raw], model)
    return verdicts[0]


def _bar() -> float:
    return adjudicator.effective_adjudicator_confidence_bar()


def test_the_prompt_hash_is_the_sha256_of_the_system_prompt() -> None:
    expected = hashlib.sha256(adjudicator._ADJUDICATOR_SYSTEM.encode()).hexdigest()
    assert ADJUDICATOR_PROMPT_SHA256 == expected


def test_an_accepted_verdict_records_the_model_answer_the_bar_and_no_gate() -> None:
    verdict = _one(_raw(1, 2, "DUPLICATE"), 1, 2)
    assert (verdict.decision, verdict.ref, verdict.outcome) == (
        "DUPLICATE",
        2,
        "adjudicated_duplicate",
    )
    assert (verdict.raw_decision, verdict.raw_ref, verdict.gate) == ("DUPLICATE", 2, None)
    assert (verdict.bar_used, verdict.judge_model, verdict.prompt_hash) == (
        _bar(),
        "judge-1",
        ADJUDICATOR_PROMPT_SHA256,
    )


def test_a_verdict_below_the_bar_keeps_the_raw_answer_and_names_the_gate() -> None:
    verdict = _one(_raw(1, 2, "CORRECTION", confidence=0.0), 1, 2)
    assert (verdict.decision, verdict.ref, verdict.gate) == ("DISTINCT", None, "below_bar")
    assert (verdict.raw_decision, verdict.raw_ref, verdict.bar_used) == ("CORRECTION", 2, _bar())


def test_a_ref_outside_the_pair_is_gated_and_leaves_no_raw_ref() -> None:
    verdict = _one(_raw(1, 99, "DUPLICATE"), 1, 2)
    assert (verdict.decision, verdict.ref, verdict.gate) == ("DISTINCT", None, "bad_ref")
    assert (verdict.raw_decision, verdict.raw_ref, verdict.bar_used) == ("DUPLICATE", None, None)


def test_a_distinct_answer_has_no_gate_and_no_bar() -> None:
    verdict = _one(_raw(1, 0, "DISTINCT"), 1, 2)
    assert (verdict.decision, verdict.gate, verdict.bar_used, verdict.raw_decision) == (
        "DISTINCT",
        None,
        None,
        "DISTINCT",
    )
    assert verdict.raw_ref is None
    assert _one(_raw(1, 2, "DISTINCT"), 1, 2).raw_ref == 2


def test_an_unknown_decision_word_reads_as_a_distinct_answer() -> None:
    verdict = _one(_raw(1, 2, "MERGE"), 1, 2)
    assert (verdict.decision, verdict.raw_decision, verdict.gate) == ("DISTINCT", "DISTINCT", None)


def test_a_retirement_past_the_cap_names_the_gate_and_keeps_the_raw_answer() -> None:
    pairs = [_pair(i) for i in range(1, 5)]
    raw = [_raw(i, i, "CORRECTION") for i in range(1, 5)]
    verdicts, _dropped, capped = _resolve(pairs, raw, "judge-1")
    gated = [v for v in verdicts if v.gate == "retirement_cap"]
    assert capped == len(gated) == 4 - retirement_cap(4)
    for verdict in gated:
        assert (verdict.decision, verdict.outcome) == ("DISTINCT", "adjudicator_retirement_capped")
        assert (verdict.raw_decision, verdict.bar_used) == ("CORRECTION", _bar())
        assert verdict.raw_ref is not None
    assert [v.decision for v in verdicts].count("CORRECTION") == retirement_cap(4)


def test_a_pair_the_reply_never_covered_carries_no_model_answer() -> None:
    verdicts, _dropped, _capped = _resolve([_pair(1), _pair(2)], [_raw(1, 1, "DUPLICATE")], "m")
    assert verdicts[0].raw_decision == "DUPLICATE"
    missing = verdicts[1]
    assert missing.outcome == "adjudicator_parse_failed"
    assert (missing.raw_decision, missing.gate, missing.judge_model, missing.prompt_hash) == (
        None,
        None,
        None,
        None,
    )


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        (SimpleNamespace(_model="m-1"), "m-1"),
        (SimpleNamespace(_model=None), None),
        (object(), None),
    ],
)
def test_the_served_model_is_its_own_name_then_the_configured_one_then_its_class(
    candidate: Any, expected: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        adjudicator, "get_settings", lambda: SimpleNamespace(memory_summarizer_model="cfg-model")
    )
    assert _served_model(candidate) == (expected or "cfg-model")
    monkeypatch.setattr(
        adjudicator, "get_settings", lambda: SimpleNamespace(memory_summarizer_model="")
    )
    assert _served_model(candidate) == (expected or type(candidate).__name__)


async def test_adjudicate_labels_each_verdict_with_the_served_model(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FakeSummarizer, "_model", "served-judge", raising=False)
    script(monkeypatch, verdict_per_pair("DUPLICATE"))

    (verdict,) = await adjudicate(get_memory_sessionmaker(), user_id="u1", pairs=[_pair(1, 2)])

    assert (verdict.decision, verdict.raw_decision, verdict.judge_model) == (
        "DUPLICATE",
        "DUPLICATE",
        "served-judge",
    )
    assert verdict.prompt_hash == ADJUDICATOR_PROMPT_SHA256


async def test_a_fail_open_batch_carries_no_model_answer(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    script(monkeypatch, "not xml at all")

    (verdict,) = await adjudicate(get_memory_sessionmaker(), user_id="u1", pairs=[_pair(1)])

    assert verdict.outcome == "adjudicator_parse_failed"
    assert (verdict.raw_decision, verdict.judge_model, verdict.prompt_hash) == (None, None, None)
