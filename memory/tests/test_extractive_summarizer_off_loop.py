"""The deterministic summarizer does its CPU work off the event loop."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from memtrunk_memory.ingestion import extractive_summarizer as extractive
from memtrunk_memory.shared import entities

TURNS = [
    {
        "ts": f"2026-01-01T00:00:{number:02d}.000Z",
        "content": f"We decided to use Postgres for queue {number}. The worker reads Redis.",
    }
    for number in range(40)
]

# Each part of the computation: the module that holds its name, the name, and the method of the
# name when it is a compiled pattern.
SUMMARY_PARTS: dict[str, tuple[Any, str, str | None]] = {
    "scrub": (extractive, "scrub_for_storage", None),
    "sentence_split": (extractive, "_split_sentences", None),
    "concept_extraction": (extractive, "extract_concepts", None),
    "concept_count_and_scoring": (extractive, "_WORD_RE", "findall"),
}
DIGEST_PARTS = SUMMARY_PARTS | {
    "decision_cues": (extractive, "_DECISION_RE", "search"),
    "entity_extraction": (entities, "extract_entity_mentions", None),
}
CASES = [
    pytest.param(method, *target, id=f"{method}-{part}")
    for method, parts in [("summarize_session", SUMMARY_PARTS), ("digest_session", DIGEST_PARTS)]
    for part, target in parts.items()
]


def _loop_probe() -> tuple[Callable[[], None], list[bool]]:
    """A question to the running loop, and the list of its answers. A caller on the loop thread
    gets no answer. A caller on another thread gets none while the loop is blocked."""
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    answers: list[bool] = []

    def ask() -> None:
        # One missing answer is enough, so the later calls do not wait.
        if all(answers):
            answered = threading.Event()
            if threading.get_ident() != loop_thread:
                loop.call_soon_threadsafe(answered.set)
                answered.wait(timeout=5)
            answers.append(answered.is_set())

    return ask, answers


@pytest.mark.parametrize(("method", "module", "name", "pattern_method"), CASES)
async def test_the_loop_answers_while_each_part_runs(
    monkeypatch, method: str, module: Any, name: str, pattern_method: str | None
):
    ask, answers = _loop_probe()
    target = getattr(module, name)
    real = getattr(target, pattern_method) if pattern_method else target

    def asking(*args: Any, **kwargs: Any) -> Any:
        ask()
        return real(*args, **kwargs)

    patched = SimpleNamespace(**{pattern_method: asking}) if pattern_method else asking
    monkeypatch.setattr(module, name, patched)
    assert await getattr(extractive.ExtractiveSummarizer(), method)(TURNS)
    assert answers and all(answers)


@pytest.mark.parametrize("method", ["summarize_session", "digest_session"])
async def test_the_summary_budget_is_read_on_the_loop(monkeypatch, method: str):
    """The read of the knob store writes its memo, so a worker thread must not make it."""
    readers: list[int] = []
    monkeypatch.setattr(
        extractive,
        "effective_summary_max_chars",
        lambda: readers.append(threading.get_ident()) or 1_200,
    )
    await getattr(extractive.ExtractiveSummarizer(), method)(TURNS)
    assert readers == [threading.get_ident()]
