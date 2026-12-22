"""The profile of each benchmark: its buckets, its splits and its presets.

Standard library only. The shared scripts take a profile, so one code path serves every
benchmark folder. LoCoMo is the default, which keeps its command lines as they were.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

BENCHMARKS: Final = Path(__file__).resolve().parents[1]
REPOSITORY: Final = BENCHMARKS.parent
BENCHMARK_DOCUMENT: Final = REPOSITORY / "docs" / "benchmarks.md"

LOCOMO_DEV = frozenset({"conv-26", "conv-41", "conv-43", "conv-47", "conv-49"})
LOCOMO_HELD_OUT = frozenset({"conv-30", "conv-42", "conv-44", "conv-48", "conv-50"})


def locomo_conversation(question_id: str) -> str:
    """The conversation of a question id such as ``locomo-conv-26#4``: ``conv-26``."""
    return question_id.split("#")[0].removeprefix("locomo-")


def locomo_split(question_id: str) -> str:
    """The frozen split of a question: ``dev``, ``held-out`` or ``other`` (smoke data)."""
    conversation = locomo_conversation(question_id)
    if conversation in LOCOMO_DEV:
        return "dev"
    return "held-out" if conversation in LOCOMO_HELD_OUT else "other"


def single_split(question_id: str) -> str:
    """LongMemEval has no frozen split: every question belongs to one."""
    return "all"


@dataclass(frozen=True, slots=True)
class Profile:
    name: str
    title: str
    qa_benchmark: str
    categories: tuple[str, ...]
    presets: Mapping[str, str]
    split_of: Callable[[str], str]
    splits: tuple[str, ...]
    dataset_file: str
    abstention_reason: str
    abstention_bucket: str | None = None
    default_preset: str = ""
    extra_row_categories: tuple[str, ...] = ()
    question_types: tuple[str, ...] = ()
    retrieval_module: str | None = None
    results_note: str = ""

    @property
    def folder(self) -> Path:
        return BENCHMARKS / self.name

    @property
    def row_categories(self) -> frozenset[str]:
        """The category names that a row of this benchmark may hold."""
        return frozenset((*self.categories, *self.extra_row_categories))

    @property
    def row_splits(self) -> frozenset[str]:
        """The split names that a row may hold. ``other`` marks the smoke data of LoCoMo."""
        return frozenset((*self.splits, "other")) if self.splits else frozenset({"all"})

    @property
    def preset_names(self) -> tuple[str, ...]:
        return tuple(self.presets)


LOCOMO: Final = Profile(
    name="locomo",
    title="LoCoMo",
    qa_benchmark="locomo",
    categories=("multi-hop", "temporal", "open-domain", "single-hop"),
    presets={
        "d2v3-raw": "raw",
        "d2v3-raw-score": "raw",
        "d2v3-raw-chat": "raw",
        "d2v3-llm": "llm",
        "d2v3-llm-score": "llm",
        "raw-stronger": "raw",
    },
    split_of=locomo_split,
    splits=("dev", "held-out"),
    dataset_file="locomo10.json",
    default_preset="d2v3-llm",
    abstention_reason="LoCoMo category 5 is excluded by default",
    extra_row_categories=("adversarial",),
)
LONGMEMEVAL: Final = Profile(
    name="longmemeval",
    title="LongMemEval",
    qa_benchmark="longmemeval",
    categories=(
        "single-session-user",
        "single-session-assistant",
        "single-session-preference",
        "multi-session",
        "knowledge-update",
        "temporal-reasoning",
        "abstention",
    ),
    presets={
        "retrieval-gate-on": "raw",
        "retrieval-gate-off": "raw",
        "raw": "raw",
        "raw-gate-off": "raw",
        "raw-product-gate-on": "raw",
        "raw-product-gate-on-score": "raw",
        "raw-product-gate-on-density": "raw",
        "raw-product-gate-off": "raw",
        "raw-product-gate-on-chat": "raw",
        "raw-product-gate-off-chat": "raw",
        "raw-product-gate-on-stronger": "raw",
        "raw-product-gate-off-stronger": "raw",
        "llm": "llm",
        "llm-large": "llm",
        "llm-all-score": "llm",
        "llm-all-density": "llm",
    },
    split_of=single_split,
    splits=(),
    dataset_file="longmemeval_s_cleaned.json",
    question_types=(
        "single-session-user",
        "single-session-assistant",
        "single-session-preference",
        "multi-session",
        "knowledge-update",
        "temporal-reasoning",
    ),
    default_preset="retrieval-gate-on",
    retrieval_module="memtrunk_benchmarks.longmemeval_bench",
    abstention_reason="the abstention bucket is scored: see scores.byCategory.abstention",
    abstention_bucket="abstention",
    results_note=(
        "The presets `retrieval-gate-on` and `retrieval-gate-off` make no LLM call at all. Their "
        "Accuracy column is Recall_any@5 on the 470 questions that name gold evidence. The other "
        "presets show the share of correct answers over 500 questions. The presets `llm` and "
        "`llm-large` are the exception. The row `llm` covers a per-bucket sample of 70 questions. "
        "The row `llm-large` covers a stratified sample of 390 of the 500 questions. Neither row is "
        "comparable with the 500-question rows."
    ),
)
PROFILES: Final = {profile.name: profile for profile in (LOCOMO, LONGMEMEVAL)}
