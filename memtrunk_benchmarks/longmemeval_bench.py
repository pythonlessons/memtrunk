"""LongMemEval (ICLR 2025) retrieval benchmark through the public MemTrunk MCP tools.

    python -m memtrunk_benchmarks.longmemeval_bench --smoke [--json]
    python -m memtrunk_benchmarks.longmemeval_bench --dataset path/to/longmemeval_s.json [--json]
        [--selection on|off] [--out RUN_DIR [--resume]]

Every question carries its own timestamped haystack of chat sessions, so each question is a case:
its sessions are ingested for a user of its own (``memory_capture_turn``, a verbatim
``memory_remember`` per turn, ``memory_consolidate``) and the question is one ``memory_recall``
scored at session level against ``answer_session_ids``. Questions whose id ends in ``_abs`` are
unanswerable and are scored on abstention instead of retrieval, under their own ``abstention``
bucket. Metric definitions are in ``memtrunk_benchmarks/_common.py``. ``--smoke`` runs a built-in
deterministic mini dataset offline with a lexical-only recall (no embedder, no LLM); ``--dataset``
honours the operator's own memory configuration (``MEMORY_EMBEDDER_URL`` and friends) against a
throwaway database. The full LongMemEval_S set is ~115k tokens of haystack per question: expect it
to take hours.
"""

from __future__ import annotations

import contextlib
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import _retrieval_run
from ._common import Benchmark, Case, Question, Session, Turn

QUESTION_TYPES = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "knowledge-update",
    "temporal-reasoning",
    "abstention",
)
_DATE_FORMAT = "%Y/%m/%d (%a) %H:%M"

_FILLER_SESSIONS: list[tuple[str, str, list[tuple[str, str]]]] = [
    (
        "filler-1",
        "2023/01/10 (Tue) 09:00",
        [
            ("user", "Can you explain how photosynthesis works in simple terms?"),
            (
                "assistant",
                "Plants absorb sunlight, water and carbon dioxide, then produce sugar and oxygen.",
            ),
            ("user", "Thanks, that makes it clear for my science homework tonight."),
        ],
    ),
    (
        "filler-2",
        "2023/01/18 (Wed) 19:30",
        [
            ("user", "What is a good way to learn basic Spanish vocabulary quickly?"),
            (
                "assistant",
                "Short daily flashcard sessions with spaced repetition work well for most learners.",
            ),
            ("user", "I will try that over lunch breaks."),
        ],
    ),
    (
        "filler-3",
        "2023/01/25 (Wed) 12:15",
        [
            ("user", "Please summarize the main causes of the French Revolution."),
            (
                "assistant",
                "Financial crisis, social inequality, food shortages and Enlightenment ideas all contributed.",
            ),
        ],
    ),
]

_SMOKE_QUESTIONS: list[dict[str, Any]] = [
    {
        "question_id": "smoke-ssu",
        "question_type": "single-session-user",
        "question": "What brand is my new road bike?",
        "answer": "Trek",
        "haystack_session_ids": ["ssu-1", "ssu-2"],
        "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/22 (Mon) 08:05"],
        "haystack_sessions": [
            [
                {
                    "role": "user",
                    "content": "I just bought a new road bike, a Trek Domane in matte black.",
                },
                {
                    "role": "assistant",
                    "content": "Congratulations, the Domane is a great endurance frame.",
                },
            ],
            [
                {"role": "user", "content": "Which pasta shapes hold a creamy sauce best?"},
                {"role": "assistant", "content": "Rigatoni and shells catch thick sauces well."},
            ],
        ],
        "answer_session_ids": ["ssu-1"],
    },
    {
        "question_id": "smoke-ssa",
        "question_type": "single-session-assistant",
        "question": "Which cafe did you recommend for brunch?",
        "answer": "Cafe Lumiere",
        "haystack_session_ids": ["ssa-1", "ssa-2"],
        "haystack_dates": ["2023/06/03 (Sat) 10:00", "2023/06/04 (Sun) 21:40"],
        "haystack_sessions": [
            [
                {
                    "role": "user",
                    "content": "I am visiting Lyon next weekend and want a relaxed morning meal.",
                },
                {
                    "role": "assistant",
                    "content": "I recommend Cafe Lumiere on Elm Street for brunch, it opens at nine.",
                },
            ],
            [
                {"role": "user", "content": "How do I remove a red wine stain from cotton?"},
                {
                    "role": "assistant",
                    "content": "Blot it, then soak the fabric in cold water with mild detergent.",
                },
            ],
        ],
        "answer_session_ids": ["ssa-1"],
    },
    {
        "question_id": "smoke-ssp",
        "question_type": "single-session-preference",
        "question": "Which seat and meal should I pick for my next flight?",
        "answer": "window seat and vegetarian meal",
        "haystack_session_ids": ["ssp-1", "ssp-2"],
        "haystack_dates": ["2023/07/01 (Sat) 14:00", "2023/07/09 (Sun) 11:11"],
        "haystack_sessions": [
            [
                {
                    "role": "user",
                    "content": "On every flight I prefer a window seat and a vegetarian meal.",
                },
                {"role": "assistant", "content": "Noted, window seat and vegetarian meal it is."},
            ],
            [
                {"role": "user", "content": "What should I plant in a shady balcony box?"},
                {
                    "role": "assistant",
                    "content": "Ferns, hostas and impatiens all tolerate low light.",
                },
            ],
        ],
        "answer_session_ids": ["ssp-1"],
    },
    {
        "question_id": "smoke-ms",
        "question_type": "multi-session",
        "question": "How many cats do I have in total?",
        "answer": "three",
        "haystack_session_ids": ["ms-1", "ms-2", "ms-3"],
        "haystack_dates": [
            "2023/02/02 (Thu) 18:00",
            "2023/03/15 (Wed) 07:30",
            "2023/04/20 (Thu) 20:45",
        ],
        "haystack_sessions": [
            [
                {
                    "role": "user",
                    "content": "I live with two cats, Miso and Nori, and they love the sunny window.",
                },
                {"role": "assistant", "content": "Sunny spots are perfect for cats."},
            ],
            [
                {"role": "user", "content": "What is the best way to descale a kettle?"},
                {
                    "role": "assistant",
                    "content": "Boil a mix of water and white vinegar, then rinse well.",
                },
            ],
            [
                {
                    "role": "user",
                    "content": "Last month I adopted one more kitten, Tofu, who now joins my cats.",
                },
                {"role": "assistant", "content": "Tofu must be settling in nicely."},
            ],
        ],
        "answer_session_ids": ["ms-1", "ms-3"],
    },
    {
        "question_id": "smoke-ku",
        "question_type": "knowledge-update",
        "question": "How much does my gym membership cost per month?",
        "answer": "55 dollars",
        "haystack_session_ids": ["ku-1", "ku-2"],
        "haystack_dates": ["2023/02/01 (Wed) 17:00", "2023/06/10 (Sat) 09:20"],
        "haystack_sessions": [
            [
                {
                    "role": "user",
                    "content": "My gym membership is at FitZone and costs 40 dollars per month.",
                },
                {"role": "assistant", "content": "That is a reasonable monthly rate."},
            ],
            [
                {
                    "role": "user",
                    "content": "I moved my gym membership to PowerHouse, which costs 55 dollars per month now.",
                },
                {"role": "assistant", "content": "Good to know, I will use the new monthly price."},
            ],
        ],
        "answer_session_ids": ["ku-2"],
    },
    {
        "question_id": "smoke-tr",
        "question_type": "temporal-reasoning",
        "question": "How many days passed between starting piano lessons and my first piano recital?",
        "answer": "36 days",
        "haystack_session_ids": ["tr-1", "tr-2"],
        "haystack_dates": ["2023/03/05 (Sun) 16:00", "2023/04/10 (Mon) 19:00"],
        "haystack_sessions": [
            [
                {
                    "role": "user",
                    "content": "I started piano lessons today, my teacher is Mrs. Okafor.",
                },
                {"role": "assistant", "content": "Exciting, consistent practice will help a lot."},
            ],
            [
                {
                    "role": "user",
                    "content": "Tonight I played my first piano recital in front of family.",
                },
                {"role": "assistant", "content": "Congratulations on the recital."},
            ],
        ],
        "answer_session_ids": ["tr-1", "tr-2"],
    },
    {
        "question_id": "smoke-unanswerable_abs",
        "question_type": "single-session-user",
        "question": "What is the name of my pet iguana?",
        "answer": "",
        "haystack_session_ids": ["abs-1"],
        "haystack_dates": ["2023/08/12 (Sat) 13:00"],
        "haystack_sessions": [
            [
                {
                    "role": "user",
                    "content": "I repainted the garage door a dark blue this weekend.",
                },
                {"role": "assistant", "content": "Dark blue should look sharp against the brick."},
            ]
        ],
        "answer_session_ids": [],
    },
]


def _iso(when: str) -> str | None:
    with contextlib.suppress(ValueError):
        return datetime.strptime(when, _DATE_FORMAT).replace(tzinfo=UTC).isoformat()
    return None


def _session(session_id: str, when: str, turns: Sequence[dict[str, Any]]) -> Session:
    return Session(
        id=session_id,
        when=when,
        ts=_iso(when),
        turns=tuple(
            Turn(session_id, turn["role"], turn["role"], turn["content"])
            for turn in turns
            if turn["content"].strip()
        ),
    )


def _case(entry: dict[str, Any]) -> Case:
    question_id = entry["question_id"]
    abstain = question_id.endswith("_abs")
    return Case(
        user_id=f"longmemeval-{question_id}",
        sessions=tuple(
            _session(session_id, when, turns)
            for session_id, when, turns in zip(
                entry["haystack_session_ids"],
                entry["haystack_dates"],
                entry["haystack_sessions"],
                strict=True,
            )
        ),
        questions=(
            Question(
                bucket="abstention" if abstain else entry["question_type"],
                text=entry["question"],
                answer="" if abstain else str(entry["answer"]),
                gold=frozenset() if abstain else frozenset(entry["answer_session_ids"]),
                abstain=abstain,
            ),
        ),
    )


def smoke_entries() -> list[dict[str, Any]]:
    """The smoke questions in the form of the dataset file, for tools that read the file form."""
    return _SMOKE_QUESTIONS


def smoke_cases() -> list[Case]:
    """The smoke questions, each haystack padded with the same unrelated filler sessions."""
    padded = [
        entry
        | {
            "haystack_session_ids": [
                *entry["haystack_session_ids"],
                *(f[0] for f in _FILLER_SESSIONS),
            ],
            "haystack_dates": [*entry["haystack_dates"], *(f[1] for f in _FILLER_SESSIONS)],
            "haystack_sessions": [
                *entry["haystack_sessions"],
                *(
                    [{"role": role, "content": text} for role, text in f[2]]
                    for f in _FILLER_SESSIONS
                ),
            ],
        }
        for entry in _SMOKE_QUESTIONS
    ]
    return [_case(entry) for entry in padded]


def load_cases(path: Path) -> list[Case]:
    return [_case(entry) for entry in json.loads(path.read_text(encoding="utf-8"))]


BENCHMARK = Benchmark(
    name="longmemeval_bench",
    group_key="by_question_type",
    buckets=QUESTION_TYPES,
    smoke=smoke_cases,
    load=load_cases,
)


def main(argv: Sequence[str] | None = None) -> int:
    return _retrieval_run.main(BENCHMARK, argv)


if __name__ == "__main__":
    sys.exit(main())
