"""LoCoMo (ACL 2024) retrieval benchmark through the public MemTrunk MCP tools.

    python -m memtrunk_benchmarks.locomo_bench --smoke [--json]
    python -m memtrunk_benchmarks.locomo_bench --dataset path/to/locomo10.json [--json]

Each LoCoMo conversation is ingested session by session (``memory_capture_turn``, a verbatim
``memory_remember`` per turn, ``memory_consolidate``), then every question is a ``memory_recall``
scored against its gold evidence turns (``dia_id``). Categories follow the dataset's numbering:
1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial (unanswerable). Metric
definitions are in ``memtrunk_benchmarks/_common.py``. ``--smoke`` runs a built-in deterministic
mini dataset offline with a lexical-only recall (no embedder, no LLM); ``--dataset`` honours the
operator's own memory configuration (``MEMORY_EMBEDDER_URL`` and friends) against a throwaway
database.
"""

from __future__ import annotations

import contextlib
import json
import re
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import _retrieval_run
from ._common import Benchmark, Case, Question, Session, Turn

CATEGORIES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}
_ADVERSARIAL = 5
_EVIDENCE = re.compile(r"D\d+:\d+")
_SESSION_KEY = re.compile(r"session_(\d+)")
_DATE_FORMAT = "%I:%M %p on %d %B, %Y"

_SMOKE_SAMPLES: list[dict[str, Any]] = [
    {
        "sample_id": "smoke-1",
        "conversation": {
            "speaker_a": "Maya",
            "speaker_b": "Theo",
            "session_1_date_time": "1:56 pm on 8 May, 2023",
            "session_1": [
                {
                    "speaker": "Maya",
                    "dia_id": "D1:1",
                    "text": "I adopted a golden retriever puppy named Biscuit last weekend.",
                },
                {
                    "speaker": "Theo",
                    "dia_id": "D1:2",
                    "text": "Congratulations, Biscuit sounds adorable. Are you training him?",
                },
                {
                    "speaker": "Maya",
                    "dia_id": "D1:3",
                    "text": "Yes, I enrolled Biscuit in an obedience class at the Riverside Park center.",
                },
                {
                    "speaker": "Theo",
                    "dia_id": "D1:4",
                    "text": "I am planning a hiking trip to Banff in June with my sister Priya.",
                },
            ],
            "session_2_date_time": "10:15 am on 20 June, 2023",
            "session_2": [
                {
                    "speaker": "Theo",
                    "dia_id": "D2:1",
                    "text": "The Banff trip was incredible, we spotted a grizzly bear near Lake Louise.",
                },
                {
                    "speaker": "Maya",
                    "dia_id": "D2:2",
                    "text": "Biscuit graduated from the obedience class on Saturday, 17 June.",
                },
                {
                    "speaker": "Maya",
                    "dia_id": "D2:3",
                    "text": "I am learning to bake sourdough bread to share with the neighbors.",
                },
                {
                    "speaker": "Theo",
                    "dia_id": "D2:4",
                    "text": "Priya also ran the Banff half marathon after we finished hiking.",
                },
                {
                    "speaker": "Maya",
                    "dia_id": "D2:5",
                    "text": "Work has been quiet, mostly spreadsheets and budget reviews.",
                },
            ],
        },
        "qa": [
            {
                "question": "What is the name of Maya's puppy?",
                "answer": "Biscuit",
                "evidence": ["D1:1"],
                "category": 4,
            },
            {
                "question": "When did Biscuit graduate from the obedience class?",
                "answer": "17 June",
                "evidence": ["D2:2"],
                "category": 2,
            },
            {
                "question": "Which race did Theo's sister Priya run in Banff?",
                "answer": "half marathon",
                "evidence": ["D1:4", "D2:4"],
                "category": 1,
            },
            {
                "question": "What does Maya bake to share with the neighbors?",
                "answer": "sourdough bread",
                "evidence": ["D2:3"],
                "category": 3,
            },
            {"question": "What is the name of Theo's pet parrot?", "evidence": [], "category": 5},
        ],
    },
    {
        "sample_id": "smoke-2",
        "conversation": {
            "speaker_a": "Noor",
            "speaker_b": "Jonas",
            "session_1_date_time": "9:02 am on 3 March, 2023",
            "session_1": [
                {
                    "speaker": "Noor",
                    "dia_id": "D1:1",
                    "text": "I started a new job as a data engineer at Helix Robotics on Monday.",
                },
                {
                    "speaker": "Jonas",
                    "dia_id": "D1:2",
                    "text": "That is great news, how is the commute?",
                },
                {
                    "speaker": "Noor",
                    "dia_id": "D1:3",
                    "text": "My commute is eleven kilometers each way along the canal by bike.",
                },
                {
                    "speaker": "Jonas",
                    "dia_id": "D1:4",
                    "text": "Nice, I take the tram because my office is downtown.",
                },
            ],
            "session_2_date_time": "6:30 pm on 15 April, 2023",
            "session_2": [
                {
                    "speaker": "Jonas",
                    "dia_id": "D2:1",
                    "text": "I finally finished painting the kitchen a deep green color.",
                },
                {
                    "speaker": "Noor",
                    "dia_id": "D2:2",
                    "text": "Helix Robotics sent me to a warehouse automation conference in Rotterdam.",
                },
                {
                    "speaker": "Jonas",
                    "dia_id": "D2:3",
                    "text": "My mother visited from Vilnius and likes to cook cepelinai for everyone.",
                },
                {
                    "speaker": "Noor",
                    "dia_id": "D2:4",
                    "text": "The conference keynote was about autonomous forklifts.",
                },
            ],
        },
        "qa": [
            {
                "question": "Where does Noor work as a data engineer?",
                "answer": "Helix Robotics",
                "evidence": ["D1:1"],
                "category": 4,
            },
            {
                "question": "When did Noor go to the conference in Rotterdam?",
                "answer": "15 April 2023",
                "evidence": ["D2:2"],
                "category": 2,
            },
            {
                "question": "How does Noor commute to the company that sent her to Rotterdam?",
                "answer": "by bike along the canal",
                "evidence": ["D1:3", "D2:2"],
                "category": 1,
            },
            {
                "question": "What does Jonas's mother like to cook?",
                "answer": "cepelinai",
                "evidence": ["D2:3"],
                "category": 3,
            },
            {
                "question": "Which university did Jonas graduate from?",
                "evidence": [],
                "category": 5,
            },
        ],
    },
]


def _iso(when: str) -> str | None:
    with contextlib.suppress(ValueError):
        return datetime.strptime(when, _DATE_FORMAT).replace(tzinfo=UTC).isoformat()
    return None


def _turn_text(turn: dict[str, Any]) -> str:
    """The text of a turn, with the image caption of the dataset after it when the turn has one."""
    if caption := (turn.get("blip_caption") or "").strip():
        return f"{turn['text']} [image: {caption}]"
    return turn["text"]


def _session(sample_id: str, conversation: dict[str, Any], number: int) -> Session:
    when = conversation.get(f"session_{number}_date_time", f"session {number}")
    speaker_a = conversation["speaker_a"]
    return Session(
        id=f"{sample_id}-session_{number}",
        when=when,
        ts=_iso(when),
        turns=tuple(
            Turn(
                turn["dia_id"],
                "user" if turn["speaker"] == speaker_a else "assistant",
                turn["speaker"],
                _turn_text(turn),
            )
            for turn in conversation[f"session_{number}"]
            if turn["text"].strip()
        ),
    )


def _question(qa: dict[str, Any]) -> Question:
    abstain = qa["category"] == _ADVERSARIAL
    return Question(
        bucket=CATEGORIES[qa["category"]],
        text=qa["question"],
        answer="" if abstain else str(qa["answer"]),
        gold=frozenset() if abstain else frozenset(_EVIDENCE.findall(" ".join(qa["evidence"]))),
        abstain=abstain,
    )


def _case(sample: dict[str, Any]) -> Case:
    conversation = sample["conversation"]
    numbers = sorted(int(m[1]) for key in conversation if (m := _SESSION_KEY.fullmatch(key)))
    return Case(
        user_id=f"locomo-{sample['sample_id']}",
        sessions=tuple(_session(sample["sample_id"], conversation, n) for n in numbers),
        questions=tuple(_question(qa) for qa in sample["qa"]),
    )


def smoke_cases() -> list[Case]:
    return [_case(sample) for sample in _SMOKE_SAMPLES]


def load_cases(path: Path) -> list[Case]:
    return [_case(sample) for sample in json.loads(path.read_text(encoding="utf-8"))]


BENCHMARK = Benchmark(
    name="locomo_bench",
    group_key="by_category",
    buckets=tuple(CATEGORIES.values()),
    smoke=smoke_cases,
    load=load_cases,
)


def main(argv: Sequence[str] | None = None) -> int:
    return _retrieval_run.main(BENCHMARK, argv, with_out=False)


if __name__ == "__main__":
    sys.exit(main())
