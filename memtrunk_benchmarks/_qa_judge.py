"""Judge prompts, verdict parsing and metrics for the QA runner.

LongMemEval prompt templates: copied word for word from ``get_anscheck_prompt`` in
https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py
(commit 9e0b455f4ef0e2ab8f2e582289761153549043fc, MIT License, Copyright (c) 2024 Di Wu).
The notice is in ``NOTICE``.

LoCoMo LLM judge prompt: copied word for word from ``ACCURACY_PROMPT`` in
https://github.com/mem0ai/mem0/blob/aae5989e78a6188b3b047c104d960c9ad0927e75/evaluation/metrics/llm_judge.py
(commit aae5989e78a6188b3b047c104d960c9ad0927e75, Apache License 2.0, Copyright 2023 Taranjeet Singh).
The notice is in ``NOTICE``.

The LoCoMo token F1 is MemTrunk's own code. It follows the public definition and copies nothing
from the LoCoMo repository, whose license forbids commercial use.
"""

from __future__ import annotations

import hashlib
import json
import re
import string
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

LME_COMMIT: Final = "9e0b455f4ef0e2ab8f2e582289761153549043fc"
MEM0_COMMIT: Final = "aae5989e78a6188b3b047c104d960c9ad0927e75"
LME_LABEL: Final = f"LLM judge accuracy (LongMemEval upstream prompts, commit {LME_COMMIT})"
MEM0_LABEL: Final = f"LLM judge accuracy (Mem0 harness prompt, commit {MEM0_COMMIT})"
F1_LABEL: Final = "token F1 (MemTrunk implementation of the standard definition)"
ADVERSARIAL_GOLD: Final = "The question cannot be answered from the conversation."

_LME_DEFAULT_TYPES: Final = frozenset(
    {"single-session-user", "single-session-assistant", "multi-session"}
)
_ARTICLES: Final = frozenset({"a", "an", "the"})
_PUNCTUATION: Final = frozenset(string.punctuation)
_LABEL_OBJECT: Final = re.compile(r"\{[^{}]*\}")

LME_TEMPLATES: Final[dict[str, str]] = {
    "default": (
        "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n"
        "\n"
        "Question: {}\n"
        "\n"
        "Correct Answer: {}\n"
        "\n"
        "Model Response: {}\n"
        "\n"
        "Is the model response correct? Answer yes or no only."
    ),
    "temporal-reasoning": (
        "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n"
        "\n"
        "Question: {}\n"
        "\n"
        "Correct Answer: {}\n"
        "\n"
        "Model Response: {}\n"
        "\n"
        "Is the model response correct? Answer yes or no only."
    ),
    "knowledge-update": (
        "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n"
        "\n"
        "Question: {}\n"
        "\n"
        "Correct Answer: {}\n"
        "\n"
        "Model Response: {}\n"
        "\n"
        "Is the model response correct? Answer yes or no only."
    ),
    "single-session-preference": (
        "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n"
        "\n"
        "Question: {}\n"
        "\n"
        "Rubric: {}\n"
        "\n"
        "Model Response: {}\n"
        "\n"
        "Is the model response correct? Answer yes or no only."
    ),
    "abstention": (
        "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n"
        "\n"
        "Question: {}\n"
        "\n"
        "Explanation: {}\n"
        "\n"
        "Model Response: {}\n"
        "\n"
        "Does the model correctly identify the question as unanswerable? Answer yes or no only."
    ),
}

MEM0_ACCURACY_PROMPT: Final = (
    "\n"
    "Your task is to label an answer to a question as ’CORRECT’ or ’WRONG’. You will be given the following data:\n"
    "    (1) a question (posed by one user to another user), \n"
    "    (2) a ’gold’ (ground truth) answer, \n"
    "    (3) a generated answer\n"
    "which you will score as CORRECT/WRONG.\n"
    "\n"
    "The point of the question is to ask about something one user should know about the other user based on their prior conversations.\n"
    "The gold answer will usually be a concise and short answer that includes the referenced topic, for example:\n"
    "Question: Do you remember what I got the last time I went to Hawaii?\n"
    "Gold answer: A shell necklace\n"
    "The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT. \n"
    "\n"
    'For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it\'s the same date.\n'
    "\n"
    "Now it's time for the real question:\n"
    "Question: {question}\n"
    "Gold answer: {gold_answer}\n"
    "Generated answer: {generated_answer}\n"
    "\n"
    "First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG. \n"
    "Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.\n"
    "\n"
    'Just return the label CORRECT or WRONG in a json format with the key as "label".\n'
)


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def lme_template_key(bucket: str) -> str:
    """The template for a question bucket: the abstention bucket, or the question type."""
    if bucket in _LME_DEFAULT_TYPES:
        return "default"
    if bucket in LME_TEMPLATES:
        return bucket
    raise ValueError(f"no LongMemEval judge template for the question type {bucket!r}")


def lme_prompt(bucket: str, question: str, gold: str, response: str) -> str:
    return LME_TEMPLATES[lme_template_key(bucket)].format(question, gold, response)


def parse_lme_verdict(text: str) -> bool:
    """Upstream rule: a reply is correct when "yes" occurs anywhere in it, in any letter case."""
    return "yes" in text.strip().lower()


_BARE_VERDICT_WORDS: Final = 3


def is_ambiguous_verdict(text: str) -> bool:
    """A reply that is no bare verdict: more than three words, "yes" next to "no" or "not", or "yes"
    inside another word such as "yesterday".

    The score of such a reply still follows the upstream rule, so this only flags it.
    """
    lowered = text.strip().lower()
    yes_word = re.search(r"\byes\b", lowered)
    negated = yes_word and re.search(r"\b(no|not)\b", lowered)
    hidden_yes = "yes" in lowered and not yes_word
    return len(lowered.split()) > _BARE_VERDICT_WORDS or bool(negated or hidden_yes)


def mem0_prompt(question: str, gold: str, response: str) -> str:
    return MEM0_ACCURACY_PROMPT.format(
        question=question, gold_answer=gold, generated_answer=response
    )


def parse_mem0_verdict(text: str) -> bool | None:
    """Read the first JSON object of the reply. Label CORRECT is correct and WRONG is wrong.

    Any other reply is unparsed (None). The runner counts an unparsed reply as wrong and reports
    how many there were. The upstream script reads the key "label" and scores 1 only for CORRECT.
    """
    if not (match := _LABEL_OBJECT.search(text)):
        return None
    try:
        label = json.loads(match.group()).get("label")
    except ValueError:
        return None
    return {"CORRECT": True, "WRONG": False}.get(label) if isinstance(label, str) else None


def normalize(text: str) -> list[str]:
    """Lower-case, delete punctuation, drop the articles a, an and the, split on white space."""
    kept = "".join(
        c
        for c in text.lower()
        if c not in _PUNCTUATION and not unicodedata.category(c).startswith("P")
    )
    return [token for token in kept.split() if token not in _ARTICLES]


def token_f1(prediction: str, gold: str) -> float:
    """F1 over the token multisets of the prediction and the gold answer."""
    predicted, expected = normalize(prediction), normalize(gold)
    if not predicted or not expected:
        return float(predicted == expected)
    if not (common := sum((Counter(predicted) & Counter(expected)).values())):
        return 0.0
    precision, recall = common / len(predicted), common / len(expected)
    return 2 * precision * recall / (precision + recall)


@dataclass(frozen=True, slots=True)
class Scored:
    bucket: str
    correct: bool
    f1: float | None = None


def _block(rows: Sequence[Scored], accuracy_key: str) -> dict[str, Any]:
    correct = sum(row.correct for row in rows)
    block: dict[str, Any] = {
        "questions": len(rows),
        "correct": correct,
        accuracy_key: round(correct / len(rows), 4) if rows else None,
    }
    if scores := [row.f1 for row in rows if row.f1 is not None]:
        block["token_f1"] = round(sum(scores) / len(scores), 4)
    return block


def summarize(
    scored: Sequence[Scored], *, buckets: Sequence[str], group_key: str, accuracy_key: str
) -> dict[str, Any]:
    """The overall block and one block per bucket, buckets in the benchmark's own order."""
    groups: dict[str, list[Scored]] = {}
    for row in scored:
        groups.setdefault(row.bucket, []).append(row)
    order = [*(b for b in buckets if b in groups), *sorted(groups.keys() - set(buckets))]
    return {
        "overall": _block(scored, accuracy_key),
        group_key: {bucket: _block(groups[bucket], accuracy_key) for bucket in order},
    }
