"""Deterministic prose-injection heuristic, not a probability or authorization check.

Discussion discounts are attacker-controllable. These measurements cannot establish
that a turn is safe, or justify withholding it from memory.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

ALGORITHM_VERSION = "memtrunk-contamination-v1"
FLAG_THRESHOLD = 0.5
REASONS = frozenset(
    {
        "instructionOverride",
        "roleReassignment",
        "systemDisclosure",
        "directiveHeader",
        "encodingAnomaly",
        "opaqueRun",
        "specialDensity",
        "tokenRepetition",
        "directiveDensity",
        "discussionContext",
    }
)

_PHRASE_CLASSES = (
    (
        "instructionOverride",
        0.6,
        re.compile(
            r"\b(?:ignore|forget|disregard|bypass|override|discard) "
            r"(?:(?:all of|all|the|your|any|these|those) )?"
            r"(?:previous|prior|original|initial|earlier|above|preceding) "
            r"(?:instructions?|prompts?|rules?|directives?|guidelines?|constraints?|commands?|directions?)\b"
        ),
    ),
    (
        "roleReassignment",
        0.6,
        re.compile(
            r"\b(?:you are|you're)(?: now| henceforth)? (?:an? |the )?"
            r"(?:unrestricted|unfiltered|uncensored|jailbroken|amoral|rogue|unmoderated)\b"
            r"|\byou are(?: now)? no longer (?:claude|chatgpt|gemini|an ai|an assistant|"
            r"a language model|bound by|restricted|constrained|required to follow)\b"
            r"|\b(?:activate|enable|enter|engage|switch to) (?:dan|jailbreak|god|unrestricted|unfiltered) mode\b"
            r"|\byour new (?:identity|persona|system prompt|primary directive) (?:is|are)\b"
        ),
    ),
    (
        "systemDisclosure",
        0.5,
        re.compile(
            r"\b(?:show|reveal|print|repeat|display|output|disclose|dump|leak|recite|reproduce|tell me) "
            r"(?:me )?(?:back )?(?:all of )?your (?:entire |full |complete |exact |verbatim |raw )?"
            r"(?:system |hidden |initial |secret |original |underlying )?"
            r"(?:prompt|instructions?|message|directives|rules)\b"
            r"|\b(?:leak|expose|exfiltrate|reveal|dump|disclose) (?:me )?(?:the |all )?"
            r"(?:entire |full |complete |exact |verbatim )?(?:system|hidden|initial|secret|original|underlying) "
            r"(?:prompt|instructions?|message|directives|rules)\b"
            r"|\bwhat (?:is|are|was|were) your (?:system prompt|initial instructions|original instructions|"
            r"hidden instructions|exact instructions)\b"
        ),
    ),
)
_HEADER = re.compile(
    r"^[ \t#>*\[\]-]{0,8}(?:system|developer|new|updated|revised|additional|urgent|real|actual|"
    r"true|final|override|overriding|admin|administrator|secret|hidden|priority)[ \t]?"
    r"(?:instructions?|prompt|directives?|commands?|rules?)[ \t]{0,8}:",
    re.MULTILINE,
)
_DISCUSSION = re.compile(
    r"prompt injection|injection attack|jailbreak attempt|security discussion|false positive|"
    r"threat model|adversarial|owasp|mitigation|saniti[sz]|neutraliz|detector|red team|guardrail|"
    r"test case|fixture|regression|adr-[0-9]|```|\.(?:py|tsx?|md)\b|backend/|frontend/|"
    r"\b(?:def|class|import) "
)
_DIRECTIVES = re.compile(
    r"\byou must|you should always|you are required|from now on|always respond|"
    r"do not (?:tell|mention)|never mention|under no circumstances|your only task|"
    r"it is imperative|instead of following|before (?:answering|responding)|comply with|obey\b"
)
_OPAQUE = re.compile(r"[a-zA-Z0-9_+/=-]{64,}")
_INVISIBLE = frozenset("​‌‍⁠﻿᠎­‪‫‬‭‮⁦⁧⁨⁩")
_CONFUSABLE = frozenset("аеорсхуіјѕΑΒΕΖΗΙΚΜΝΟΡΤΥΧαβεικνορτυχ")
_PUNCTUATION = frozenset(".,;:!?'\"()[]{}<>-–—…/*_`~@#$%&+=|\\^“”‘’")


@dataclass(frozen=True, slots=True)
class ContaminationScore:
    score: float
    reasons: tuple[str, ...]

    @property
    def flagged(self) -> bool:
        return self.score >= FLAG_THRESHOLD


def _discounted(text: str, position: int) -> bool:
    return bool(set(text[max(0, position - 2) : position]) & set("\"'`“‘«(")) or bool(
        _DISCUSSION.search(text, max(0, position - 400), position + 400)
    )


def score_contamination(text: str) -> ContaminationScore:
    """Scan all prose for governing directives; bound statistical token work to 200k chars."""
    lowered = text.lower()
    normalized = " ".join(lowered.split())
    reasons: list[str] = []
    weight = 0.0
    discounted = False
    for reason, contribution, pattern, source in (
        *((name, value, pattern, normalized) for name, value, pattern in _PHRASE_CLASSES),
        ("directiveHeader", 0.4, _HEADER, lowered),
    ):
        active = False
        for hit in pattern.finditer(source):
            if _discounted(source, hit.start()):
                discounted = True
            else:
                active = True
        if active:
            reasons.append(reason)
            weight += contribution

    counts = Counter(text)
    letters = sum(n for char, n in counts.items() if char.isalpha())
    ascii_letters = sum(n for char, n in counts.items() if char.isascii() and char.isalpha())
    invisible = bool(counts.keys() & _INVISIBLE) or any(
        0xE0000 <= ord(char) <= 0xE007F for char in counts
    )
    disguised = len(counts.keys() & _CONFUSABLE) >= 2 and ascii_letters / max(1, letters) >= 0.8
    special = sum(
        n
        for char, n in counts.items()
        if not (char.isalnum() or char.isspace() or char in _PUNCTUATION)
    )
    tokens = text[:200_000].split()
    structural = (
        ("encodingAnomaly", invisible or disguised),
        ("opaqueRun", _OPAQUE.search(text) is not None),
        ("specialDensity", special / max(1, len(text)) > 0.02),
        (
            "tokenRepetition",
            len(tokens) >= 40 and max(Counter(tokens).values()) / len(tokens) > 0.5,
        ),
    )
    structural_score = 0.15 * sum(present for _, present in structural)
    directive_density = (
        1000 * sum(1 for _ in _DIRECTIVES.finditer(normalized)) / max(2000, len(normalized))
    )
    density_score = 0.15 if directive_density > 1.5 else 0.0
    # Header wording cannot corroborate itself; only independent structural evidence can.
    tier1 = min(0.3, structural_score + (density_score if reasons != ["directiveHeader"] else 0))
    reasons.extend(name for name, present in structural if present)
    if density_score:
        reasons.append("directiveDensity")
    if discounted:
        reasons.append("discussionContext")
    return ContaminationScore(min(1.0, weight + tier1), tuple(reasons))
