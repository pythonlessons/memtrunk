"""Per-memory attribution detector — memory/observability/injection_signals.py.

Pure functions, no DB, no I/O — see the module's own docstring for the full
production rationale, including why the rejection detector this module once
also tested was cut. Covers:

- detect_attribution's five method sentinels: ``token`` (including basename-
  derived path matching), ``ngram`` (paraphrase-level overlap with no shared
  distinctive token), ``none`` (unrelated but substantial content on both
  sides), ``noContent`` (empty/blank memory content), ``tooShort`` (either
  side under the minimum comparable length post-strip).
- The slash-idiom blocklist: a shared two-word idiom like ``"and/or"``/
  ``"on/off"`` must not register as a distinctive path-like token match.
- ``_clean_reply``: an assistant reply that echoes a full ``<recalled_memory>``
  block is not contaminated by the block's own content — an echoed OTHER
  memory's content must not make the memory under test look attributed — and
  general harness plumbing (``<system-reminder>``) is still stripped via the
  shared ``memory.shared.content_filters.strip_injected_context``.
- The bounded-strip regex's inline-unpaired-tag hazard: two bare mentions of
  the literal tag, neither alone on its own line, must not be misread as a
  real echoed block and delete the content sitting between them.
- ``AttributionResult`` is structurally content-free: its only fields are
  ``attributed``/``method`` — there is no field a caller could accidentally
  persist recalled text through.

This module previously also tested ``detect_rejection`` (modes
``"distrusted"``/``"irrelevant"``) and its grounded real-text fixtures. Both
the detector and its tests were deleted — see
injection_signals.py's own docstring for why: most of the
hand-labelled "rejections" the shipped detector fired on turned out, against
the real text, to be the model rejecting a fake instruction
embedded in the *user* turn while citing the recalled-memory block as
corroborating evidence — prompt-injection defense, not a memory-outcome
rejection. Against the corrected labels the detector's false-positive rate was
far above a pre-registered bar. The ``codebase-memory``/
-mcp MCP-mention negatives that used to live here guarded only that cut
keyword-matching mechanism (false-triggering on the word "memory" in an
unrelated MCP-server context) and have no attribution-side equivalent —
attribution never keyword-matches on "memory", it compares token/ngram
overlap against one specific memory's actual content — so they were deleted
rather than carried forward.
"""

from __future__ import annotations

import dataclasses

import pytest

from memtrunk_memory.observability.injection_signals import (
    METHOD_NGRAM,
    METHOD_NO_CONTENT,
    METHOD_NONE,
    METHOD_TOKEN,
    METHOD_TOO_SHORT,
    AttributionResult,
    detect_attribution,
)

# ─── _clean_reply: recalled_memory echo suppression ────────────────────────


def test_inline_unpaired_tag_mentions_do_not_delete_content_between_them():
    """Root cause 4 (retained from the cut rejection detector): real replies
    mention the literal tag inline and unpaired while reasoning about it (a
    real case), never each alone on its own line. The block-stripper regex requires
    each tag alone on its own line precisely so an inline, unpaired
    opening-tag mention early in a reply and a closing-tag mention later
    doesn't get misread as a real echoed block and delete everything written
    between them — including content that would otherwise attribute to a
    rendered memory."""
    reply = (
        "The `<recalled_memory>` tag opens the block and `</recalled_memory>` "
        "closes it — see src/billing/invoice_totals.py "
        "for where both are matched."
    )
    memory = "The new module is src/billing/invoice_totals.py, added in release 2.4."
    assert detect_attribution(reply, memory) == AttributionResult(
        attributed=True, method=METHOD_TOKEN
    )


def test_harness_plumbing_wrapped_reply_still_attributes_correctly():
    """General harness plumbing (``<system-reminder>``) is stripped via the
    shared strip_injected_context before attribution matching — the same
    wiring the now-deleted detect_rejection used to exercise, and the only
    remaining test of this specific strip path in this module
    (strip_injected_context's own correctness has its own test module)."""
    reply = (
        "<system-reminder>\nAs you answer the user's questions...\n"
        "</system-reminder>\n"
        "See src/billing/invoice_totals.py for "
        "the totals logic."
    )
    memory = "The new module is src/billing/invoice_totals.py, added in release 2.4."
    assert detect_attribution(reply, memory) == AttributionResult(
        attributed=True, method=METHOD_TOKEN
    )


# ─── detect_attribution: positive matches (token + ngram) ─────────────────

# Built by concatenation so that the source of this test never holds a literal decision number.
_DECISION_NUMBER = "ADR" + "-" + "412"

_ATTRIBUTION_POSITIVES = [
    (
        f"Yes, {_DECISION_NUMBER} covers that case.",
        f"A decision record for this exists: {_DECISION_NUMBER}, accepted last year.",
        METHOD_TOKEN,  # the only shared distinctive token is the decision number
    ),
    (
        (
            "You should look at src/billing/invoice_totals.py "
            "— that's where the totals functions live."
        ),
        ("The new module is src/billing/invoice_totals.py, added in release 2.4."),
        METHOD_TOKEN,
    ),
    (
        "The class is MemoryInjectionSignal and it lives on the memory pool.",
        (
            "The next step adds a MemoryInjectionSignal table with eventId, memoryId, attributed, and method columns."
        ),
        METHOD_TOKEN,
    ),
    (
        "This shipped in v2.4.0 as part of the retry rewrite.",
        "The retry rewrite (v2.4.0) adds the zero-LLM outcome-label worker.",
        METHOD_TOKEN,
    ),
    (
        "Right, just use invoice_totals.py for that — it's the totals module.",
        ("The new module is src/billing/invoice_totals.py, added in release 2.4."),
        METHOD_TOKEN,  # basename derived from the full path named in the memory
    ),
    (
        (
            "Yeah the deploy script over there opens a tunnel to the staging server on "
            "port nine zero nine zero."
        ),
        "ops/tunnel.sh opens a tunnel to the staging server over there on the local side of things.",
        METHOD_NGRAM,  # no shared distinctive token, but a genuine shared 4-gram
    ),
]


@pytest.mark.parametrize("reply,memory,method", _ATTRIBUTION_POSITIVES)
def test_detect_attribution_positive_matches(reply: str, memory: str, method: str):
    assert detect_attribution(reply, memory) == AttributionResult(attributed=True, method=method)


# ─── detect_attribution: none (unrelated but substantial content) ─────────

_ATTRIBUTION_NONE_NEGATIVES = [
    (
        "Sure, I can help with that — let me check the deploy script for you right now.",
        (
            "The recall injection budget is controlled by memoryInjectionMaxChars, "
            "default 4000 characters, and truncates oldest-first."
        ),
    ),
    (
        "Thanks, that makes sense. I'll go ahead and update the tests now for you.",
        ("Session ran from 14:02 to 14:45 covering the label store implementation this afternoon."),
    ),
]


@pytest.mark.parametrize("reply,memory", _ATTRIBUTION_NONE_NEGATIVES)
def test_detect_attribution_none_for_unrelated_content(reply: str, memory: str):
    assert detect_attribution(reply, memory) == AttributionResult(
        attributed=False, method=METHOD_NONE
    )


def test_detect_attribution_slash_idiom_blocklist_does_not_register_as_a_token():
    """A shared two-word slash idiom ("and/or", "on/off") is exactly the shape the
    path-token alternative matches, but it is ordinary prose, not a distinctive
    identifier — and there is no other overlap once idioms are excluded."""
    reply = (
        "This will work whether you configure it on or off, and/or leave the "
        "default in place for now, whichever you prefer honestly."
    )
    memory = (
        "The retry knob is on/off and/or deferred to env default depending on "
        "tri-state resolution rules that apply here."
    )
    assert detect_attribution(reply, memory) == AttributionResult(
        attributed=False, method=METHOD_NONE
    )


def test_detect_attribution_echoed_block_does_not_falsely_attribute_a_different_memory():
    """An assistant reply that echoes back a full recalled_memory block (containing
    some OTHER memory's content) must not make the memory under test look
    attributed just because the echoed block overlaps with it structurally —
    here the echoed content and the target memory share nothing at all."""
    reply = (
        "<recalled_memory>\n"
        "[2026-08-05T00:00:00.000Z] doc: the retry knob honours "
        "memoryRerankerEnabled from the settings registry.\n"
        "</recalled_memory>\n"
        "Sure, I can help with that — let me check the deploy script for you."
    )
    memory = (
        "The recall injection budget is controlled by memoryInjectionMaxChars, "
        "default 4000 characters, and truncates oldest-first."
    )
    assert detect_attribution(reply, memory) == AttributionResult(
        attributed=False, method=METHOD_NONE
    )


# ─── detect_attribution: noContent / tooShort ──────────────────────────────


@pytest.mark.parametrize("memory", ["", "   "])
def test_detect_attribution_no_content_for_empty_or_blank_memory(memory: str):
    reply = "This reply is long enough to pass the minimum comparable length gate easily."
    assert detect_attribution(reply, memory) == AttributionResult(
        attributed=False, method=METHOD_NO_CONTENT
    )


def test_detect_attribution_too_short_reply():
    assert detect_attribution(
        "ok", "This memory content is definitely long enough on its own."
    ) == AttributionResult(attributed=False, method=METHOD_TOO_SHORT)


def test_detect_attribution_too_short_memory():
    assert detect_attribution(
        "This reply content is definitely long enough on its own.", "ok"
    ) == AttributionResult(attributed=False, method=METHOD_TOO_SHORT)


def test_detect_attribution_no_content_takes_priority_over_too_short():
    """An empty/blank memory is checked before the length gate, so a short reply
    against blank memory is still noContent, not tooShort — the worker's
    unresolvable rendered ids must always read as noContent regardless of the
    (irrelevant) reply length."""
    assert detect_attribution("ok", "") == AttributionResult(
        attributed=False, method=METHOD_NO_CONTENT
    )


# ─── AttributionResult is structurally content-free ────────────────────────


def test_attribution_result_has_no_field_that_could_carry_recalled_text():
    field_names = {f.name for f in dataclasses.fields(AttributionResult)}
    assert field_names == {"attributed", "method"}
