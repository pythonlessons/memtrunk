"""Negative-evidence capture in digests (the `pitfall` knowledge type).

The gate's whole value is that OFF is byte-identical to the path before the gate existed: the
measurement is a paired offline replay of the SAME sessions with the gate both ways (a
session is digested once, so a live A/B is impossible), and that control only holds if the
OFF arm's outbound system text is unchanged. So the byte-identity assertion below is the
load-bearing test in this file, not a formality.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from memtrunk_memory.shared.settings import get_memory_settings
from memtrunk_memory.shared import knob_store
from memtrunk_memory.ingestion.fact_quality import is_well_formed_claim
from memtrunk_memory.ingestion.summarizer import (
    _DIGEST_PITFALL_SUFFIX,
    _DIGEST_SYSTEM,
    KNOWLEDGE_TYPES,
    digest_system_prompt,
    effective_digest_pitfall_enabled,
    parse_digest_xml,
)
from memtrunk_memory.injection.injection import build_recalled_memory_block

_SUMMARIZER_SRC = Path(__file__).resolve().parents[1] / "memtrunk_memory/ingestion/summarizer.py"

# The only two functions allowed to name _DIGEST_SYSTEM in executable code:
# digest_system_prompt (which builds both arms from it) and _complete (whose
# `system.startswith(_DIGEST_SYSTEM)` max-tokens sniff is a prefix check, not a call site).
_ALLOWED_DIGEST_SYSTEM_READERS = {"digest_system_prompt", "_complete"}


def _server(monkeypatch, **values: Any) -> None:
    monkeypatch.setattr(knob_store, "knob_snapshot", lambda: dict(values))


def _row(content: str, *, knowledge_type: str | None = None) -> dict[str, Any]:
    return {
        "id": 1,
        "sessionId": "s1",
        "ts": "2026-08-17T10:00:00.000Z",
        "role": "fact",
        "knowledgeType": knowledge_type,
        "content": content,
        "score": 0.9,
    }


class TestTaxonomy:
    def test_pitfall_is_a_recognized_knowledge_type(self):
        assert "pitfall" in KNOWLEDGE_TYPES

    def test_parse_round_trips_a_pitfall_fact(self):
        digest = parse_digest_xml(
            "<digest><title>t</title><summary>"
            + "x" * 30
            + '</summary><fact type="pitfall" confidence="0.9">Raising the asyncpg pool alone'
            " worsens exhaustion when PostgreSQL max_connections is the binding limit."
            "</fact></digest>"
        )
        assert [f["type"] for f in digest["facts"]] == ["pitfall"]

    def test_an_unrecognized_type_still_coerces_to_fact(self):
        """Anti-vacuity twin of the test above: proves the round-trip is carried by the
        KNOWLEDGE_TYPES membership, not by the parser passing any type through."""
        digest = parse_digest_xml(
            "<digest><title>t</title><summary>"
            + "x" * 30
            + '</summary><fact type="landmine">Something that never worked here.</fact></digest>'
        )
        assert [f["type"] for f in digest["facts"]] == ["fact"]


class TestGate:
    def test_off_leaves_the_system_prompt_byte_identical(self, monkeypatch):
        _server(monkeypatch, memoryDigestPitfallEnabled=False)
        assert effective_digest_pitfall_enabled() is False
        assert digest_system_prompt() == _DIGEST_SYSTEM

    def test_the_env_default_is_on(self):
        assert get_memory_settings().memory_digest_pitfall_enabled is True

    def test_on_appends_the_suffix(self, monkeypatch):
        _server(monkeypatch, memoryDigestPitfallEnabled=True)
        assert effective_digest_pitfall_enabled() is True
        assert digest_system_prompt() == _DIGEST_SYSTEM + _DIGEST_PITFALL_SUFFIX

    @pytest.mark.parametrize("stored", [None, True, False])
    def test_both_arms_keep_the_max_tokens_sniff_prefix(self, monkeypatch, stored):
        """`_complete` raises max_tokens to _DIGEST_MIN_MAX_TOKENS via
        `system.startswith(_DIGEST_SYSTEM)`. A suffix that broke that prefix would silently
        cut every digest's token budget back to _API_MAX_TOKENS and surface as truncation."""
        _server(monkeypatch, memoryDigestPitfallEnabled=stored)
        assert digest_system_prompt().startswith(_DIGEST_SYSTEM)

    def test_the_suffix_names_the_type_it_unlocks(self, monkeypatch):
        """The prompt half and the taxonomy half have to agree on the literal string, or the
        model is invited to emit a type the parser then coerces away."""
        assert 'type="pitfall"' in _DIGEST_PITFALL_SUFFIX


class TestDownstream:
    def test_a_pitfall_row_renders_its_own_speaker_label(self, monkeypatch):
        _server(monkeypatch)
        block = build_recalled_memory_block(
            [_row("Bumping the pool alone made exhaustion worse.", knowledge_type="pitfall")]
        )
        assert block is not None
        assert "pitfall:" in block

    def test_a_well_formed_pitfall_claim_clears_the_structural_quality_gate(self):
        """fact_quality is structural only, so a pitfall must pass it like any other claim —
        if it did not, the class would be captured by the prompt and dropped at ingest."""
        assert is_well_formed_claim(
            "Raising the asyncpg pool from 20 to 50 worsens exhaustion when PostgreSQL"
            " max_connections is the binding limit."
        )


class TestNoCallSiteBypassesTheResolver:
    """A future edit that reintroduces a raw `_DIGEST_SYSTEM` at a digest call site would
    pin that path to one arm forever, and the OFF/ON replay would silently compare a
    mixture. This is the guard for that, checked structurally rather than by review."""

    @staticmethod
    def _readers() -> list[str]:
        tree = ast.parse(_SUMMARIZER_SRC.read_text())
        readers: list[str] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            for inner in ast.walk(node):
                if isinstance(inner, ast.Name) and inner.id == "_DIGEST_SYSTEM":
                    readers.append(node.name)
        return readers

    def test_only_the_resolver_and_the_sniff_name_the_raw_constant(self):
        assert set(self._readers()) == _ALLOWED_DIGEST_SYSTEM_READERS

    def test_the_scanner_is_not_vacuous(self):
        """Guards the assertion above against an AST walk that finds nothing at all — which
        would pass the set comparison only if the allowlist were also emptied."""
        readers = self._readers()
        assert len(readers) >= 2, readers
