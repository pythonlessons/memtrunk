"""Tests for the deterministic per-turn embedding chunk splitter (per-turn
embedding chunking — memtrunk_memory/shared/chunking.py)."""

from __future__ import annotations

from typing import Any

from tests.settings_support import reset_settings_caches
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.chunking import chunking_enabled, split_into_chunks

# --- split_into_chunks -----------------------------------------------------------


class TestSplitIntoChunks:
    def test_empty_string_returns_empty_list(self):
        assert split_into_chunks("", target_chars=900, overlap_chars=120) == []

    def test_whitespace_only_returns_empty_list(self):
        assert split_into_chunks("   \n\n  \t  ", target_chars=900, overlap_chars=120) == []

    def test_short_text_returns_single_chunk(self):
        text = "Hello world. This is short."
        assert split_into_chunks(text, target_chars=900, overlap_chars=120) == [text]

    def test_short_text_is_stripped(self):
        result = split_into_chunks("  hello world  ", target_chars=900, overlap_chars=120)
        assert result == ["hello world"]

    def test_long_multi_paragraph_text_splits_into_multiple_ordered_chunks(self):
        paragraphs = [f"PARA{i} " + "x" * 40 + f" ENDPARA{i}" for i in range(10)]
        text = "\n\n".join(paragraphs)

        chunks = split_into_chunks(text, target_chars=150, overlap_chars=50)

        assert len(chunks) > 1
        # every paragraph's content survives somewhere, in order
        seen_order = [i for i in range(10) if any(f"PARA{i} " in c for c in chunks)]
        assert seen_order == list(range(10))

    def test_deterministic_same_input_same_output(self):
        paragraphs = [f"PARA{i} " + "y" * 30 for i in range(8)]
        text = "\n\n".join(paragraphs)
        first = split_into_chunks(text, target_chars=120, overlap_chars=40)
        second = split_into_chunks(text, target_chars=120, overlap_chars=40)
        assert first == second

    def test_adjacent_chunks_share_overlap_tokens(self):
        """A fact sitting on a chunk boundary must survive into the next chunk too —
        the whole point of carrying overlap forward. Each paragraph's filler is
        unique (unlike a repeated filler char) so a shared token can only come
        from the carried-overlap unit itself, never a content coincidence."""
        paragraphs = [f"PARA{i} " + f"filler{i}" * 8 + f" ENDPARA{i}" for i in range(10)]
        text = "\n\n".join(paragraphs)

        chunks = split_into_chunks(text, target_chars=150, overlap_chars=50)

        assert len(chunks) > 1
        for prev, nxt in zip(chunks, chunks[1:]):
            prev_tokens = set(prev.split())
            next_tokens = set(nxt.split())
            assert prev_tokens & next_tokens, "adjacent chunks must share overlap tokens"

    def test_zero_overlap_produces_no_shared_tokens_between_chunks(self):
        """Unique-per-paragraph filler: with overlap_chars=0 no token may repeat
        across chunks (a repeated filler char would pass this trivially)."""
        paragraphs = [f"PARA{i} " + f"filler{i}" * 8 for i in range(10)]
        text = "\n\n".join(paragraphs)

        chunks = split_into_chunks(text, target_chars=150, overlap_chars=0)

        assert len(chunks) > 1
        for prev, nxt in zip(chunks, chunks[1:]):
            assert not (set(prev.split()) & set(nxt.split()))

    def test_oversized_unpunctuated_unit_is_hard_split(self):
        wall = "a" * 500
        chunks = split_into_chunks(wall, target_chars=200, overlap_chars=0)

        assert len(chunks) == 3
        assert all(len(c) <= 200 for c in chunks)
        assert "".join(chunks) == wall

    def test_oversized_paragraph_degrades_to_sentences_before_hard_split(self):
        paragraph = " ".join(f"Sentence number {i} is here." for i in range(20))

        chunks = split_into_chunks(paragraph, target_chars=100, overlap_chars=0)

        assert len(chunks) > 1
        assert all(len(c) <= 100 for c in chunks)
        # sentence boundaries preserved, not sliced mid-word
        for chunk in chunks:
            assert chunk == chunk.strip()
            assert chunk.endswith(".")

    def test_single_chunk_covers_the_whole_short_text_verbatim(self):
        text = "one paragraph only, well under target_chars."
        assert split_into_chunks(text, target_chars=900, overlap_chars=120) == [text]


# --- chunking_enabled --------------------------------------------------------------


class TestChunkingEnabled:
    def test_defaults_false(self):
        assert chunking_enabled() is False

    def test_env_floor_true_short_circuits_regardless_of_server_setting(self, monkeypatch):
        monkeypatch.setenv("MEMORY_CHUNK_ENABLED", "true")
        reset_settings_caches()
        try:
            monkeypatch.setattr(
                knob_store, "knob_snapshot", lambda: {"memoryChunkingEnabled": False}
            )
            assert chunking_enabled() is True
        finally:
            reset_settings_caches()

    def test_env_floor_false_defers_to_server_setting_true(self, monkeypatch):
        monkeypatch.setattr(
            knob_store, "knob_snapshot", lambda: {"memoryChunkingEnabled": True}
        )
        assert chunking_enabled() is True

    def test_both_off_is_false(self, monkeypatch):
        monkeypatch.setattr(
            knob_store, "knob_snapshot", lambda: {"memoryChunkingEnabled": False}
        )
        assert chunking_enabled() is False

    def test_fails_open_to_false_on_error(self, monkeypatch):
        def _broken() -> dict[str, Any]:
            raise RuntimeError("boom")

        monkeypatch.setattr(knob_store, "knob_snapshot", _broken)
        assert chunking_enabled() is False
