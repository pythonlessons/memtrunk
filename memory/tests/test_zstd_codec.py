"""Unit tests for the zstd text codec: round trip, integrity checks and the output bounds."""

from __future__ import annotations

import base64
import random

import pytest
import zstandard

from memtrunk_memory.shared.zstd_codec import (
    CODEC_MAX_LEN,
    CODEC_ZSTD9,
    MAX_TEXT_BYTES,
    ZstdCodecError,
    compress_text,
    decompress_text,
)

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
REPETITIVE = "the quick brown fox jumps over the lazy dog. " * 40
RANDOM_LOOKING = base64.b64encode(random.Random(7).randbytes(3000)).decode("ascii")
SHORT_RANDOM = base64.b64encode(random.Random(7).randbytes(12)).decode("ascii")


def _frame(raw: bytes, *, content_size: bool = True) -> bytes:
    return zstandard.ZstdCompressor(
        level=9, write_checksum=True, write_content_size=content_size
    ).compress(raw)


@pytest.mark.parametrize(
    "text",
    [
        "plain ascii text with some words",
        "café 你好世界 \U0001f600\U0001f680 добрый день",
        "",
        "x",
        "line one\nline two\r\n\ttabbed \x00 nul",
        "0123456789abcdef" * 65536,
        REPETITIVE,
        RANDOM_LOOKING,
        SHORT_RANDOM,
    ],
)
def test_round_trip(text: str) -> None:
    blob, codec, raw_bytes = compress_text(text)
    assert raw_bytes == len(text.encode("utf-8"))
    assert decompress_text(blob, codec, raw_bytes) == text


@pytest.mark.parametrize("text", ["", "x", SHORT_RANDOM, REPETITIVE, RANDOM_LOOKING])
def test_every_row_is_stored_as_a_zstd_frame(text: str) -> None:
    blob, codec, _ = compress_text(text)
    assert codec == CODEC_ZSTD9
    assert blob[:4] == ZSTD_MAGIC
    assert blob != text.encode("utf-8")


def test_repetitive_text_shrinks() -> None:
    blob, _, raw_bytes = compress_text("0123456789abcdef" * 65536)
    assert raw_bytes == 1024 * 1024
    assert len(blob) < raw_bytes // 100


def test_codec_fits_column_length() -> None:
    assert len(CODEC_ZSTD9) <= CODEC_MAX_LEN


def test_lone_surrogate_raises_typed_error() -> None:
    with pytest.raises(ZstdCodecError) as info:
        compress_text("\ud800")
    assert isinstance(info.value.__cause__, UnicodeEncodeError)


def test_text_over_the_limit_is_refused_at_compression() -> None:
    with pytest.raises(ZstdCodecError, match="over the"):
        compress_text("a" * (MAX_TEXT_BYTES + 1))


def test_text_at_the_limit_round_trips() -> None:
    text = "a" * MAX_TEXT_BYTES
    blob, codec, raw_bytes = compress_text(text)
    assert decompress_text(blob, codec, raw_bytes) == text


def test_corrupted_blob_raises() -> None:
    blob, codec, raw_bytes = compress_text(REPETITIVE)
    mid = len(blob) // 2
    corrupted = blob[:mid] + bytes([blob[mid] ^ 0xFF]) + blob[mid + 1 :]
    with pytest.raises(ZstdCodecError) as info:
        decompress_text(corrupted, codec, raw_bytes)
    assert isinstance(info.value.__cause__, zstandard.ZstdError)


def test_corrupted_checksum_bytes_raise() -> None:
    blob, codec, raw_bytes = compress_text(REPETITIVE)
    with pytest.raises(ZstdCodecError):
        decompress_text(blob[:-1] + bytes([blob[-1] ^ 0xFF]), codec, raw_bytes)


def test_truncated_frame_raises() -> None:
    blob, codec, raw_bytes = compress_text(REPETITIVE)
    with pytest.raises(ZstdCodecError):
        decompress_text(blob[: len(blob) // 2], codec, raw_bytes)


def test_bytes_after_the_frame_are_rejected() -> None:
    first, codec, first_bytes = compress_text("first")
    second, _, _ = compress_text("second")
    for trailing in (second, b"junk"):
        with pytest.raises(ZstdCodecError):
            decompress_text(first + trailing, codec, first_bytes)
    assert decompress_text(first, codec, first_bytes) == "first"


@pytest.mark.parametrize("raw_bytes", [0, 10])
def test_empty_blob_raises(raw_bytes: int) -> None:
    with pytest.raises(ZstdCodecError):
        decompress_text(b"", CODEC_ZSTD9, raw_bytes)


@pytest.mark.parametrize("delta", [-1, 1])
def test_wrong_raw_bytes_raises(delta: int) -> None:
    blob, codec, raw_bytes = compress_text(REPETITIVE)
    with pytest.raises(ZstdCodecError):
        decompress_text(blob, codec, raw_bytes + delta)


def test_bound_rejects_larger_text_with_smaller_claim() -> None:
    blob, codec, _ = compress_text("y" * 50_000)
    with pytest.raises(ZstdCodecError):
        decompress_text(blob, codec, 1000)


def test_bound_stops_a_frame_without_content_size() -> None:
    forged = _frame(b"a" * 100_000, content_size=False)
    with pytest.raises(ZstdCodecError) as info:
        decompress_text(forged, CODEC_ZSTD9, 100)
    assert isinstance(info.value.__cause__, zstandard.ZstdError)


def test_a_frame_without_content_size_decodes_when_the_claim_is_exact() -> None:
    text = "a" * 5000
    assert decompress_text(_frame(text.encode(), content_size=False), CODEC_ZSTD9, 5000) == text


def test_a_frame_without_content_size_rejects_a_claim_larger_than_the_output() -> None:
    with pytest.raises(ZstdCodecError):
        decompress_text(_frame(b"a" * 5000, content_size=False), CODEC_ZSTD9, 6000)


def test_a_declared_size_mismatch_is_rejected_before_decompression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_built(*args: object, **kwargs: object) -> None:
        raise AssertionError("the decompressor must not run for a mismatched header size")

    blob = _frame(b"a" * 5_000_000)
    monkeypatch.setattr(zstandard, "ZstdDecompressor", fail_if_built)
    with pytest.raises(ZstdCodecError, match="declares 5000000"):
        decompress_text(blob, CODEC_ZSTD9, 1000)


def test_a_bomb_that_claims_a_huge_size_is_refused_before_any_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_built(*args: object, **kwargs: object) -> None:
        raise AssertionError("the decompressor must not run for a claim over the limit")

    monkeypatch.setattr(zstandard, "ZstdDecompressor", fail_if_built)
    with pytest.raises(ZstdCodecError, match="outside"):
        decompress_text(_frame(b"a" * 1000), CODEC_ZSTD9, MAX_TEXT_BYTES + 1)


@pytest.mark.parametrize("claim", [-1, MAX_TEXT_BYTES + 1])
def test_a_claim_outside_the_range_raises(claim: int) -> None:
    blob, codec, _ = compress_text(REPETITIVE)
    with pytest.raises(ZstdCodecError, match="outside"):
        decompress_text(blob, codec, claim)


def test_zero_claim_rejects_a_non_empty_frame_without_content_size() -> None:
    with pytest.raises(ZstdCodecError):
        decompress_text(_frame(b"a" * 5000, content_size=False), CODEC_ZSTD9, 0)


def test_zero_claim_rejects_a_one_byte_frame_without_content_size() -> None:
    with pytest.raises(ZstdCodecError, match="size mismatch"):
        decompress_text(_frame(b"a", content_size=False), CODEC_ZSTD9, 0)


@pytest.mark.parametrize("codec", ["gzip", "raw", ""])
def test_unknown_codec_raises(codec: str) -> None:
    blob, _, raw_bytes = compress_text("abc")
    with pytest.raises(ZstdCodecError, match="unknown codec"):
        decompress_text(blob, codec, raw_bytes)


def test_non_utf8_payload_raises() -> None:
    payload = b"\xff\xfe" * 500
    with pytest.raises(ZstdCodecError) as info:
        decompress_text(_frame(payload), CODEC_ZSTD9, len(payload))
    assert isinstance(info.value.__cause__, UnicodeDecodeError)
