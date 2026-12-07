"""Compress and decompress text with zstd, a recorded codec id and integrity checks.

Every blob is one zstd frame, and bytes after that frame are an error. The caller stores the codec id and the raw byte length beside it.
Decompression bounds its output three ways: by ``MAX_TEXT_BYTES``, by the recorded length and by
the size that the frame header declares. It raises ``ZstdCodecError`` instead of returning
partial or oversized text, so a forged or damaged row cannot exhaust memory.
"""

from __future__ import annotations

import zstandard

CODEC_ZSTD9 = "zstd9v1"
CODEC_MAX_LEN = 16
MAX_TEXT_BYTES = 16 * 1024 * 1024

_CODEC_LEVELS = {CODEC_ZSTD9: 9}


class ZstdCodecError(Exception):
    """Raised when text cannot be encoded or decoded, or fails an integrity check."""


def compress_text(text: str) -> tuple[bytes, str, int]:
    """Return ``(blob, codec, raw_bytes)``. The blob is a zstd frame, even for tiny text."""
    try:
        raw = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ZstdCodecError("text is not valid UTF-8") from exc
    if len(raw) > MAX_TEXT_BYTES:
        raise ZstdCodecError(f"text is {len(raw)} bytes, over the {MAX_TEXT_BYTES} byte limit")
    compressor = zstandard.ZstdCompressor(
        level=_CODEC_LEVELS[CODEC_ZSTD9], write_checksum=True, write_content_size=True
    )
    return compressor.compress(raw), CODEC_ZSTD9, len(raw)


def decompress_text(blob: bytes, codec: str, raw_bytes: int) -> str:
    """Return the original text or raise ``ZstdCodecError``. Never returns partial text."""
    if codec not in _CODEC_LEVELS:
        raise ZstdCodecError(f"unknown codec {codec!r}")
    data = _decompress_zstd(blob, raw_bytes)
    if len(data) != raw_bytes:
        raise ZstdCodecError(f"size mismatch: expected {raw_bytes} bytes, got {len(data)}")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ZstdCodecError("payload is not valid UTF-8") from exc


def _decompress_zstd(blob: bytes, raw_bytes: int) -> bytes:
    if not 0 <= raw_bytes <= MAX_TEXT_BYTES:
        raise ZstdCodecError(f"recorded size {raw_bytes} is outside 0..{MAX_TEXT_BYTES}")
    try:
        # The decompressor ignores max_output_size when the header carries a size, so check the header first.
        if (declared := zstandard.frame_content_size(blob)) not in (-1, raw_bytes):
            raise ZstdCodecError(f"zstd frame declares {declared} bytes, expected {raw_bytes}")
        # A max_output_size of 0 means unbounded, so an empty claim is bounded at 1 byte and the length check rejects any output.
        return zstandard.ZstdDecompressor().decompress(
            blob, max_output_size=raw_bytes or 1, allow_extra_data=False
        )
    except zstandard.ZstdError as exc:
        raise ZstdCodecError("zstd frame is corrupt or truncated") from exc
